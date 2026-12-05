#!/usr/bin/env python3
"""Train or branch R3-R6 regressors with composition-balanced ground-truth loss."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.train_weight_track_regression_cached import (
    CachedTrackDataset,
    collate_tracks,
    evaluate,
    resolve_device,
    write_csv,
)
from weight_estimation_models.weight_track_regression import (
    ARCHITECTURES,
    AUGMENTATION_VARIANTS,
    DEFAULT_SEED,
    FeatureTrackRegressor,
    count_parameters,
    regression_metrics,
    serializable_args,
    set_seed,
)


DEFAULT_DATASET_ROOT = PROJECT_ROOT / "reports/weight_regression_experiment_nov30/prepared_datasets"
DEFAULT_CACHE_ROOT = PROJECT_ROOT / "runs/weight_regression_14x3_dec1/feature_cache"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/weight_regression_gt_weighted_r3_r6_10ep_dec2/models"
REGIME_GT_WEIGHTS = {2: 2.0, 3: 4.0, 4: 6.0, 5: 8.0}
MINIMUM_MIXED_WEIGHTED_GT_SHARE = 0.5


class WeightedCachedTrackDataset(CachedTrackDataset):
    def __init__(self, sample_rows: pd.DataFrame, *args: Any, gt_weight: float, **kwargs: Any) -> None:
        super().__init__(sample_rows, *args, **kwargs)
        self.label_sources = (
            sample_rows.set_index("sample_id")["label_source"].astype(str).to_dict()
        )
        self.gt_weight = float(gt_weight)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        source = self.label_sources[item["sample_id"]]
        if source not in {"ground_truth", "pseudo"}:
            raise ValueError(f"Unexpected label source: {source}")
        item["label_source"] = source
        item["sample_weight"] = torch.tensor(
            self.gt_weight if source == "ground_truth" else 1.0,
            dtype=torch.float32,
        )
        return item


def collate_weighted_tracks(batch: list[dict[str, Any]]) -> dict[str, Any]:
    result = collate_tracks(batch)
    result["label_sources"] = [item["label_source"] for item in batch]
    result["sample_weights"] = torch.stack([item["sample_weight"] for item in batch])
    return result


def weighted_train_epoch(
    model: FeatureTrackRegressor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    gradient_clip_norm: float,
) -> float:
    model.train()
    weighted_loss_sum = 0.0
    weight_sum = 0.0
    for batch in loader:
        features = batch["features"].to(device, non_blocking=True)
        frame_mask = batch["frame_mask"].to(device, non_blocking=True)
        targets = batch["targets_standardized"].to(device, non_blocking=True)
        weights = batch["sample_weights"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        predictions = model(features, frame_mask)
        absolute_errors = torch.abs(predictions - targets)
        loss = torch.sum(weights * absolute_errors) / torch.sum(weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        weighted_loss_sum += float(torch.sum(weights * absolute_errors).detach())
        weight_sum += float(torch.sum(weights).detach())
    return weighted_loss_sum / max(weight_sum, 1e-12)


def metrics_by_source(
    prediction_rows: list[dict[str, Any]],
    sample_rows: pd.DataFrame,
    gt_weight: float,
) -> dict[str, float]:
    sources = sample_rows.set_index("sample_id")["label_source"].astype(str).to_dict()
    targets = torch.tensor([row["target_weight_g"] for row in prediction_rows])
    predictions = torch.tensor([row["predicted_weight_g"] for row in prediction_rows])
    sample_weights = torch.tensor(
        [gt_weight if sources[row["sample_id"]] == "ground_truth" else 1.0 for row in prediction_rows]
    )
    result = {
        "weighted_mae_g": float(
            torch.sum(sample_weights * torch.abs(predictions - targets)) / torch.sum(sample_weights)
        )
    }
    for source, prefix in (("ground_truth", "gt"), ("pseudo", "pseudo")):
        indexes = [
            index
            for index, row in enumerate(prediction_rows)
            if sources[row["sample_id"]] == source
        ]
        result[f"{prefix}_count"] = len(indexes)
        if indexes:
            source_metrics = regression_metrics(targets[indexes], predictions[indexes])
            result.update({f"{prefix}_{key}": value for key, value in source_metrics.items()})
        else:
            for key in ("mae_g", "rmse_g", "mean_signed_error_g", "r2"):
                result[f"{prefix}_{key}"] = float("nan")
    for row in prediction_rows:
        row["label_source"] = sources[row["sample_id"]]
        row["loss_weight"] = gt_weight if row["label_source"] == "ground_truth" else 1.0
    return result


def optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def weighted_gt_share(counts: dict[str, int], gt_weight: float) -> float:
    gt_count = int(counts.get("ground_truth", 0))
    pseudo_count = int(counts.get("pseudo", 0))
    denominator = gt_weight * gt_count + pseudo_count
    if denominator <= 0:
        raise ValueError("Cannot calculate weighted composition for an empty split")
    return gt_weight * gt_count / denominator


def load_history(output_dir: Path) -> dict[int, dict[str, Any]]:
    history_path = output_dir / "history.csv"
    if not history_path.is_file():
        return {}
    return {
        int(row["epoch"]): row
        for row in pd.read_csv(history_path).to_dict(orient="records")
    }


def write_history(output_dir: Path, history_by_epoch: dict[int, dict[str, Any]]) -> None:
    history = [history_by_epoch[epoch] for epoch in sorted(history_by_epoch)]
    write_csv(output_dir / "history.csv", history)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")


def bootstrap_from_source(
    source_model_root: Path,
    output_dir: Path,
    architecture: str,
    regime_name: str,
    source_epoch: int,
) -> None:
    """Copy only the requested source prefix into a separate continuation branch."""
    source_dir = source_model_root / architecture / regime_name
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError("Source and output model directories must differ for a branch")
    source_history_path = source_dir / "history.csv"
    if not source_history_path.is_file():
        raise FileNotFoundError(f"Missing source history: {source_history_path}")
    source_history = pd.read_csv(source_history_path)
    source_history = source_history[source_history["epoch"] <= source_epoch].copy()
    if source_history["epoch"].astype(int).tolist() != list(range(1, source_epoch + 1)):
        raise ValueError(
            f"Source history is not contiguous through epoch {source_epoch}: {source_history_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    existing_history = load_history(output_dir)
    for row in source_history.to_dict(orient="records"):
        existing_history.setdefault(int(row["epoch"]), row)
    write_history(output_dir, existing_history)

    for epoch in range(1, source_epoch + 1):
        for pattern in (
            "checkpoint_epoch_{epoch:03d}.pt",
            "train_predictions_epoch_{epoch:03d}.csv",
            "validation_predictions_epoch_{epoch:03d}.csv",
        ):
            source = source_dir / pattern.format(epoch=epoch)
            destination = output_dir / source.name
            if not source.is_file() or source.stat().st_size == 0:
                raise FileNotFoundError(f"Missing source artifact: {source}")
            if not destination.exists():
                shutil.copy2(source, destination)

    source_config = source_dir / "run_config.json"
    if source_config.is_file() and not (output_dir / "source_run_config.json").exists():
        shutil.copy2(source_config, output_dir / "source_run_config.json")
    print(
        f"Branched {architecture}/{regime_name} through epoch {source_epoch} "
        f"from {source_dir}",
        flush=True,
    )


def set_optimizer_hyperparameters(
    optimizer: torch.optim.Optimizer,
    *,
    learning_rate: float,
    weight_decay: float,
) -> None:
    """Apply requested settings after loading AdamW parameter groups."""
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
        group["weight_decay"] = weight_decay


def train_regime(
    architecture: str,
    regime_folder: Path,
    observations: pd.DataFrame,
    cache_payload: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    regime_name = regime_folder.name
    regime_index = int(regime_name.split("_")[1])
    gt_weight = REGIME_GT_WEIGHTS[regime_index]
    output_dir = args.output_root / architecture / regime_name
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.source_model_root is not None:
        bootstrap_from_source(
            args.source_model_root,
            output_dir,
            architecture,
            regime_name,
            args.source_epoch,
        )
    completion_marker = output_dir / "COMPLETED"
    if completion_marker.is_file():
        existing_history = load_history(output_dir)
        completed_epoch = max(existing_history, default=0)
        if completed_epoch >= args.epochs:
            summary = json.loads((output_dir / "best_summary.json").read_text())
            print(f"Skipping completed weighted run: {architecture}/{regime_name}", flush=True)
            return summary
        completion_marker.unlink()
        print(
            f"Extending weighted run from epoch {completed_epoch} through epoch "
            f"{args.epochs}: {architecture}/{regime_name}",
            flush=True,
        )

    samples = pd.read_csv(regime_folder / "samples.csv")
    train_samples = samples[samples["regime_split"] == "internal_train"].copy()
    validation_samples = samples[samples["regime_split"] == "internal_validation"].copy()
    for frame, split in ((train_samples, "train"), (validation_samples, "validation")):
        counts = frame["label_source"].value_counts().to_dict()
        if not counts or not set(counts).issubset({"ground_truth", "pseudo"}):
            raise ValueError(f"{regime_name} {split} has unexpected label sources: {counts}")
        gt_share = weighted_gt_share(counts, gt_weight)
        if (
            set(counts) == {"ground_truth", "pseudo"}
            and gt_share < MINIMUM_MIXED_WEIGHTED_GT_SHARE
        ):
            raise ValueError(
                f"{regime_name} {split} weighted GT share is below "
                f"{MINIMUM_MIXED_WEIGHTED_GT_SHARE:.1%}: {gt_share:.4f}"
            )

    # Keep the original unweighted normalization so loss weighting is the only intervention.
    target_mean = float(train_samples["target_weight_g"].mean())
    target_std = float(train_samples["target_weight_g"].to_numpy().std(ddof=0))
    if not math.isfinite(target_std) or target_std <= 0:
        raise ValueError(f"Invalid target standard deviation for {regime_name}")
    cache_lookup = {
        observation_id: index
        for index, observation_id in enumerate(cache_payload["observation_ids"])
    }
    train_observations = observations[observations["sample_id"].isin(train_samples["sample_id"])]
    train_indices = train_observations["observation_id"].map(cache_lookup).astype(int).tolist()
    train_geometry = cache_payload["geometry"][train_indices].float()
    geometry_mean = train_geometry.mean(dim=0)
    geometry_std = train_geometry.std(dim=0, unbiased=False).clamp_min(1e-8)
    common = {
        "observations": observations,
        "cache_payload": cache_payload,
        "target_mean": target_mean,
        "target_std": target_std,
        "geometry_mean": geometry_mean,
        "geometry_std": geometry_std,
        "gt_weight": gt_weight,
    }
    augmented_train = WeightedCachedTrackDataset(train_samples, augmented=True, **common)
    original_train = WeightedCachedTrackDataset(train_samples, augmented=False, **common)
    validation = WeightedCachedTrackDataset(validation_samples, augmented=False, **common)
    generator = torch.Generator().manual_seed(args.seed + regime_index)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": 0,
        "collate_fn": collate_weighted_tracks,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        augmented_train, shuffle=True, generator=generator, **loader_kwargs
    )
    train_eval_loader = DataLoader(original_train, shuffle=False, **loader_kwargs)
    validation_loader = DataLoader(validation, shuffle=False, **loader_kwargs)

    input_dim = int(cache_payload["feature_dim"]) + int(cache_payload["geometry"].shape[1])
    model = FeatureTrackRegressor(
        input_dim,
        attention_hidden_dim=args.attention_hidden_dim,
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    history_by_epoch = load_history(output_dir)
    checkpoints = sorted(output_dir.glob("checkpoint_epoch_*.pt"))
    start_epoch = 1
    if checkpoints:
        resume_path = checkpoints[-1]
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        optimizer_to_device(optimizer, device)
        generator.set_state(checkpoint["train_generator_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        start_epoch = int(checkpoint["epoch"]) + 1
        print(f"Resuming from {resume_path}", flush=True)
    set_optimizer_hyperparameters(
        optimizer,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    print(
        f"Active AdamW settings: learning_rate={args.learning_rate:g}, "
        f"weight_decay={args.weight_decay:g}",
        flush=True,
    )

    train_counts = train_samples["label_source"].value_counts().to_dict()
    validation_counts = validation_samples["label_source"].value_counts().to_dict()
    weighted_gt_share_train = weighted_gt_share(train_counts, gt_weight)
    weighted_gt_share_validation = weighted_gt_share(validation_counts, gt_weight)
    run_config = {
        "created_on": "2026-12-02",
        "architecture": architecture,
        "regime": regime_name,
        "fresh_training": args.source_model_root is None,
        "source_model_root": str(args.source_model_root) if args.source_model_root else None,
        "source_epoch": args.source_epoch,
        "selection_metric": "validation_weighted_mae_g",
        "loss": "composition-weighted MAE in standardized target space",
        "ground_truth_loss_weight": gt_weight,
        "pseudo_loss_weight": 1.0,
        "weighted_gt_share_train": weighted_gt_share_train,
        "weighted_gt_share_validation": weighted_gt_share_validation,
        "target_normalization": "unweighted mean/std of internal training split (unchanged)",
        "encoder_frozen": True,
        "pretrained_name": cache_payload["pretrained_name"],
        "pooling": ["masked_mean", "masked_max", "learned_attention"],
        "geometry_columns": cache_payload["geometry_columns"],
        "augmentation_variants": list(AUGMENTATION_VARIANTS),
        "unique_train_berries": len(train_samples),
        "augmented_train_instances": len(augmented_train),
        "validation_berries": len(validation_samples),
        "parameters": count_parameters(model),
        "device": str(device),
        "args": serializable_args(args),
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    print(
        f"[{architecture}/{regime_name}] GT weight={gt_weight:g}; "
        f"weighted GT share train={weighted_gt_share_train:.3f}, "
        f"validation={weighted_gt_share_validation:.3f}; "
        f"train={len(train_samples)}x3={len(augmented_train)}, "
        f"validation={len(validation_samples)}",
        flush=True,
    )

    for epoch in range(start_epoch, args.epochs + 1):
        optimization_loss = weighted_train_epoch(
            model, train_loader, optimizer, device, args.gradient_clip_norm
        )
        train_metrics, train_predictions = evaluate(
            model, train_eval_loader, device, target_mean, target_std
        )
        validation_metrics, validation_predictions = evaluate(
            model, validation_loader, device, target_mean, target_std
        )
        train_source_metrics = metrics_by_source(train_predictions, train_samples, gt_weight)
        validation_source_metrics = metrics_by_source(
            validation_predictions, validation_samples, gt_weight
        )
        row: dict[str, Any] = {
            "epoch": epoch,
            "learning_rate": args.learning_rate,
            "dropout": args.dropout,
            "weight_decay": args.weight_decay,
            "gt_loss_weight": gt_weight,
            "optimization_weighted_mae_standardized": optimization_loss,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"train_{key}": value for key, value in train_source_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_source_metrics.items()},
        }
        history_by_epoch[epoch] = row
        write_csv(output_dir / f"train_predictions_epoch_{epoch:03d}.csv", train_predictions)
        write_csv(
            output_dir / f"validation_predictions_epoch_{epoch:03d}.csv",
            validation_predictions,
        )
        checkpoint = {
            "architecture": architecture,
            "regime": regime_name,
            "epoch": epoch,
            "metrics": row,
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "train_generator_state": generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "target_mean": target_mean,
            "target_std": target_std,
            "geometry_mean": geometry_mean,
            "geometry_std": geometry_std,
            "run_config": run_config,
        }
        checkpoint_path = output_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        temporary_path = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(checkpoint_path)
        write_history(output_dir, history_by_epoch)
        print(
            f"[{architecture}/{regime_name}] epoch={epoch} "
            f"train MAE={train_metrics['mae_g']:.3f}g, "
            f"val weighted MAE={validation_source_metrics['weighted_mae_g']:.3f}g, "
            f"val GT MAE={validation_source_metrics['gt_mae_g']:.3f}g, "
            f"val pseudo MAE={validation_source_metrics['pseudo_mae_g']:.3f}g",
            flush=True,
        )

    if not history_by_epoch or max(history_by_epoch) < args.epochs:
        raise RuntimeError(f"Training stopped before epoch {args.epochs}")
    best = min(
        history_by_epoch.values(),
        key=lambda row: float(row["validation_weighted_mae_g"]),
    )
    best_epoch = int(best["epoch"])
    best_source = output_dir / f"checkpoint_epoch_{best_epoch:03d}.pt"
    shutil.copy2(best_source, output_dir / "checkpoint_best_weighted_validation_mae.pt")
    summary = {
        "architecture": architecture,
        "regime": regime_name,
        "best_epoch": best_epoch,
        "selection_metric": "validation_weighted_mae_g",
        "ground_truth_loss_weight": gt_weight,
        "weighted_gt_share_train": weighted_gt_share_train,
        "weighted_gt_share_validation": weighted_gt_share_validation,
        "unique_train_berries": len(train_samples),
        "augmented_train_instances": len(augmented_train),
        "validation_berries": len(validation_samples),
        **{key: value for key, value in best.items() if key != "epoch"},
        "best_checkpoint": str(output_dir / "checkpoint_best_weighted_validation_mae.pt"),
        "epochs_available": sorted(history_by_epoch),
    }
    (output_dir / "best_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    completion_marker.write_text(f"completed through epoch {args.epochs}\n")
    return summary


def parse_regime_indexes(value: str) -> set[int]:
    selected = {int(item.strip()) for item in value.split(",") if item.strip()}
    unsupported = selected - set(REGIME_GT_WEIGHTS)
    if unsupported:
        raise ValueError(f"This experiment supports only regime indexes 2-5; received {unsupported}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", required=True, choices=ARCHITECTURES)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source-model-root", type=Path)
    parser.add_argument("--source-epoch", type=int)
    parser.add_argument("--regime-indexes", default="2,3,4,5")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--attention-hidden-dim", type=int, default=128)
    parser.add_argument("--head-hidden-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    for name in ("dataset_root", "cache_root", "output_root"):
        setattr(args, name, getattr(args, name).resolve())
    if args.source_model_root is not None:
        args.source_model_root = args.source_model_root.resolve()
    if (args.source_model_root is None) != (args.source_epoch is None):
        raise ValueError("--source-model-root and --source-epoch must be provided together")
    if args.source_epoch is not None and not (1 <= args.source_epoch < args.epochs):
        raise ValueError("source epoch must be positive and lower than target epochs")
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    selected_indexes = parse_regime_indexes(args.regime_indexes)
    cache_path = args.cache_root / f"{args.architecture}.pt"
    cache_payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if cache_payload.get("architecture") != args.architecture:
        raise ValueError(f"Feature-cache architecture mismatch: {cache_path}")
    observations = pd.read_csv(args.dataset_root / "canonical_observations.csv")
    if len(observations) != len(cache_payload["observation_ids"]):
        raise ValueError("Observation manifest and feature cache have different lengths")
    device = resolve_device(args.device)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for regime_folder in sorted((args.dataset_root / "regimes").glob("regime_*")):
        regime_index = int(regime_folder.name.split("_")[1])
        if regime_index not in selected_indexes:
            continue
        set_seed(args.seed + regime_index)
        summaries.append(
            train_regime(
                args.architecture,
                regime_folder,
                observations,
                cache_payload,
                device,
                args,
            )
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len(summaries) != len(selected_indexes):
        raise ValueError(f"Expected {len(selected_indexes)} runs, completed {len(summaries)}")
    write_csv(args.output_root / f"architecture_summary_{args.architecture}.csv", summaries)
    (args.output_root / f"architecture_summary_{args.architecture}.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )
    print(f"Completed {len(summaries)} weighted regimes for {args.architecture}", flush=True)


if __name__ == "__main__":
    main()
