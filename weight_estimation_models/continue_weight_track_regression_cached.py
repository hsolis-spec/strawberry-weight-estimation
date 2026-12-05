#!/usr/bin/env python3
"""Continue cached-feature regressors while preserving restart state."""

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
    train_epoch,
    write_csv,
)
from weight_estimation_models.weight_track_regression import (
    ARCHITECTURES,
    AUGMENTATION_VARIANTS,
    DEFAULT_SEED,
    FeatureTrackRegressor,
    count_parameters,
    serializable_args,
    set_seed,
)


DEFAULT_DATASET_ROOT = PROJECT_ROOT / "reports/weight_regression_experiment_nov30/prepared_datasets"
DEFAULT_CACHE_ROOT = PROJECT_ROOT / "runs/weight_regression_14x3_dec1/feature_cache"
DEFAULT_SOURCE_MODEL_ROOT = PROJECT_ROOT / "runs/weight_regression_14x3_dec1/models"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/weight_regression_14x10_dec2/models"


def write_history(output_dir: Path, history_by_epoch: dict[int, dict[str, Any]]) -> None:
    history = [history_by_epoch[epoch] for epoch in sorted(history_by_epoch)]
    write_csv(output_dir / "history.csv", history)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")


def copy_source_artifacts(source_dir: Path, output_dir: Path, source_epoch: int) -> None:
    patterns = (
        "checkpoint_epoch_{epoch:03d}.pt",
        "train_predictions_epoch_{epoch:03d}.csv",
        "validation_predictions_epoch_{epoch:03d}.csv",
    )
    for epoch in range(1, source_epoch + 1):
        for pattern in patterns:
            source = source_dir / pattern.format(epoch=epoch)
            destination = output_dir / source.name
            if not source.is_file():
                raise FileNotFoundError(f"Missing source artifact: {source}")
            if not destination.exists():
                shutil.copy2(source, destination)
    source_config = source_dir / "run_config.json"
    if source_config.is_file() and not (output_dir / "source_run_config.json").exists():
        shutil.copy2(source_config, output_dir / "source_run_config.json")


def optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def set_optimizer_hyperparameters(
    optimizer: torch.optim.Optimizer,
    *,
    learning_rate: float,
    weight_decay: float,
) -> None:
    """Apply requested settings after loading checkpoint parameter groups."""
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
        group["weight_decay"] = weight_decay


def load_history(source_dir: Path, output_dir: Path, source_epoch: int) -> dict[int, dict[str, Any]]:
    source = pd.read_csv(source_dir / "history.csv")
    source = source[source["epoch"] <= source_epoch]
    history = {int(row["epoch"]): row for row in source.to_dict(orient="records")}
    output_history = output_dir / "history.csv"
    if output_history.is_file():
        for row in pd.read_csv(output_history).to_dict(orient="records"):
            history[int(row["epoch"])] = row
    return history


def continuation_checkpoints(output_dir: Path, source_epoch: int) -> list[tuple[int, Path]]:
    checkpoints: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint_epoch_*.pt"):
        epoch = int(path.stem.rsplit("_", 1)[1])
        if epoch > source_epoch:
            checkpoints.append((epoch, path))
    return sorted(checkpoints)


def continue_regime(
    architecture: str,
    regime_folder: Path,
    observations: pd.DataFrame,
    cache_payload: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    regime_name = regime_folder.name
    regime_index = int(regime_name.split("_")[1])
    source_dir = args.source_model_root / architecture / regime_name
    output_dir = args.output_root / architecture / regime_name
    completion_marker = output_dir / "COMPLETED"
    if completion_marker.exists():
        completed_history = output_dir / "history.csv"
        completed_through = 0
        if completed_history.is_file():
            completed_through = int(pd.read_csv(completed_history)["epoch"].max())
        if completed_through >= args.end_epoch:
            summary = json.loads((output_dir / "best_summary.json").read_text())
            print(f"Skipping completed continuation: {architecture}/{regime_name}", flush=True)
            return summary
        completion_marker.unlink()
        print(
            f"Extending prior continuation from epoch {completed_through} "
            f"through epoch {args.end_epoch}: {architecture}/{regime_name}",
            flush=True,
        )
    source_checkpoint_path = source_dir / f"checkpoint_epoch_{args.source_epoch:03d}.pt"
    if not source_checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing source checkpoint: {source_checkpoint_path}")
    source_checkpoint = torch.load(source_checkpoint_path, map_location="cpu", weights_only=False)
    if source_checkpoint.get("architecture") != architecture:
        raise ValueError(f"Architecture mismatch in {source_checkpoint_path}")
    if source_checkpoint.get("regime") != regime_name:
        raise ValueError(f"Regime mismatch in {source_checkpoint_path}")
    if int(source_checkpoint.get("epoch", -1)) != args.source_epoch:
        raise ValueError(f"Source checkpoint is not epoch {args.source_epoch}: {source_checkpoint_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    copy_source_artifacts(source_dir, output_dir, args.source_epoch)
    history_by_epoch = load_history(source_dir, output_dir, args.source_epoch)
    samples = pd.read_csv(regime_folder / "samples.csv")
    train_samples = samples[samples["regime_split"] == "internal_train"].copy()
    validation_samples = samples[samples["regime_split"] == "internal_validation"].copy()
    target_mean = float(source_checkpoint["target_mean"])
    target_std = float(source_checkpoint["target_std"])
    if not math.isfinite(target_std) or target_std <= 0:
        raise ValueError(f"Invalid target standard deviation for {regime_name}")
    geometry_mean = source_checkpoint["geometry_mean"].float()
    geometry_std = source_checkpoint["geometry_std"].float()

    common = {
        "observations": observations,
        "cache_payload": cache_payload,
        "target_mean": target_mean,
        "target_std": target_std,
        "geometry_mean": geometry_mean,
        "geometry_std": geometry_std,
    }
    augmented_train = CachedTrackDataset(train_samples, augmented=True, **common)
    original_train = CachedTrackDataset(train_samples, augmented=False, **common)
    validation = CachedTrackDataset(validation_samples, augmented=False, **common)
    generator = torch.Generator().manual_seed(args.seed + regime_index + 4000)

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
    resumed = continuation_checkpoints(output_dir, args.source_epoch)
    if resumed:
        current_epoch, resume_path = resumed[-1]
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if "optimizer_state_dict" not in checkpoint:
            raise ValueError(f"Continuation checkpoint lacks optimizer state: {resume_path}")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        optimizer_to_device(optimizer, device)
        generator.set_state(checkpoint["train_generator_state"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint.get("cuda_rng_state_all"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        if current_epoch not in history_by_epoch:
            history_by_epoch[current_epoch] = checkpoint["metrics"]
        print(f"Resuming exact optimizer state from {resume_path}", flush=True)
    else:
        current_epoch = args.source_epoch
        model.load_state_dict(source_checkpoint["state_dict"])
        if "optimizer_state_dict" in source_checkpoint:
            optimizer.load_state_dict(source_checkpoint["optimizer_state_dict"])
            optimizer_to_device(optimizer, device)
            if "train_generator_state" in source_checkpoint:
                generator.set_state(source_checkpoint["train_generator_state"])
            if "torch_rng_state" in source_checkpoint:
                torch.set_rng_state(source_checkpoint["torch_rng_state"])
            if device.type == "cuda" and source_checkpoint.get("cuda_rng_state_all"):
                torch.cuda.set_rng_state_all(source_checkpoint["cuda_rng_state_all"])
            print(
                f"Starting epoch {current_epoch + 1} with model, AdamW, and RNG state "
                f"from epoch {current_epoch}.",
                flush=True,
            )
        else:
            print(
                f"Starting epoch {current_epoch + 1} from epoch-{current_epoch} weights; "
                "AdamW state begins fresh because the source checkpoint did not save it.",
                flush=True,
            )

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

    train_loader = DataLoader(
        augmented_train,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=collate_tracks,
        pin_memory=device.type == "cuda",
    )
    train_eval_loader = DataLoader(
        original_train,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_tracks,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_tracks,
        pin_memory=device.type == "cuda",
    )
    criterion = torch.nn.L1Loss()
    run_config = {
        "created_on": "2026-12-02",
        "architecture": architecture,
        "regime": regime_name,
        "source_run": str(source_dir),
        "source_epoch": args.source_epoch,
        "end_epoch": args.end_epoch,
        "optimizer_transition_note": (
            "Source AdamW and RNG state is restored when present. Requested learning rate and "
            "weight decay are then applied explicitly to every optimizer parameter group."
        ),
        "encoder_frozen": True,
        "pretrained_name": cache_payload["pretrained_name"],
        "pooling": ["masked_mean", "masked_max", "learned_attention"],
        "augmentation_variants": list(AUGMENTATION_VARIANTS),
        "unique_train_berries": len(train_samples),
        "augmented_train_instances": len(augmented_train),
        "validation_berries": len(validation_samples),
        "parameters": count_parameters(model),
        "device": str(device),
        "args": serializable_args(args),
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")

    for epoch in range(current_epoch + 1, args.end_epoch + 1):
        optimization_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            args.gradient_clip_norm,
        )
        train_metrics, train_predictions = evaluate(
            model, train_eval_loader, device, target_mean, target_std
        )
        validation_metrics, validation_predictions = evaluate(
            model, validation_loader, device, target_mean, target_std
        )
        row: dict[str, Any] = {
            "epoch": epoch,
            "optimization_mae_standardized": optimization_loss,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        }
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
        history_by_epoch[epoch] = row
        write_history(output_dir, history_by_epoch)
        print(
            f"[{architecture}/{regime_name}] epoch={epoch} "
            f"train_MAE={train_metrics['mae_g']:.3f}g "
            f"validation_MAE={validation_metrics['mae_g']:.3f}g",
            flush=True,
        )

    if max(history_by_epoch) < args.end_epoch:
        raise RuntimeError(f"Continuation stopped before epoch {args.end_epoch}")
    best = min(history_by_epoch.values(), key=lambda row: float(row["validation_mae_g"]))
    best_epoch = int(best["epoch"])
    best_source = output_dir / f"checkpoint_epoch_{best_epoch:03d}.pt"
    if not best_source.is_file():
        raise FileNotFoundError(f"Missing best epoch checkpoint: {best_source}")
    shutil.copy2(best_source, output_dir / "checkpoint_best_validation_mae.pt")
    summary = {
        "architecture": architecture,
        "regime": regime_name,
        "best_epoch": best_epoch,
        "unique_train_berries": len(train_samples),
        "augmented_train_instances": len(augmented_train),
        "validation_berries": len(validation_samples),
        **{key: value for key, value in best.items() if key != "epoch"},
        "best_checkpoint": str(output_dir / "checkpoint_best_validation_mae.pt"),
        "epochs_available": sorted(history_by_epoch),
    }
    (output_dir / "best_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    completion_marker.write_text(f"completed through epoch {args.end_epoch}\n")
    return summary


def parse_regime_indexes(value: str) -> set[int] | None:
    if value == "all":
        return None
    return {int(item.strip()) for item in value.split(",") if item.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", required=True, choices=ARCHITECTURES)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--source-model-root", type=Path, default=DEFAULT_SOURCE_MODEL_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source-epoch", type=int, default=3)
    parser.add_argument("--end-epoch", type=int, default=10)
    parser.add_argument("--regime-indexes", default="all")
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

    for name in ("dataset_root", "cache_root", "source_model_root", "output_root"):
        setattr(args, name, getattr(args, name).resolve())
    if args.end_epoch <= args.source_epoch:
        raise ValueError("end_epoch must be greater than source_epoch")
    cache_path = args.cache_root / f"{args.architecture}.pt"
    cache_payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if cache_payload.get("architecture") != args.architecture:
        raise ValueError(f"Feature-cache architecture mismatch: {cache_path}")
    observations = pd.read_csv(args.dataset_root / "canonical_observations.csv")
    if len(observations) != len(cache_payload["observation_ids"]):
        raise ValueError("Observation manifest and feature cache have different lengths")
    selected_indexes = parse_regime_indexes(args.regime_indexes)
    device = resolve_device(args.device)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    regime_folders = sorted((args.dataset_root / "regimes").glob("regime_*"))
    for regime_folder in regime_folders:
        regime_index = int(regime_folder.name.split("_")[1])
        if selected_indexes is not None and regime_index not in selected_indexes:
            continue
        set_seed(args.seed + regime_index)
        summaries.append(
            continue_regime(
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
    if not summaries:
        raise ValueError("No regimes selected")
    write_csv(args.output_root / f"architecture_summary_{args.architecture}.csv", summaries)
    (args.output_root / f"architecture_summary_{args.architecture}.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )
    print(
        f"Completed {len(summaries)} continuations for {args.architecture} "
        f"through epoch {args.end_epoch}",
        flush=True,
    )


if __name__ == "__main__":
    main()
