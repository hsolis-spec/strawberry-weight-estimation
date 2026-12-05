#!/usr/bin/env python3
"""Train all seven weight-regression regimes from cached frozen features."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/weight_regression_14x3_dec1/models"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class CachedTrackDataset(Dataset):
    def __init__(
        self,
        sample_rows: pd.DataFrame,
        observations: pd.DataFrame,
        cache_payload: dict[str, Any],
        *,
        target_mean: float,
        target_std: float,
        geometry_mean: torch.Tensor,
        geometry_std: torch.Tensor,
        augmented: bool,
    ) -> None:
        self.features = cache_payload["features"]
        self.geometry = cache_payload["geometry"]
        self.target_mean = target_mean
        self.target_std = target_std
        cache_lookup = {
            observation_id: index
            for index, observation_id in enumerate(cache_payload["observation_ids"])
        }
        observations = observations[observations["sample_id"].isin(sample_rows["sample_id"])].copy()
        observations["cache_index"] = observations["observation_id"].map(cache_lookup)
        if observations["cache_index"].isna().any():
            missing = observations.loc[observations["cache_index"].isna(), "observation_id"].head()
            raise ValueError(f"Observations missing from feature cache:\n{missing}")
        self.indices_by_sample = {
            sample_id: group.sort_values("observation_index")["cache_index"].astype(int).tolist()
            for sample_id, group in observations.groupby("sample_id", sort=True)
        }
        self.targets = sample_rows.set_index("sample_id")["target_weight_g"].astype(float).to_dict()
        missing_samples = sorted(set(self.targets) - set(self.indices_by_sample))
        if missing_samples:
            raise ValueError(f"Samples without cached observations: {missing_samples}")
        variants = range(len(AUGMENTATION_VARIANTS)) if augmented else (0,)
        self.items = [
            (sample_id, variant_index)
            for sample_id in sorted(self.targets)
            for variant_index in variants
        ]
        self.geometry_mean = geometry_mean.float()
        self.geometry_std = geometry_std.float()

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_id, variant_index = self.items[index]
        frame_indices = self.indices_by_sample[sample_id]
        visual = self.features[frame_indices, variant_index].float()
        geometry = (self.geometry[frame_indices].float() - self.geometry_mean) / self.geometry_std
        features = torch.cat((visual, geometry), dim=-1)
        target_g = float(self.targets[sample_id])
        return {
            "sample_id": sample_id,
            "variant": AUGMENTATION_VARIANTS[variant_index],
            "features": features,
            "target_standardized": torch.tensor(
                (target_g - self.target_mean) / self.target_std, dtype=torch.float32
            ),
            "target_g": torch.tensor(target_g, dtype=torch.float32),
        }


def collate_tracks(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_frames = max(len(item["features"]) for item in batch)
    feature_dim = batch[0]["features"].shape[-1]
    features = torch.zeros(len(batch), max_frames, feature_dim, dtype=torch.float32)
    frame_mask = torch.zeros(len(batch), max_frames, dtype=torch.bool)
    for index, item in enumerate(batch):
        count = len(item["features"])
        features[index, :count] = item["features"]
        frame_mask[index, :count] = True
    return {
        "sample_ids": [item["sample_id"] for item in batch],
        "variants": [item["variant"] for item in batch],
        "features": features,
        "frame_mask": frame_mask,
        "targets_standardized": torch.stack([item["target_standardized"] for item in batch]),
        "targets_g": torch.stack([item["target_g"] for item in batch]),
    }


def resolve_device(value: str) -> torch.device:
    if value != "auto":
        return torch.device(value)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch(
    model: FeatureTrackRegressor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    gradient_clip_norm: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    for batch in loader:
        features = batch["features"].to(device, non_blocking=True)
        frame_mask = batch["frame_mask"].to(device, non_blocking=True)
        targets = batch["targets_standardized"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        predictions = model(features, frame_mask)
        loss = criterion(predictions, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        total_loss += float(loss.detach()) * len(targets)
        total_items += len(targets)
    return total_loss / max(1, total_items)


def evaluate(
    model: FeatureTrackRegressor,
    loader: DataLoader,
    device: torch.device,
    target_mean: float,
    target_std: float,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    target_batches = []
    prediction_batches = []
    sample_ids: list[str] = []
    with torch.inference_mode():
        for batch in loader:
            predictions_standardized = model(
                batch["features"].to(device, non_blocking=True),
                batch["frame_mask"].to(device, non_blocking=True),
            )
            predictions_g = predictions_standardized.cpu() * target_std + target_mean
            target_batches.append(batch["targets_g"].cpu())
            prediction_batches.append(predictions_g)
            sample_ids.extend(batch["sample_ids"])
    targets = torch.cat(target_batches)
    predictions = torch.cat(prediction_batches)
    metrics = regression_metrics(targets, predictions)
    rows = [
        {
            "sample_id": sample_id,
            "target_weight_g": float(target),
            "predicted_weight_g": float(prediction),
            "signed_error_g": float(prediction - target),
            "absolute_error_g": float(abs(prediction - target)),
        }
        for sample_id, target, prediction in zip(sample_ids, targets, predictions)
    ]
    return metrics, rows


def train_regime(
    architecture: str,
    regime_folder: Path,
    observations: pd.DataFrame,
    cache_payload: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    regime_name = regime_folder.name
    output_dir = args.output_root / architecture / regime_name
    completion_marker = output_dir / "COMPLETED"
    if completion_marker.exists() and not args.overwrite:
        summary = json.loads((output_dir / "best_summary.json").read_text())
        print(f"Skipping completed run: {architecture}/{regime_name}", flush=True)
        return summary
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(regime_folder / "samples.csv")
    train_samples = samples[samples["regime_split"] == "internal_train"].copy()
    validation_samples = samples[samples["regime_split"] == "internal_validation"].copy()
    if len(train_samples) + len(validation_samples) != len(samples):
        raise ValueError(f"Unexpected split values in {regime_folder}")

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
    }
    augmented_train = CachedTrackDataset(train_samples, augmented=True, **common)
    original_train = CachedTrackDataset(train_samples, augmented=False, **common)
    validation = CachedTrackDataset(validation_samples, augmented=False, **common)
    generator = torch.Generator().manual_seed(args.seed + int(regime_name.split("_")[1]))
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

    input_dim = int(cache_payload["feature_dim"]) + int(cache_payload["geometry"].shape[1])
    model = FeatureTrackRegressor(
        input_dim,
        attention_hidden_dim=args.attention_hidden_dim,
        head_hidden_dim=args.head_hidden_dim,
        dropout=args.dropout,
    ).to(device)
    criterion = torch.nn.L1Loss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    run_config = {
        "created_on": "2026-12-01",
        "architecture": architecture,
        "regime": regime_name,
        "encoder_frozen": True,
        "pretrained_name": cache_payload["pretrained_name"],
        "pooling": ["masked_mean", "masked_max", "learned_attention"],
        "geometry_columns": cache_payload["geometry_columns"],
        "augmentation_variants": list(AUGMENTATION_VARIANTS),
        "unique_train_berries": len(train_samples),
        "augmented_train_instances": len(augmented_train),
        "validation_berries": len(validation_samples),
        "target_mean_training_only": target_mean,
        "target_std_training_only": target_std,
        "geometry_mean_training_only": geometry_mean.tolist(),
        "geometry_std_training_only": geometry_std.tolist(),
        "parameters": count_parameters(model),
        "device": str(device),
        "args": serializable_args(args),
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    print(
        f"[{architecture}/{regime_name}] train={len(train_samples)}x3={len(augmented_train)} "
        f"validation={len(validation_samples)}",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for epoch in range(1, args.epochs + 1):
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
        history.append(row)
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
            "target_mean": target_mean,
            "target_std": target_std,
            "geometry_mean": geometry_mean,
            "geometry_std": geometry_std,
            "optimizer_state_dict": optimizer.state_dict(),
            "train_generator_state": generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "run_config": run_config,
        }
        torch.save(checkpoint, output_dir / f"checkpoint_epoch_{epoch:03d}.pt")
        if best is None or row["validation_mae_g"] < best["validation_mae_g"]:
            best = row.copy()
            torch.save(checkpoint, output_dir / "checkpoint_best_validation_mae.pt")
        print(
            f"[{architecture}/{regime_name}] epoch={epoch} "
            f"train_MAE={train_metrics['mae_g']:.3f}g "
            f"validation_MAE={validation_metrics['mae_g']:.3f}g",
            flush=True,
        )

    if best is None:
        raise RuntimeError("No epochs were completed")
    write_csv(output_dir / "history.csv", history)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    summary = {
        "architecture": architecture,
        "regime": regime_name,
        "best_epoch": int(best["epoch"]),
        "unique_train_berries": len(train_samples),
        "augmented_train_instances": len(augmented_train),
        "validation_berries": len(validation_samples),
        **{key: value for key, value in best.items() if key != "epoch"},
        "best_checkpoint": str(output_dir / "checkpoint_best_validation_mae.pt"),
    }
    (output_dir / "best_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    completion_marker.write_text("completed\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", required=True, choices=ARCHITECTURES)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--attention-hidden-dim", type=int, default=128)
    parser.add_argument("--head-hidden-dim", type=int, default=256)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.dataset_root = args.dataset_root.resolve()
    args.cache_root = args.cache_root.resolve()
    args.output_root = args.output_root.resolve()
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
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
    write_csv(args.output_root / f"architecture_summary_{args.architecture}.csv", summaries)
    (args.output_root / f"architecture_summary_{args.architecture}.json").write_text(
        json.dumps(summaries, indent=2) + "\n"
    )
    print(f"Completed {len(summaries)} regimes for {args.architecture}", flush=True)


if __name__ == "__main__":
    main()
