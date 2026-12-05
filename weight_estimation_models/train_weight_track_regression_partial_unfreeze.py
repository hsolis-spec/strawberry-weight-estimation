#!/usr/bin/env python3
"""Partially fine-tune image encoders for GT-only track weight regression."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.cache_weight_regression_features import (
    BerryVariantTransform,
    build_encoder,
)
from weight_estimation_models.weight_track_regression import (
    AUGMENTATION_VARIANTS,
    DEFAULT_SEED,
    GEOMETRY_COLUMNS,
    FeatureTrackRegressor,
    count_parameters,
    regression_metrics,
    set_seed,
)


ORIGINAL_DATASET_ROOT = (
    PROJECT_ROOT / "reports/weight_regression_experiment_nov30/prepared_datasets"
)
CLEANED_DATASET_ROOT = (
    PROJECT_ROOT
    / "reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets"
)
MODEL_ROOT = PROJECT_ROOT / "weight_estimation_models/model_cache/weight_regression_dec1"
OUTPUT_ROOT = PROJECT_ROOT / "runs/weight_regression_partial_unfreeze_gt_only_dec4"


RUNS: tuple[dict[str, Any], ...] = (
    {
        "run_id": "fresh_convnext_last_stage",
        "architecture": "convnext_tiny",
        "split_profile": "cleaned_r1",
        "dataset_root": CLEANED_DATASET_ROOT,
        "source_checkpoint": None,
        "source_epoch": 0,
        "dropout": 0.3,
        "head_learning_rate": 3e-4,
        "encoder_learning_rate": 1e-5,
        "unfreeze": "convnext_final_stage_and_output_norm",
    },
    {
        "run_id": "fresh_dinov2_last2_blocks",
        "architecture": "dinov2_vits14",
        "split_profile": "cleaned_r1",
        "dataset_root": CLEANED_DATASET_ROOT,
        "source_checkpoint": None,
        "source_epoch": 0,
        "dropout": 0.3,
        "head_learning_rate": 3e-4,
        "encoder_learning_rate": 1e-5,
        "unfreeze": "dinov2_final_2_blocks_and_output_norm",
    },
    {
        "run_id": "resume_cleaned_convnext_epoch007",
        "architecture": "convnext_tiny",
        "split_profile": "cleaned_r1",
        "dataset_root": CLEANED_DATASET_ROOT,
        "source_checkpoint": PROJECT_ROOT
        / "runs/weight_regression_cleaned_pseudo_dropout05_epochs11_20_dec3/models"
        / "convnext_tiny/regime_00_gt050_pseudo000/checkpoint_epoch_007.pt",
        "source_epoch": 7,
        "dropout": 0.3,
        "head_learning_rate": 3e-4,
        "encoder_learning_rate": 1e-5,
        "unfreeze": "convnext_final_stage_and_output_norm",
    },
    {
        "run_id": "resume_cleaned_dinov2_epoch003",
        "architecture": "dinov2_vits14",
        "split_profile": "cleaned_r1",
        "dataset_root": CLEANED_DATASET_ROOT,
        "source_checkpoint": PROJECT_ROOT
        / "runs/weight_regression_cleaned_pseudo_dropout05_epochs11_20_dec3/models"
        / "dinov2_vits14/regime_00_gt050_pseudo000/checkpoint_epoch_003.pt",
        "source_epoch": 3,
        "dropout": 0.3,
        "head_learning_rate": 3e-4,
        "encoder_learning_rate": 1e-5,
        "unfreeze": "dinov2_final_2_blocks_and_output_norm",
    },
    {
        "run_id": "resume_initial_convnext_epoch014",
        "architecture": "convnext_tiny",
        "split_profile": "initial_r1",
        "dataset_root": ORIGINAL_DATASET_ROOT,
        "source_checkpoint": PROJECT_ROOT
        / "farmshare_results/weight_regression_14x15_dropout04_dec2/models"
        / "convnext_tiny/regime_00_gt050_pseudo000/checkpoint_epoch_014.pt",
        "source_epoch": 14,
        "dropout": 0.4,
        "head_learning_rate": 3e-4,
        "encoder_learning_rate": 1e-5,
        "unfreeze": "convnext_final_stage_and_output_norm",
    },
)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def serializable_run(run: dict[str, Any]) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in run.items()
    }


def select_uniform_rows(rows: pd.DataFrame, maximum: int) -> pd.DataFrame:
    rows = rows.sort_values("observation_index").reset_index(drop=True)
    if len(rows) <= maximum:
        return rows
    indexes = np.linspace(0, len(rows) - 1, num=maximum, dtype=int)
    return rows.iloc[np.unique(indexes)].reset_index(drop=True)


def compute_normalization(
    train_samples: pd.DataFrame,
    observations: pd.DataFrame,
) -> tuple[float, float, torch.Tensor, torch.Tensor]:
    target_mean = float(train_samples["target_weight_g"].mean())
    target_std = float(train_samples["target_weight_g"].to_numpy().std(ddof=0))
    if not math.isfinite(target_std) or target_std <= 0:
        raise ValueError("Invalid training target standard deviation")
    rows = observations[observations["sample_id"].isin(train_samples["sample_id"])]
    geometry = torch.tensor(rows[list(GEOMETRY_COLUMNS)].to_numpy(dtype="float32"))
    return (
        target_mean,
        target_std,
        geometry.mean(dim=0),
        geometry.std(dim=0, unbiased=False).clamp_min(1e-8),
    )


class EndToEndTrackRegressor(nn.Module):
    def __init__(self, encoder: nn.Module, feature_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = encoder
        self.track_head = FeatureTrackRegressor(feature_dim + len(GEOMETRY_COLUMNS), dropout=dropout)

    def encode(self, images: torch.Tensor, chunk_size: int) -> torch.Tensor:
        chunks = []
        for start in range(0, len(images), chunk_size):
            encoded = self.encoder(images[start : start + chunk_size])
            if isinstance(encoded, (tuple, list)):
                encoded = encoded[0]
            if encoded.ndim > 2:
                encoded = encoded.mean(dim=tuple(range(2, encoded.ndim)))
            chunks.append(encoded.float())
        return torch.cat(chunks)

    def forward(
        self,
        images: torch.Tensor,
        geometry: torch.Tensor,
        *,
        chunk_size: int,
    ) -> torch.Tensor:
        visual = self.encode(images, chunk_size)
        features = torch.cat((visual, geometry.float()), dim=-1).unsqueeze(0)
        mask = torch.ones((1, len(images)), dtype=torch.bool, device=images.device)
        return self.track_head(features, mask).squeeze(0)


def configure_partial_unfreezing(architecture: str, encoder: nn.Module) -> list[str]:
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    if architecture == "convnext_tiny":
        for parameter in encoder.model.features[-1].parameters():
            parameter.requires_grad = True
        for parameter in encoder.model.classifier[0].parameters():
            parameter.requires_grad = True
    elif architecture == "dinov2_vits14":
        for block in encoder.blocks[-2:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for parameter in encoder.norm.parameters():
            parameter.requires_grad = True
    else:
        raise KeyError(architecture)
    names = [name for name, parameter in encoder.named_parameters() if parameter.requires_grad]
    if not names:
        raise RuntimeError(f"No encoder parameters were unfrozen for {architecture}")
    return names


def set_partial_encoder_train_mode(architecture: str, encoder: nn.Module) -> None:
    """Keep frozen layers deterministic while training only the selected tail."""
    encoder.eval()
    if architecture == "convnext_tiny":
        encoder.model.features[-1].train()
        encoder.model.classifier[0].train()
    elif architecture == "dinov2_vits14":
        for block in encoder.blocks[-2:]:
            block.train()
        encoder.norm.train()
    else:
        raise KeyError(architecture)


class TrackData:
    def __init__(
        self,
        samples: pd.DataFrame,
        observations: pd.DataFrame,
        crop_root: Path,
        transform: BerryVariantTransform,
        geometry_mean: torch.Tensor,
        geometry_std: torch.Tensor,
        max_train_views: int,
    ) -> None:
        self.samples = samples.set_index("sample_id")
        self.rows = {
            sample_id: group.sort_values("observation_index").reset_index(drop=True)
            for sample_id, group in observations.groupby("sample_id", sort=True)
            if sample_id in self.samples.index
        }
        missing = sorted(set(self.samples.index) - set(self.rows))
        if missing:
            raise ValueError(f"Samples without observations: {missing}")
        self.crop_root = crop_root
        self.transform = transform
        self.geometry_mean = geometry_mean.float()
        self.geometry_std = geometry_std.float()
        self.max_train_views = max_train_views

    def load_rows(
        self,
        sample_id: str,
        variant: str,
        *,
        training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = self.rows[sample_id]
        if training:
            rows = select_uniform_rows(rows, self.max_train_views)
        images = []
        for row in rows.itertuples(index=False):
            path = self.crop_root / str(row.crop_path)
            with Image.open(path) as image:
                images.append(self.transform(image.convert("RGB"), sample_id, variant))
        geometry = torch.tensor(rows[list(GEOMETRY_COLUMNS)].to_numpy(dtype="float32"))
        geometry = (geometry - self.geometry_mean) / self.geometry_std
        return torch.stack(images), geometry

    def target(self, sample_id: str) -> float:
        return float(self.samples.loc[sample_id, "target_weight_g"])


def load_run_data(run: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    dataset_root = Path(run["dataset_root"])
    regime = dataset_root / "regimes/regime_00_gt050_pseudo000"
    samples = pd.read_csv(regime / "samples.csv")
    observations = pd.read_csv(dataset_root / "canonical_observations.csv")
    observations = observations[observations["sample_id"].isin(samples["sample_id"])].copy()
    crop_root = ORIGINAL_DATASET_ROOT
    if len(samples) != 50 or samples["sample_id"].nunique() != 50:
        raise ValueError(f"Expected 50 GT samples for {run['run_id']}")
    counts = samples.groupby("regime_split").size().to_dict()
    if counts != {"internal_train": 40, "internal_validation": 10}:
        raise ValueError(f"Unexpected split for {run['run_id']}: {counts}")
    return samples, observations, crop_root


def validate_source_checkpoint(run: dict[str, Any]) -> dict[str, Any] | None:
    source = run["source_checkpoint"]
    if source is None:
        return None
    source = Path(source)
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if payload["architecture"] != run["architecture"]:
        raise ValueError(f"Architecture mismatch in {source}")
    if int(payload["epoch"]) != int(run["source_epoch"]):
        raise ValueError(f"Epoch mismatch in {source}")
    return payload


def trainable_encoder_state(model: EndToEndTrackRegressor) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.encoder.named_parameters()
        if parameter.requires_grad
    }


def save_checkpoint(
    path: Path,
    model: EndToEndTrackRegressor,
    payload: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    checkpoint = {
        **payload,
        "track_head_state_dict": {
            key: value.detach().cpu() for key, value in model.track_head.state_dict().items()
        },
        "trainable_encoder_state_dict": trainable_encoder_state(model),
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        checkpoint["torch_rng_state"] = torch.get_rng_state()
        checkpoint["cuda_rng_state_all"] = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        )
    torch.save(checkpoint, path)


def evaluate_samples(
    model: EndToEndTrackRegressor,
    data: TrackData,
    sample_ids: list[str],
    device: torch.device,
    target_mean: float,
    target_std: float,
    chunk_size: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    targets = []
    predictions = []
    rows = []
    with torch.inference_mode():
        for sample_id in sample_ids:
            images, geometry = data.load_rows(sample_id, "original", training=False)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                prediction_std = model(
                    images.to(device), geometry.to(device), chunk_size=chunk_size
                )
            prediction = float(prediction_std.float().cpu() * target_std + target_mean)
            target = data.target(sample_id)
            targets.append(target)
            predictions.append(prediction)
            rows.append(
                {
                    "sample_id": sample_id,
                    "target_weight_g": target,
                    "predicted_weight_g": prediction,
                    "signed_error_g": prediction - target,
                    "absolute_error_g": abs(prediction - target),
                    "views": len(data.rows[sample_id]),
                }
            )
    metrics = regression_metrics(torch.tensor(targets), torch.tensor(predictions))
    return metrics, rows


def run_training(run: dict[str, Any], args: argparse.Namespace) -> None:
    set_seed(args.seed)
    output_dir = args.output_root / str(run["run_id"])
    completion = output_dir / "COMPLETED"
    if completion.exists() and not args.overwrite:
        print(f"Already completed: {run['run_id']}", flush=True)
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    samples, observations, crop_root = load_run_data(run)
    train_samples = samples[samples["regime_split"] == "internal_train"].copy()
    validation_samples = samples[samples["regime_split"] == "internal_validation"].copy()
    source = validate_source_checkpoint(run)
    computed = compute_normalization(train_samples, observations)
    if source is None:
        target_mean, target_std, geometry_mean, geometry_std = computed
    else:
        target_mean = float(source["target_mean"])
        target_std = float(source["target_std"])
        geometry_mean = source["geometry_mean"].float()
        geometry_std = source["geometry_std"].float()
        expected_target = computed[:2]
        if not np.allclose([target_mean, target_std], expected_target, atol=1e-6):
            raise ValueError(f"Source normalization does not match split for {run['run_id']}")

    encoder, metadata = build_encoder(run["architecture"], args.model_root)
    unfrozen_names = configure_partial_unfreezing(run["architecture"], encoder)
    model = EndToEndTrackRegressor(
        encoder, int(metadata["feature_dim"]), float(run["dropout"])
    )
    if source is not None:
        model.track_head.load_state_dict(source["state_dict"])
    model = model.to(args.device)
    transform = BerryVariantTransform(metadata, args.seed)
    data = TrackData(
        samples,
        observations,
        crop_root,
        transform,
        geometry_mean,
        geometry_std,
        args.max_train_views,
    )
    train_ids = sorted(train_samples["sample_id"].astype(str))
    validation_ids = sorted(validation_samples["sample_id"].astype(str))
    train_items = [
        (sample_id, variant)
        for sample_id in train_ids
        for variant in AUGMENTATION_VARIANTS
    ]
    encoder_parameters = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": model.track_head.parameters(), "lr": float(run["head_learning_rate"])},
            {"params": encoder_parameters, "lr": float(run["encoder_learning_rate"])},
        ],
        weight_decay=args.weight_decay,
    )
    criterion = nn.L1Loss()
    run_config = {
        "created_on": "2026-12-04",
        "run": serializable_run(run),
        "training_berries": len(train_ids),
        "augmented_track_instances_per_epoch": len(train_items),
        "validation_berries": len(validation_ids),
        "max_training_views_per_track": args.max_train_views,
        "evaluation_views": "all original track views",
        "augmentation_variants": list(AUGMENTATION_VARIANTS),
        "target_mean_training_only": target_mean,
        "target_std_training_only": target_std,
        "geometry_mean_training_only": geometry_mean.tolist(),
        "geometry_std_training_only": geometry_std.tolist(),
        "unfrozen_encoder_parameter_names": unfrozen_names,
        "encoder_parameters": count_parameters(model.encoder),
        "track_head_parameters": count_parameters(model.track_head),
        "weight_decay": args.weight_decay,
        "gradient_clip_norm": args.gradient_clip_norm,
        "fine_tune_epochs": args.epochs,
        "optimizer": "AdamW initialized for partial fine-tuning",
        "loss": "MAE on standardized training target",
        "mixed_precision": "bfloat16 encoder forward on CUDA; float32 pooling head",
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    print(json.dumps(run_config, indent=2), flush=True)

    history: list[dict[str, Any]] = []
    best_mae = math.inf
    best_epoch = -1
    rng = random.Random(args.seed)
    chunk_size = args.dino_chunk_size if run["architecture"] == "dinov2_vits14" else args.convnext_chunk_size
    started = time.monotonic()
    for fine_tune_epoch in range(1, args.epochs + 1):
        model.train()
        set_partial_encoder_train_mode(run["architecture"], model.encoder)
        shuffled = train_items.copy()
        rng.shuffle(shuffled)
        optimization_loss = 0.0
        for sample_id, variant in shuffled:
            images, geometry = data.load_rows(sample_id, variant, training=True)
            target = torch.tensor(
                (data.target(sample_id) - target_mean) / target_std,
                dtype=torch.float32,
                device=args.device,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=args.device.type,
                dtype=torch.bfloat16,
                enabled=args.device.type == "cuda",
            ):
                prediction = model(
                    images.to(args.device), geometry.to(args.device), chunk_size=chunk_size
                )
                loss = criterion(prediction.float(), target)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                args.gradient_clip_norm,
            )
            optimizer.step()
            optimization_loss += float(loss.detach())

        train_metrics, train_predictions = evaluate_samples(
            model, data, train_ids, args.device, target_mean, target_std, chunk_size
        )
        validation_metrics, validation_predictions = evaluate_samples(
            model, data, validation_ids, args.device, target_mean, target_std, chunk_size
        )
        nominal_epoch = int(run["source_epoch"]) + fine_tune_epoch
        row = {
            "fine_tune_epoch": fine_tune_epoch,
            "nominal_epoch": nominal_epoch,
            "optimization_mae_standardized": optimization_loss / len(shuffled),
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
            "elapsed_seconds": time.monotonic() - started,
        }
        history.append(row)
        write_csv(output_dir / f"train_predictions_epoch_{fine_tune_epoch:03d}.csv", train_predictions)
        write_csv(
            output_dir / f"validation_predictions_epoch_{fine_tune_epoch:03d}.csv",
            validation_predictions,
        )
        common_payload = {
            "run_id": run["run_id"],
            "architecture": run["architecture"],
            "split_profile": run["split_profile"],
            "fine_tune_epoch": fine_tune_epoch,
            "nominal_epoch": nominal_epoch,
            "source_epoch": run["source_epoch"],
            "metrics": row,
            "target_mean": target_mean,
            "target_std": target_std,
            "geometry_mean": geometry_mean,
            "geometry_std": geometry_std,
            "run_config": run_config,
        }
        epoch_path = output_dir / f"checkpoint_finetune_epoch_{fine_tune_epoch:03d}.pt"
        save_checkpoint(epoch_path, model, common_payload)
        save_checkpoint(output_dir / "checkpoint_resume_latest.pt", model, common_payload, optimizer)
        if validation_metrics["mae_g"] < best_mae:
            best_mae = validation_metrics["mae_g"]
            best_epoch = fine_tune_epoch
            shutil.copy2(epoch_path, output_dir / "checkpoint_best_validation_mae.pt")
        write_csv(output_dir / "history.csv", history)
        print(
            f"[{run['run_id']}] ft_epoch={fine_tune_epoch:02d} "
            f"train_mae={train_metrics['mae_g']:.3f} "
            f"val_mae={validation_metrics['mae_g']:.3f}",
            flush=True,
        )

    summary = {
        "run_id": run["run_id"],
        "architecture": run["architecture"],
        "split_profile": run["split_profile"],
        "source_epoch": run["source_epoch"],
        "best_fine_tune_epoch": best_epoch,
        "best_nominal_epoch": int(run["source_epoch"]) + best_epoch,
        "best_validation_mae_g": best_mae,
        "best_history": history[best_epoch - 1],
    }
    (output_dir / "best_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    completion.write_text(json.dumps(summary, indent=2) + "\n")


def preflight(args: argparse.Namespace) -> None:
    if len(RUNS) != 5:
        raise AssertionError("Expected exactly five experiment runs")
    for run in RUNS:
        samples, observations, crop_root = load_run_data(run)
        source = validate_source_checkpoint(run)
        encoder, metadata = build_encoder(run["architecture"], args.model_root)
        names = configure_partial_unfreezing(run["architecture"], encoder)
        head = FeatureTrackRegressor(int(metadata["feature_dim"]) + len(GEOMETRY_COLUMNS), dropout=run["dropout"])
        if source is not None:
            head.load_state_dict(source["state_dict"])
        first = observations.iloc[0]
        crop = crop_root / str(first["crop_path"])
        if not crop.is_file() or crop.stat().st_size == 0:
            raise FileNotFoundError(crop)
        print(
            f"OK {run['run_id']}: samples={len(samples)}, observations={len(observations)}, "
            f"unfrozen_tensors={len(names)}, image_size={metadata['image_size']}",
            flush=True,
        )
    print("PRECHECK PASSED: five-run partial-unfreezing screen is ready.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-index", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-train-views", type=int, default=16)
    parser.add_argument("--convnext-chunk-size", type=int, default=16)
    parser.add_argument("--dino-chunk-size", type=int, default=4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.device == "auto":
        args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        args.device = torch.device(args.device)
    return args


def main() -> None:
    args = parse_args()
    if args.preflight_only:
        preflight(args)
        return
    if not 0 <= args.run_index < len(RUNS):
        raise ValueError(f"run-index must be in [0, {len(RUNS) - 1}]")
    if args.device.type != "cuda":
        raise RuntimeError("Partial encoder fine-tuning requires a CUDA GPU")
    run_training(RUNS[args.run_index], args)


if __name__ == "__main__":
    main()
