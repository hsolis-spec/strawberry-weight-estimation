#!/usr/bin/env python3
"""Cache three frozen-encoder feature variants for every strawberry frame."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.weight_track_regression import (
    ARCHITECTURES,
    AUGMENTATION_VARIANTS,
    DEFAULT_SEED,
    GEOMETRY_COLUMNS,
    berry_rotation_angle,
)


DEFAULT_DATASET_ROOT = PROJECT_ROOT / "reports/weight_regression_experiment_nov30/prepared_datasets"
DEFAULT_CACHE_ROOT = PROJECT_ROOT / "runs/weight_regression_14x3_dec1/feature_cache"
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "weight_estimation_models/model_cache/weight_regression_dec1"


class ConvNeXtTinyEncoder(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.model.features(images)
        features = self.model.avgpool(features)
        features = self.model.classifier[0](features)
        return self.model.classifier[1](features)


def build_encoder(architecture: str, model_root: Path) -> tuple[nn.Module, dict[str, object]]:
    if architecture == "convnext_tiny":
        checkpoint = model_root / "convnext_tiny-983f1562.pth"
        model = models.convnext_tiny(weights=None)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return ConvNeXtTinyEncoder(model), {
            "feature_dim": 768,
            "image_size": 224,
            "mean": (0.485, 0.456, 0.406),
            "std": (0.229, 0.224, 0.225),
            "interpolation": "bilinear",
            "pretrained_name": "torchvision ConvNeXt-Tiny ImageNet-1K V1",
            "checkpoint": str(checkpoint),
        }
    if architecture == "dinov2_vits14":
        try:
            import timm
        except ImportError as error:
            raise ImportError("DINOv2 feature caching requires timm==1.0.28") from error
        checkpoint = model_root / "dinov2_vits14_pretrain.pth"
        model = timm.create_model(
            "vit_small_patch14_dinov2",
            pretrained=False,
            num_classes=0,
        )
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        incompatible = model.load_state_dict(state_dict, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys != ["mask_token"]:
            raise ValueError(
                "Unexpected DINOv2 checkpoint mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        return model, {
            "feature_dim": int(model.num_features),
            "image_size": 518,
            "mean": (0.485, 0.456, 0.406),
            "std": (0.229, 0.224, 0.225),
            "interpolation": "bicubic",
            "pretrained_name": "DINOv2 ViT-S/14 LVD-142M",
            "checkpoint": str(checkpoint),
        }
    raise KeyError(f"Unknown architecture: {architecture}")


class BerryVariantTransform:
    def __init__(self, metadata: dict[str, object], seed: int) -> None:
        self.image_size = int(metadata["image_size"])
        self.mean = tuple(float(value) for value in metadata["mean"])
        self.std = tuple(float(value) for value in metadata["std"])
        self.fill = tuple(int(round(value * 255)) for value in self.mean)
        self.interpolation = (
            InterpolationMode.BICUBIC
            if metadata["interpolation"] == "bicubic"
            else InterpolationMode.BILINEAR
        )
        self.seed = seed
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=self.mean, std=self.std)

    def pad_to_square(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        side = max(width, height)
        left = (side - width) // 2
        top = (side - height) // 2
        return ImageOps.expand(
            image,
            (left, top, side - width - left, side - height - top),
            fill=self.fill,
        )

    def __call__(self, image: Image.Image, sample_id: str, variant: str) -> torch.Tensor:
        image = self.pad_to_square(image)
        if variant == "horizontal_flip":
            image = F.hflip(image)
        elif variant == "random_rotation":
            image = F.rotate(
                image,
                berry_rotation_angle(sample_id, self.seed),
                interpolation=InterpolationMode.BILINEAR,
                fill=self.fill,
            )
        elif variant != "original":
            raise ValueError(f"Unknown augmentation variant: {variant}")
        image = F.resize(
            image,
            [self.image_size, self.image_size],
            interpolation=self.interpolation,
            antialias=True,
        )
        return self.normalize(self.to_tensor(image))


class ObservationVariantDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, dataset_root: Path, transform: BerryVariantTransform) -> None:
        self.rows = rows.reset_index(drop=True)
        self.dataset_root = dataset_root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[int, torch.Tensor]:
        row = self.rows.iloc[index]
        with Image.open(self.dataset_root / row["crop_path"]) as image:
            image = image.convert("RGB")
            variants = [
                self.transform(image, str(row["sample_id"]), variant)
                for variant in AUGMENTATION_VARIANTS
            ]
        return index, torch.stack(variants)


def resolve_device(value: str) -> torch.device:
    if value != "auto":
        return torch.device(value)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def validate_cache(path: Path, architecture: str, observation_count: int) -> bool:
    if not path.exists():
        return False
    payload = torch.load(path, map_location="cpu", weights_only=False)
    features = payload.get("features")
    geometry = payload.get("geometry")
    valid = (
        payload.get("architecture") == architecture
        and payload.get("variants") == list(AUGMENTATION_VARIANTS)
        and isinstance(features, torch.Tensor)
        and features.shape[0] == observation_count
        and features.shape[1] == len(AUGMENTATION_VARIANTS)
        and isinstance(geometry, torch.Tensor)
        and geometry.shape == (observation_count, len(GEOMETRY_COLUMNS))
        and torch.isfinite(features).all()
        and torch.isfinite(geometry).all()
    )
    if not valid:
        raise ValueError(f"Existing cache failed validation: {path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", required=True, choices=ARCHITECTURES)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--frame-batch-size", type=int, default=16)
    parser.add_argument("--encoder-chunk-size", type=int, default=48)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--expected-observations", type=int, default=24816)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    cache_root = args.cache_root.resolve()
    model_root = args.model_root.resolve()
    observations = pd.read_csv(dataset_root / "canonical_observations.csv")
    if len(observations) != args.expected_observations:
        raise ValueError(
            f"Expected {args.expected_observations:,} observations, found {len(observations):,}"
        )
    if observations["observation_id"].duplicated().any():
        raise ValueError("Observation IDs are not unique")
    missing = [
        str(path)
        for path in (dataset_root / value for value in observations["crop_path"])
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing crop files, first examples: {missing[:5]}")
    if observations[list(GEOMETRY_COLUMNS)].isna().any().any():
        raise ValueError("Geometry metadata contains missing values")

    encoder, metadata = build_encoder(args.architecture, model_root)
    print(json.dumps(metadata, indent=2), flush=True)
    transform = BerryVariantTransform(metadata, args.seed)
    if args.preflight_only:
        row = observations.iloc[0]
        with Image.open(dataset_root / row["crop_path"]) as image:
            tensors = [
                transform(image.convert("RGB"), str(row["sample_id"]), variant)
                for variant in AUGMENTATION_VARIANTS
            ]
        expected_shape = (3, int(metadata["image_size"]), int(metadata["image_size"]))
        if any(tuple(tensor.shape) != expected_shape for tensor in tensors):
            raise ValueError("Preflight transform shape mismatch")
        print(f"PREFLIGHT PASSED: {args.architecture}", flush=True)
        return

    cache_root.mkdir(parents=True, exist_ok=True)
    output_path = cache_root / f"{args.architecture}.pt"
    if output_path.exists() and not args.overwrite:
        if validate_cache(output_path, args.architecture, len(observations)):
            print(f"Validated existing cache: {output_path}", flush=True)
            return

    device = resolve_device(args.device)
    encoder = encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    dataset = ObservationVariantDataset(observations, dataset_root, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.frame_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    feature_dim = int(metadata["feature_dim"])
    features = torch.empty(
        len(observations), len(AUGMENTATION_VARIANTS), feature_dim, dtype=torch.float16
    )
    started = time.monotonic()
    with torch.inference_mode():
        for batch_number, (indexes, images) in enumerate(loader, start=1):
            batch_size, variant_count = images.shape[:2]
            flattened = images.flatten(0, 1).to(device, non_blocking=True)
            chunks = []
            for start in range(0, len(flattened), args.encoder_chunk_size):
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=device.type == "cuda",
                ):
                    encoded = encoder(flattened[start : start + args.encoder_chunk_size])
                if isinstance(encoded, (tuple, list)):
                    encoded = encoded[0]
                if encoded.ndim > 2:
                    encoded = encoded.mean(dim=tuple(range(2, encoded.ndim)))
                chunks.append(encoded.float().cpu())
            encoded = torch.cat(chunks).reshape(batch_size, variant_count, feature_dim)
            features[indexes] = encoded.to(torch.float16)
            if batch_number == 1 or batch_number % 50 == 0 or batch_number == len(loader):
                processed = min(batch_number * args.frame_batch_size, len(dataset))
                print(
                    f"[{args.architecture}] {processed}/{len(dataset)} observations "
                    f"({time.monotonic() - started:.1f}s)",
                    flush=True,
                )

    geometry = torch.tensor(
        observations[list(GEOMETRY_COLUMNS)].to_numpy(dtype="float32"), dtype=torch.float32
    )
    if not torch.isfinite(features).all() or not torch.isfinite(geometry).all():
        raise ValueError("Feature cache contains NaN or Inf")
    payload = {
        "created_on": "2026-12-01",
        "architecture": args.architecture,
        "encoder_frozen": True,
        "pretrained_name": metadata["pretrained_name"],
        "checkpoint": metadata["checkpoint"],
        "feature_dim": feature_dim,
        "image_size": metadata["image_size"],
        "mean": metadata["mean"],
        "std": metadata["std"],
        "pad_to_square": True,
        "padding_fill": "encoder_mean_rgb",
        "variants": list(AUGMENTATION_VARIANTS),
        "rotation_range_degrees": [-5.0, 5.0],
        "rotation_seed": args.seed,
        "rotation_angle_by_sample": {
            sample_id: berry_rotation_angle(sample_id, args.seed)
            for sample_id in sorted(observations["sample_id"].unique())
        },
        "geometry_columns": list(GEOMETRY_COLUMNS),
        "observation_ids": observations["observation_id"].astype(str).tolist(),
        "sample_ids": observations["sample_id"].astype(str).tolist(),
        "features": features,
        "geometry": geometry,
    }
    temporary = output_path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(output_path)
    summary = {
        "architecture": args.architecture,
        "observations": len(observations),
        "variants_per_observation": len(AUGMENTATION_VARIANTS),
        "encoded_images": len(observations) * len(AUGMENTATION_VARIANTS),
        "feature_dim": feature_dim,
        "cache_bytes": output_path.stat().st_size,
        "elapsed_seconds": time.monotonic() - started,
    }
    (cache_root / f"{args.architecture}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
