"""Track-level weight regression from cached frame embeddings."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


ARCHITECTURES = ("convnext_tiny", "dinov2_vits14")
AUGMENTATION_VARIANTS = ("original", "horizontal_flip", "random_rotation")
GEOMETRY_COLUMNS = (
    "box_width_fraction",
    "box_height_fraction",
    "box_area_fraction",
    "box_aspect_ratio",
)
DEFAULT_SEED = 20261201


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def berry_rotation_angle(sample_id: str, seed: int = DEFAULT_SEED) -> float:
    """Return one reproducible angle in [-5, 5] degrees per physical berry."""
    generator = random.Random(f"{seed}:{sample_id}")
    return generator.uniform(-5.0, 5.0)


def regression_metrics(targets: torch.Tensor, predictions: torch.Tensor) -> dict[str, float]:
    targets = targets.detach().float().cpu().reshape(-1)
    predictions = predictions.detach().float().cpu().reshape(-1)
    errors = predictions - targets
    mae = errors.abs().mean()
    rmse = errors.square().mean().sqrt()
    denominator = ((targets - targets.mean()) ** 2).sum()
    r2 = 1.0 - errors.square().sum() / denominator if denominator > 0 else torch.tensor(float("nan"))
    return {
        "mae_g": float(mae),
        "rmse_g": float(rmse),
        "mean_signed_error_g": float(errors.mean()),
        "r2": float(r2),
    }


class FeatureTrackRegressor(nn.Module):
    """Pool every frame with mean, maximum, and learned attention."""

    def __init__(
        self,
        input_dim: int,
        *,
        attention_hidden_dim: int = 128,
        head_hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError("input_dim must be positive")
        self.input_dim = input_dim
        self.attention = nn.Sequential(
            nn.Linear(input_dim, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim * 3),
            nn.Linear(input_dim * 3, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        frame_mask: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if features.ndim != 3:
            raise ValueError(f"Expected [batch,time,features], received {features.shape}")
        if frame_mask.shape != features.shape[:2]:
            raise ValueError("frame_mask must match the batch and time dimensions")
        if not frame_mask.any(dim=1).all():
            raise ValueError("Every physical berry must contain at least one frame")

        mask = frame_mask.unsqueeze(-1)
        counts = mask.sum(dim=1).clamp_min(1)
        mean_features = (features * mask).sum(dim=1) / counts
        max_features = features.masked_fill(~mask, -torch.inf).max(dim=1).values
        attention_logits = self.attention(features).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~frame_mask, -torch.inf)
        attention_weights = torch.softmax(attention_logits, dim=1)
        attended_features = torch.einsum("bt,btd->bd", attention_weights, features)
        prediction = self.head(
            torch.cat((mean_features, max_features, attended_features), dim=-1)
        ).squeeze(-1)
        if return_attention:
            return prediction, attention_weights
        return prediction


def count_parameters(model: nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    }


def serializable_args(args: Any) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, value in vars(args).items():
        values[key] = str(value) if isinstance(value, Path) else value
    return values
