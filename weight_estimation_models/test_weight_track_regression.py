from __future__ import annotations

import torch

from weight_estimation_models.weight_track_regression import (
    FeatureTrackRegressor,
    berry_rotation_angle,
    regression_metrics,
)


def test_rotation_is_reproducible_and_bounded() -> None:
    first = berry_rotation_angle("berry-17", 42)
    second = berry_rotation_angle("berry-17", 42)
    assert first == second
    assert -5.0 <= first <= 5.0


def test_track_regressor_masks_padding_and_returns_attention() -> None:
    model = FeatureTrackRegressor(12, dropout=0.0)
    features = torch.randn(2, 5, 12)
    mask = torch.tensor([[True, True, False, False, False], [True] * 5])
    predictions, attention = model(features, mask, return_attention=True)
    assert predictions.shape == (2,)
    assert attention.shape == (2, 5)
    assert torch.allclose(attention[0, 2:], torch.zeros(3))
    assert torch.allclose(attention.sum(dim=1), torch.ones(2))


def test_regression_metrics_are_in_grams() -> None:
    metrics = regression_metrics(torch.tensor([10.0, 20.0]), torch.tensor([12.0, 18.0]))
    assert metrics["mae_g"] == 2.0
    assert metrics["rmse_g"] == 2.0
    assert metrics["mean_signed_error_g"] == 0.0
