#!/usr/bin/env python3
"""Run the six cleaned-pseudo regimes with their frozen GT loss coefficients."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models import train_weight_track_regression_gt_weighted as trainer


trainer.REGIME_GT_WEIGHTS = {
    0: 1.0,
    1: 1.0,
    2: 2.0,
    3: 4.0,
    4: 6.0,
    5: 1.0,
}
# R5's user-specified 6x coefficient gives 49.3% GT share after the 80/20 split.
trainer.MINIMUM_MIXED_WEIGHTED_GT_SHARE = 0.49


if __name__ == "__main__":
    trainer.main()
