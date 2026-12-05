# FarmShare: composition-weighted R3-R6 experiment

This is a fresh 10-epoch rerun of R3-R6 for ConvNeXt-Tiny and DINOv2 ViT-S/14.
It does not modify or continue the completed 25-epoch runs.

## Fixed design

| Regime | Composition | GT coefficient | Pseudo coefficient | Weighted GT share |
|---|---:|---:|---:|---:|
| R3 | 50 GT + 100 pseudo | 2 | 1 | 50.0% |
| R4 | 50 GT + 200 pseudo | 4 | 1 | 50.0% |
| R5 | 50 GT + 300 pseudo | 6 | 1 | 50.0% |
| R6 | 50 GT + 379 pseudo | 8 | 1 | 51.3% |

All runs use the original hyperparameters for epochs 1-10: dropout 0.3, learning
rate 3e-4, AdamW weight decay 1e-4, batch size 8, and gradient clipping 1.0.
The frozen data splits, cached encoder features, augmentations, seeds, and target
normalization are unchanged. Every epoch checkpoint includes model, AdamW, and
RNG state.

The best checkpoint is selected by composition-weighted validation MAE. Reports
also include ordinary overall, GT-only, and pseudo-only validation metrics. The
previously opened 13-berry holdout set is not evaluated in this screen.

## FarmShare commands

From the project root on FarmShare:

```bash
bash farmshare/preflight_weight_regression_gt_weighted_dec2.sh
bash farmshare/submit_weight_regression_gt_weighted_pipeline_dec2.sh
```

The submission script prints both job IDs. Check them with the exact `sacct`
command it prints.
