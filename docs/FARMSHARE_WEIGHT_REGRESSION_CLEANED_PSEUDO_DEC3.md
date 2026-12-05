# Cleaned-Pseudo Weight Regression Screen

This is a fresh 12-run screen: two frozen feature architectures across six nested data regimes.

## Data regimes

| Regime | Ground truth | Pseudo | GT coefficient |
|---|---:|---:|---:|
| R1 | 50 | 0 | 1 |
| R2 | 50 | 50 | 1 |
| R3 | 50 | 100 | 2 |
| R4 | 50 | 200 | 4 |
| R5 | 50 | 309 | 6 |
| R6 | 0 | 359 | N/A |

All 70 pseudo-labeled berries above 65 g are excluded. The remaining 359 pseudo labels retain their prior source-balanced nested ordering. R5's requested coefficient of 6 gives approximately 49.3% weighted GT share; all other mixed regimes give exactly 50%.

## Frozen training settings

- Architectures: ConvNeXt-Tiny and DINOv2 ViT-S/14 frozen feature encoders
- Epochs: 10
- Loss: weighted MAE
- Optimizer: AdamW
- Learning rate: 0.0003
- Weight decay: 0.0001
- Dropout: 0.3
- Gradient clipping: 1.0
- Batch size: 8 tracks
- Augmentation: original, horizontal flip, and one random rotation within +/-5 degrees
- Internal split: 80% train and 20% validation, stratified by label source and video-source bucket
- Model selection: lowest weighted internal-validation MAE
- Holdout evaluation: not performed during this screen

The FarmShare array has two tasks, one per architecture. Each task trains all six regimes, yielding 12 independent models.
