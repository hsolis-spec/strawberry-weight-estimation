# FarmShare Weight Regression Screen

## Scope

This package runs 14 experiments:

- ConvNeXt-Tiny track regressor across seven frozen data regimes.
- DINOv2 ViT-S/14 track regressor across the same seven regimes.
- Three epochs per experiment.
- Frozen pretrained frame encoders and trainable track-regression heads.
- Internal train and validation performance only. The 13-berry final test set
  remains locked.

Each internal training berry contributes exactly three track instances:
original, horizontal flip, and one fixed-seed random rotation sampled uniformly
from -5 to +5 degrees. Validation berries use original images only.

## Build Locally

```bash
cd "/Users/haleysolis/Global Farm Loss Tool"
bash farmshare/build_weight_regression_14x3_bundle_dec1.sh
```

## Transfer

```bash
scp "farmshare_bundles/weight_regression_14x3_dec1.tar.gz" \
  hsolis@login.farmshare.stanford.edu:~/
```

## Validate And Submit On FarmShare

```bash
ssh hsolis@login.farmshare.stanford.edu
cd "/scratch/users/hsolis/strawberry_field_loss_epoch6_retry/Strawberry Field Loss Tool"
tar -xzf ~/weight_regression_14x3_dec1.tar.gz
bash farmshare/setup_weight_regression_env_dec1.sh
bash farmshare/preflight_weight_regression_14x3_dec1.sh
bash farmshare/submit_weight_regression_14x3_pipeline_dec1.sh
```

The submission creates a two-task GPU array, one task per architecture. A
dependent CPU job builds the final 14-row scorecard after both GPU tasks finish.

## Monitor

```bash
cat farmshare/last_weight_regression_14x3_jobs.txt
squeue -u "$USER" -o "%.18i %.30j %.10T %.10M %R"
sacct -X -u "$USER" --starttime today \
  --format=JobID,JobName%30,State,Elapsed,ExitCode
```

## Results

Primary scorecard:

```text
runs/weight_regression_14x3_dec1/summary/weight_regression_14_run_scorecard.csv
```

Every architecture/regime directory also contains all three epoch checkpoints,
epoch histories, and berry-level train and validation predictions.

## Pull Back To The Mac

Run this from the Mac terminal:

```bash
cd "/Users/haleysolis/Global Farm Loss Tool"
scp -r \
  'hsolis@login.farmshare.stanford.edu:/scratch/users/hsolis/strawberry_field_loss_epoch6_retry/Strawberry Field Loss Tool/runs/weight_regression_14x3_dec1' \
  "runs/"
```
