# Two-Day Weight Regression Experiment

## Locked research question

Does adding production-style pseudo-labeled strawberry tracks improve weight
regression relative to training on the small ground-truth corpus alone?

## Ground-truth protocol

- 63 physical berries total: 11 GoodFarms and 52 Blue House.
- 50 berries form the experiment pool used by every ground-truth regime.
- 13 berries form a locked ground-truth-only final test set.
- Tracks, fragments, and repeat video observations belonging to one physical
  berry remain in one split.
- Final metrics pool GoodFarms and Blue House berries into one result.

There is no separate final development set. Each data regime receives its own
internal 80/20 train/validation split. The
split is stratified by ground-truth versus pseudo-label status and source when
sample counts permit. ConvNeXt-Tiny and DINOv2 share the same split within a
regime so architecture is the only changed variable. Internal validation is
used for early stopping, checkpoint selection, and any manual learning-rate
adjustment. The final test set is opened once after all choices are frozen.

## Pseudo-label protocol

The original corpus contains 440 pseudo-labeled physical berries. Eleven
GoodFarms pseudo labels describe the same physical berries as the 11 measured
GoodFarms examples. Those rows are removed before any sampling, leaving 429
leakage-safe pseudo labels:

- 104 GoodFarms
- 219 Blue House
- 106 Danone

All numeric labels remain eligible, including values outside 0-65 g. A fixed,
source-balanced random ordering makes the pseudo-label regimes cumulative and
nested.

## Architectures

1. ConvNeXt-Tiny pretrained frame encoder.
2. DINOv2 ViT-S/14 pretrained frame encoder.

Both use the same track head: masked mean pooling, masked maximum pooling, and
learned attention pooling over all valid frame embeddings, followed by a small
dropout MLP that emits one weight in grams per physical berry.

## Seven regimes per architecture

1. 50 ground truth, 0 pseudo.
2. 50 ground truth, 50 pseudo.
3. 50 ground truth, 100 pseudo.
4. 50 ground truth, 200 pseudo.
5. 50 ground truth, 300 pseudo.
6. 50 ground truth, 379 pseudo.
7. 0 ground truth, all 429 leakage-safe pseudo labels.

Regimes 6 and 7 both contain 429 total berries. The final regime replaces the
50 ground-truth berries with the last 50 pseudo labels. This directly tests the
value of retaining a small amount of real supervision at fixed dataset size.

## Training controls

- Mean absolute error (MAE) training loss.
- Horizontal flip and small rotation augmentation only.
- AdamW optimizer.
- Standardize regression targets using training-only mean and standard
  deviation; invert the transform before reporting grams.
- Fixed pretrained normalization for each encoder.
- Early stopping, dropout, weight decay, and gradient clipping.
- AdamW learning rate starts at `3e-4` for the trainable head. No scheduler is
  selected initially; adjust the learning rate manually only if internal
  validation performance plateaus.
- Begin with frozen encoders and cached frame features. If both models clearly
  underfit, unfreeze only the final encoder block with a lower learning rate.
- Keep architecture head size, data split, augmentation, loss, epoch budget,
  and checkpoint rule identical between candidates.

## Limited troubleshooting ladder

Use these interventions in order and stop as soon as training is stable:

1. Verify the target transform, data paths, and split leakage.
2. Adjust the head learning rate within a three-value grid.
3. Increase or decrease dropout and weight decay once.
4. Change patience or maximum epochs if validation loss is still improving.
5. Unfreeze only the encoder's final block with a 10x smaller encoder learning
   rate.

Do not add new architectures, losses, pseudo-label filters, source weights, or
ensembles during the two-day experiment.

## Reporting

For the final test, report MAE, RMSE, and mean signed error in grams. The
headline table combines all ground-truth sources.
Plot performance against pseudo-label count separately for ConvNeXt-Tiny and
DINOv2, then compare the best selected configuration with the 50-ground-truth
baseline.
