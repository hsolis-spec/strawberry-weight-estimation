# Data and Checkpoints

The original videos, hand-measured strawberry weights and volumes, tracking
annotations, quality labels, pseudo-label tables, and pretrained checkpoints
are not distributed in this repository.

## Input contracts

The deterministic pipeline consumes a color-managed video plus a tracker CSV
with one row per frame observation:

```text
video_id,frame_index,track_id,confidence,x1,y1,x2,y2
```

The track-level regression dataset uses one physical-berry row per label and a
separate observation table linking that berry to its ordered frame crops.
Synthetic examples are provided in `examples/`.

## External checkpoints

Download model code and checkpoints directly from the official projects:

- Depth Pro: <https://github.com/apple/ml-depth-pro>
- SAM 2: <https://github.com/facebookresearch/sam2>
- VGGT: <https://github.com/facebookresearch/vggt>
- ConvNeXt pretrained weights: supplied by `torchvision`/`timm`
- DINOv2 pretrained weights: <https://github.com/facebookresearch/dinov2>

Do not commit checkpoints to Git. Their licenses and access conditions remain
those of their respective publishers.
