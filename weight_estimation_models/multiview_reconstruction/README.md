# Historical October 23 Reconstruction Prototype

> This file documents the superseded red-contour comparison among VGGT,
> MASt3R-SLAM, and SAM 3D Objects. The active SAM2 + VGGT workflow is documented
> in [`SAM2_VGGT_PIPELINE_OCT28.md`](../../SAM2_VGGT_PIPELINE_OCT28.md). The
> current `prepare_inputs.py` requires a SAM2 mask manifest, so the historical
> commands below are retained only as an experiment record.

This experiment compares three different kinds of pretrained 3D systems on the
same YOLOv8n + BoT-SORT strawberry tracks and the same red-contour masks:

1. **VGGT**: joint multi-view camera, depth, and point prediction.
2. **MASt3R-SLAM**: sequential camera tracking and dense scene point maps.
3. **SAM 3D Objects**: independent single-image object-shape completion.

They do not solve identical problems. VGGT and MASt3R-SLAM produce masked
multi-view point clouds, which pass through the same Poisson surface-completion
step. SAM 3D Objects emits one completed mesh per view; the experiment reports
the median/mean native volume and disagreement across those views.

## Scientific safeguards

- Full frames are retained for audit and optional global-scene trials. The
  default VGGT and MASt3R-SLAM path uses a shared 4x box-centered context crop:
  enough nearby field texture for camera geometry, without shrinking a berry
  to roughly ten pixels at model resolution.
- Strawberry masks are applied to the resulting dense 3D points.
- The primary volume is accepted only for a watertight triangle mesh.
- A convex-hull volume is retained only as an upper-bound diagnostic.
- All initial volumes are in **native model units cubed**. No result is called
  milliliters until a global scale is calibrated against measured berries.
- Calibration on the current measured berries is in-sample calibration, not a
  performance validation.

## Prepare common inputs

From the project root, using the existing local environment:

```bash
python weight_estimation_models/multiview_reconstruction/prepare_inputs.py \
  --source-config weight_estimation_models/multiview_reconstruction/october_ground_truth_sources.json \
  --output-root reports/3d_reconstruction_oct23/prepared_inputs_context4 \
  --max-views-per-berry 16 \
  --context-scale 4
```

The output contains 11 physical-berry folders. Each has ordered full frames,
4x context views, tight crops, their matching masks, and a provenance manifest.
The prepared project artifact is
`reports/3d_reconstruction_oct23/prepared_inputs_context4`; the earlier
full-frame-only smoke baseline is retained separately as
`prepared_inputs_fullframe_only` and is not the Slurm default.

## FarmShare environments

The official projects require separate environments. Do not install all three
into the detector/Depth Pro environment.

FarmShare does not provide Conda in every login shell. Install the experiment's
isolated Miniforge copy once, then load it:

```bash
bash farmshare/bootstrap_3d_reconstruction_conda_oct23.sh
source "/scratch/users/${USER}/gflt_3d_external/miniforge3/etc/profile.d/conda.sh"
```

```bash
bash farmshare/setup_3d_reconstruction_envs_oct23.sh vggt

export I_ACCEPT_MAST3R_NONCOMMERCIAL_LICENSE=1
bash farmshare/setup_3d_reconstruction_envs_oct23.sh mast3r

export I_ACCEPT_SAM3D_LICENSE=1
bash farmshare/setup_3d_reconstruction_envs_oct23.sh sam3d
```

Run the SAM 3D setup from a GPU compute node because some official dependencies
compile GPU extensions. SAM 3D checkpoint access is gated on Hugging Face. Use
the exact official download steps in `sam-3d-objects/doc/setup.md` after access
is approved. VGGT commercial checkpoint access is also gated.

## Run candidates

After the prepared inputs and this project are present on FarmShare:

```bash
sbatch farmshare/submit_3d_reconstruction_candidates_oct23.sbatch
```

Array task 0 is VGGT, task 1 is MASt3R-SLAM, and tasks 2-12 are the 11
individual SAM 3D Objects berries. At most two GPU jobs run concurrently. To
run only one multi-view candidate:

```bash
sbatch --array=0 farmshare/submit_3d_reconstruction_candidates_oct23.sbatch
```

## Calibrate native volume

For a VGGT or MASt3R-SLAM surface summary:

```bash
python weight_estimation_models/multiview_reconstruction/calibrate_volume_scale.py \
  --volume-summary reports/3d_reconstruction_oct23/results/vggt/surfaces/volume_summary.csv \
  --measurements-csv reports/new_weight_collection_tracking_hlg_to_sdr_oct13/recorded_weight_volume_matches/track_to_measurement_mapping.csv \
  --output-json reports/3d_reconstruction_oct23/results/vggt/volume_scale_calibration.json
```

The fitted `equivalent_linear_scale_to_cm` can then be passed to
`reconstruct_all_surfaces.py --linear-scale-to-cm ...`. SAM 3D Objects needs a
parallel calibration based on its per-berry single-view aggregate:

```bash
python weight_estimation_models/multiview_reconstruction/summarize_sam3d_volumes.py \
  --input-root reports/3d_reconstruction_oct23/results/sam3d_objects \
  --output-csv reports/3d_reconstruction_oct23/results/sam3d_objects/volume_summary.csv

python weight_estimation_models/multiview_reconstruction/calibrate_volume_scale.py \
  --volume-summary reports/3d_reconstruction_oct23/results/sam3d_objects/volume_summary.csv \
  --native-volume-column sam_native_volume_median \
  --measurements-csv reports/new_weight_collection_tracking_hlg_to_sdr_oct13/recorded_weight_volume_matches/track_to_measurement_mapping.csv \
  --output-json reports/3d_reconstruction_oct23/results/sam3d_objects/volume_scale_calibration.json
```

SAM 3D Objects must not reuse VGGT's or MASt3R-SLAM's fitted scale.

## Compare candidates

After all three result trees are local and the SAM 3D view summary has been
created, run:

```bash
python weight_estimation_models/multiview_reconstruction/compare_candidates.py
```

This writes `comparison.json`, `candidate_metrics.csv`, and
`per_berry_predictions.csv` under `reports/3d_reconstruction_oct23/comparison`.
Each model receives an independent zero-intercept scale. A model is excluded
from the primary MSE ranking if it fails to reconstruct any measured-volume
berry, preventing low error on a small successful subset from hiding failures.

## License status

- VGGT code is commercial-use-friendly, but only the gated
  `facebook/VGGT-1B-Commercial` checkpoint is the commercial checkpoint.
- MASt3R-SLAM is CC BY-NC-SA 4.0 and its checkpoints inherit additional
  training-dataset restrictions. Treat this candidate as research-only.
- SAM 3D Objects checkpoints and code use the SAM License. Complete legal and
  product review before considering it for production.

Pinned official commits are recorded in `experiment_config.example.json`.
