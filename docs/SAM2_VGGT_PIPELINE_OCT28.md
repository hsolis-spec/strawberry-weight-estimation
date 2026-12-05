# SAM2 Masking and VGGT Reconstruction Prototype

## Scope

This workflow replaces the red-color/contour mask in the deterministic slice
pipeline with SAM2 and constructs a SAM2 + VGGT multi-view reconstruction for
the same 11 measured October berries. It does not alter YOLOv8n, BoT-SORT, the
raw SDR videos, track IDs, or historical result folders.

SAM2 masks are generated once and shared by both downstream paths:

1. **Deterministic:** Depth Pro -> SAM2 mask -> slice integration -> track
   aggregation -> calibrated volume -> density-based weight.
2. **3D reconstruction:** 16 ordered full frames -> VGGT cameras/depth/points ->
   SAM2 point filtering -> Poisson surface completion -> calibrated volume.

## SAM2 behavior

- Each BoT-SORT track fragment is processed independently.
- Its highest-confidence detector observation supplies one box prompt.
- The prompt box is expanded by 15% on each side so the mask can recover berry
  pixels beyond an imperfect detector box.
- SAM2 propagates forward and backward within the track's temporal span.
- SAM2's required temporary JPEG frame sequence uses quality 100; these files
  are deleted after each track and are not used by Depth Pro or VGGT.
- A mask is saved only when BoT-SORT emitted that track ID on that frame.
- Mask/box overlap and area are diagnostics only. No mask is silently pruned.
- A failed or missing mask is explicit and blocks downstream coverage checks;
  there is no fallback to the old red-color mask.

The 15% expansion and one-prompt policy are prototype settings, not calibrated
scientific constants. Inspect the masks before accepting volume results.

## VGGT behavior

VGGT receives the 16 temporally distributed views already approved for this
prototype. Shorter tracks contribute every available frame without duplication.
The original full frames are used for inference so independently recentered
crops do not corrupt camera geometry. Only 3D points under the SAM2 masks are
exported. Poisson reconstruction closes the observed surface; convex-hull volume
is retained only as an upper-bound diagnostic.

VGGT output stays in native monocular units until one zero-intercept volume scale
is fitted against the measured volumes. This fit is in-sample calibration, not a
generalization result.

## FarmShare order

Extract the overlay from the FarmShare project root, then submit these jobs in
order. Wait for each job to complete successfully before submitting the next.
The environment-setup job runs on the normal CPU partition; it does not reserve
a GPU or perform model inference.

```bash
sbatch farmshare/submit_sam2_vggt_setup_oct28.sbatch
sbatch farmshare/submit_sam2_masks_oct28.sbatch
```

After visually reviewing the generated SAM2 masks, the two downstream jobs are
independent and may be submitted separately:

```bash
sbatch farmshare/submit_sam2_vggt_reconstruction_oct28.sbatch
sbatch farmshare/submit_deterministic_sam2_recalibration_oct28.sbatch
```

The commercial VGGT checkpoint is gated. Accept access for
`facebook/VGGT-1B-Commercial` and authenticate Hugging Face on FarmShare before
submitting the VGGT job. SAM2.1 Hiera Large downloads from its public model ID.

## Outputs

- SAM2 masks and diagnostics:
  `reports/sam2_vggt_reconstruction_oct28/sam2_masks`
- Shared 16-view input artifact:
  `reports/sam2_vggt_reconstruction_oct28/prepared_inputs_16views`
- Mask audit videos (rendered output only; never model input):
  `reports/sam2_vggt_reconstruction_oct28/sam2_mask_audit_videos`
- VGGT point clouds, surfaces, and scale calibration:
  `reports/sam2_vggt_reconstruction_oct28/vggt`
- Deterministic SAM2 geometry and 3,600-candidate recalibration:
  `reports/deterministic_slice_sam2_calibration_oct28`

## Required quality checks

1. Render mask overlays for every measured track and inspect identity drift,
   missing shoulders, leaves included as berry, and masks jumping to neighbors.
2. Verify `usable_mask_count == expected_observation_count` before inference.
3. Inspect all 11 VGGT point clouds and meshes before trusting enclosed volume.
4. Report reconstruction coverage alongside error; failed berries cannot vanish
   from the metric denominator.
5. Refit all slice and scale parameters after the mask replacement. Do not reuse
   the red-mask calibration as though it were valid for SAM2 geometry.
