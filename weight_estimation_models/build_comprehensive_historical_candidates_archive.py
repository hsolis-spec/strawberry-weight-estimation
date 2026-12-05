"""Build the non-destructive comprehensive historical candidates archive."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE_ROOT = PROJECT_ROOT / "reports/comprehensive_historical_candidates"


def source_entries() -> list[dict[str, Any]]:
    """Return the historical source-to-archive mapping."""

    return [
        {
            "category": 1,
            "category_name": "Deterministic Slice Integration",
            "experiment": "Red-contour alpha and density sweep",
            "source": "reports/deterministic_slice_calibration_oct21_full_recompute",
            "archive": "category_1_deterministic_slice_integration/1a_red_contour_alpha_density_sweep",
            "artifact_type": "experiment_directory",
            "candidate_count": 3600,
            "notes": "All original candidates, metrics, graphs, depth diagnostics, and stills.",
        },
        {
            "category": 1,
            "category_name": "Deterministic Slice Integration",
            "experiment": "Red-contour alpha and Depth Pro multiplier sweep",
            "source": "reports/deterministic_slice_depth_scale_calibration_oct27",
            "archive": "category_1_deterministic_slice_integration/1b_red_contour_alpha_depth_multiplier_sweep",
            "artifact_type": "experiment_directory",
            "candidate_count": 3600,
            "notes": "All original candidates, metrics, graphs, and error contact sheets.",
        },
        {
            "category": 1,
            "category_name": "Deterministic Slice Integration",
            "experiment": "SAM2 alpha and Depth Pro multiplier sweep",
            "source": "reports/deterministic_slice_sam2_volume_sweep_oct29",
            "archive": "category_1_deterministic_slice_integration/1c_sam2_alpha_depth_multiplier_sweep",
            "artifact_type": "experiment_directory",
            "candidate_count": 1200,
            "notes": "All original candidates, berry predictions, metrics, graphs, and error contact sheets.",
        },
        {
            "category": 1,
            "category_name": "Deterministic Slice Integration",
            "experiment": "Superseded initial October 21 geometry cache",
            "source": "reports/deterministic_slice_calibration_oct21",
            "archive": "category_1_deterministic_slice_integration/1d_superseded_initial_geometry_cache",
            "artifact_type": "superseded_supporting_directory",
            "candidate_count": 0,
            "notes": "Early partial geometry cache retained for provenance; superseded by the full recompute.",
        },
        {
            "category": 1,
            "category_name": "Deterministic Slice Integration",
            "experiment": "Depth Pro calibration documentation",
            "source": "FARMSHARE_DEPTH_PRO_CALIBRATION_OCT21.md",
            "archive": "category_1_deterministic_slice_integration/documentation/FARMSHARE_DEPTH_PRO_CALIBRATION_OCT21.md",
            "artifact_type": "documentation",
            "candidate_count": 0,
            "notes": "FarmShare workflow and calibration provenance.",
        },
        {
            "category": 1,
            "category_name": "Deterministic Slice Integration",
            "experiment": "Depth Pro distance diagnostic documentation",
            "source": "FARMSHARE_DEPTH_PRO_DISTANCE_DIAGNOSTIC_OCT23.md",
            "archive": "category_1_deterministic_slice_integration/documentation/FARMSHARE_DEPTH_PRO_DISTANCE_DIAGNOSTIC_OCT23.md",
            "artifact_type": "documentation",
            "candidate_count": 0,
            "notes": "Distance-error diagnostic workflow.",
        },
        {
            "category": 1,
            "category_name": "Deterministic Slice Integration",
            "experiment": "Slice integration method",
            "source": "weight_estimation_models/SLICE_INTEGRATION_METHOD.md",
            "archive": "category_1_deterministic_slice_integration/documentation/SLICE_INTEGRATION_METHOD.md",
            "artifact_type": "documentation",
            "candidate_count": 0,
            "notes": "Equations, assumptions, and variable definitions.",
        },
        {
            "category": 1,
            "category_name": "Deterministic Slice Integration",
            "experiment": "SAM2 volume comparison design",
            "source": "SAM2_VOLUME_COMPARISON_EXPERIMENT_OCT29.md",
            "archive": "category_1_deterministic_slice_integration/documentation/SAM2_VOLUME_COMPARISON_EXPERIMENT_OCT29.md",
            "artifact_type": "documentation",
            "candidate_count": 0,
            "notes": "SAM2 deterministic sweep and VGGT comparison design.",
        },
        {
            "category": 2,
            "category_name": "Original VGGT Convex-Hull Reconstruction",
            "experiment": "Original VGGT convex-hull outputs",
            "source": "reports/sam2_vggt_volume_calibrated_oct29/vggt",
            "archive": "category_2_original_vggt_convex_hull_reconstruction/2a_original_vggt_outputs",
            "artifact_type": "experiment_directory",
            "candidate_count": 3,
            "notes": "Raw native proxy, zero-intercept calibration, affine calibration, and error contact sheets.",
        },
        {
            "category": 2,
            "category_name": "Original VGGT Convex-Hull Reconstruction",
            "experiment": "SAM2/VGGT prepared inputs and mask audits",
            "source": "reports/sam2_vggt_reconstruction_oct28",
            "archive": "category_2_original_vggt_convex_hull_reconstruction/2b_prepared_inputs_and_sam2_mask_audits",
            "artifact_type": "supporting_inputs_directory",
            "candidate_count": 0,
            "notes": "Prepared 16-view packages, SAM2 masks, and visual audit videos.",
        },
        {
            "category": 2,
            "category_name": "Original VGGT Convex-Hull Reconstruction",
            "experiment": "Early multi-view reconstruction input packages",
            "source": "reports/3d_reconstruction_oct23",
            "archive": "category_2_original_vggt_convex_hull_reconstruction/2c_early_multiview_prepared_inputs",
            "artifact_type": "superseded_supporting_directory",
            "candidate_count": 0,
            "notes": "Earlier context-crop and full-frame packages retained for reconstruction provenance.",
        },
        {
            "category": 2,
            "category_name": "Original VGGT Convex-Hull Reconstruction",
            "experiment": "SAM2/VGGT pipeline documentation",
            "source": "SAM2_VGGT_PIPELINE_OCT28.md",
            "archive": "category_2_original_vggt_convex_hull_reconstruction/documentation/SAM2_VGGT_PIPELINE_OCT28.md",
            "artifact_type": "documentation",
            "candidate_count": 0,
            "notes": "Pipeline inputs, stages, and FarmShare workflow.",
        },
        {
            "category": 2,
            "category_name": "Original VGGT Convex-Hull Reconstruction",
            "experiment": "Raw volume experiment documentation",
            "source": "SAM2_RAW_WEIGHT_VOLUME_EXPERIMENT_OCT29.md",
            "archive": "category_2_original_vggt_convex_hull_reconstruction/documentation/SAM2_RAW_WEIGHT_VOLUME_EXPERIMENT_OCT29.md",
            "artifact_type": "documentation",
            "candidate_count": 0,
            "notes": "Raw native-volume experiment design.",
        },
        {
            "category": 2,
            "category_name": "Original VGGT Convex-Hull Reconstruction",
            "experiment": "Weight and volume prediction documentation",
            "source": "SAM2_WEIGHT_VOLUME_PREDICTIONS_OCT29.md",
            "archive": "category_2_original_vggt_convex_hull_reconstruction/documentation/SAM2_WEIGHT_VOLUME_PREDICTIONS_OCT29.md",
            "artifact_type": "documentation",
            "candidate_count": 0,
            "notes": "Historical prediction-package design.",
        },
        {
            "category": 3,
            "category_name": "Repaired VGGT Reconstruction",
            "experiment": "VGGT mesh repair and voxel calibration",
            "source": "reports/vggt_repair_sam3d_objects_nov2/vggt_repair",
            "archive": "category_3_repaired_vggt_reconstruction/3a_vggt_mesh_repair_outputs",
            "artifact_type": "experiment_directory",
            "candidate_count": 9,
            "notes": "Raw and calibrated voxel 96, 128, and 160 variants, meshes, metrics, and contact sheets.",
        },
        {
            "category": 3,
            "category_name": "Repaired VGGT Reconstruction",
            "experiment": "VGGT repair experiment documentation",
            "source": "VGGT_REPAIR_SAM3D_OBJECTS_EXPERIMENT_NOV2.md",
            "archive": "category_3_repaired_vggt_reconstruction/documentation/VGGT_REPAIR_SAM3D_OBJECTS_EXPERIMENT_NOV2.md",
            "artifact_type": "documentation",
            "candidate_count": 0,
            "notes": "Repair methods and abandoned SAM 3D Objects branch.",
        },
        {
            "category": 4,
            "category_name": "New VGGT Voxel-160 Calibrations",
            "experiment": "Voxel-160 prototype build summary",
            "source": "reports/final_weight_prototypes_nov5/prototype_build_summary.json",
            "archive": "category_4_new_vggt_voxel160_calibrations/4a_voxel160_calibrations/prototype_build_summary.json",
            "artifact_type": "summary",
            "candidate_count": 0,
            "notes": "Combined build metadata for the final prototype round.",
        },
        {
            "category": 4,
            "category_name": "New VGGT Voxel-160 Calibrations",
            "experiment": "Capped-affine calibration",
            "source": "reports/final_weight_prototypes_nov5/vggt_voxel160_capped_affine.json",
            "archive": "category_4_new_vggt_voxel160_calibrations/4a_voxel160_calibrations/vggt_voxel160_capped_affine.json",
            "artifact_type": "model_summary",
            "candidate_count": 1,
            "notes": "Historical rejected candidate retained for documentation.",
        },
        {
            "category": 4,
            "category_name": "New VGGT Voxel-160 Calibrations",
            "experiment": "Capped-affine predictions",
            "source": "reports/final_weight_prototypes_nov5/vggt_voxel160_capped_affine_predictions.csv",
            "archive": "category_4_new_vggt_voxel160_calibrations/4a_voxel160_calibrations/vggt_voxel160_capped_affine_predictions.csv",
            "artifact_type": "prediction_table",
            "candidate_count": 0,
            "notes": "Historical rejected candidate predictions.",
        },
        {
            "category": 4,
            "category_name": "New VGGT Voxel-160 Calibrations",
            "experiment": "Quadratic calibration",
            "source": "reports/final_weight_prototypes_nov5/vggt_voxel160_quadratic.json",
            "archive": "category_4_new_vggt_voxel160_calibrations/4a_voxel160_calibrations/vggt_voxel160_quadratic.json",
            "artifact_type": "model_summary",
            "candidate_count": 1,
            "notes": "Quadratic volume calibration.",
        },
        {
            "category": 4,
            "category_name": "New VGGT Voxel-160 Calibrations",
            "experiment": "Quadratic predictions",
            "source": "reports/final_weight_prototypes_nov5/vggt_voxel160_quadratic_predictions.csv",
            "archive": "category_4_new_vggt_voxel160_calibrations/4a_voxel160_calibrations/vggt_voxel160_quadratic_predictions.csv",
            "artifact_type": "prediction_table",
            "candidate_count": 0,
            "notes": "Quadratic calibration berry predictions.",
        },
        {
            "category": 4,
            "category_name": "New VGGT Voxel-160 Calibrations",
            "experiment": "Final prototype candidate inventory",
            "source": "FINAL_WEIGHT_PROTOTYPE_CANDIDATES_NOV5.md",
            "archive": "category_4_new_vggt_voxel160_calibrations/documentation/FINAL_WEIGHT_PROTOTYPE_CANDIDATES_NOV5.md",
            "artifact_type": "documentation",
            "candidate_count": 0,
            "notes": "Historical candidate inventory.",
        },
        {
            "category": 5,
            "category_name": "Direct SAM2 + Depth Pro Weight Model",
            "experiment": "Direct weight model summary",
            "source": "reports/final_weight_prototypes_nov5/sam2_area_depthpro_huber_weight.json",
            "archive": "category_5_direct_sam2_depthpro_weight_model/5a_direct_weight_model/sam2_area_depthpro_huber_weight.json",
            "artifact_type": "model_summary",
            "candidate_count": 1,
            "notes": "Direct gram-output equation and fit metadata.",
        },
        {
            "category": 5,
            "category_name": "Direct SAM2 + Depth Pro Weight Model",
            "experiment": "Direct weight predictions",
            "source": "reports/final_weight_prototypes_nov5/sam2_area_depthpro_huber_weight_predictions.csv",
            "archive": "category_5_direct_sam2_depthpro_weight_model/5a_direct_weight_model/sam2_area_depthpro_huber_weight_predictions.csv",
            "artifact_type": "prediction_table",
            "candidate_count": 0,
            "notes": "Berry-level direct weight predictions.",
        },
        {
            "category": 5,
            "category_name": "Direct SAM2 + Depth Pro Weight Model",
            "experiment": "Maximum-area masked depth features",
            "source": "reports/final_weight_prototypes_nov5/sam2_max_area_masked_depth_features.csv",
            "archive": "category_5_direct_sam2_depthpro_weight_model/5a_direct_weight_model/sam2_max_area_masked_depth_features.csv",
            "artifact_type": "feature_table",
            "candidate_count": 0,
            "notes": "Selected-view SAM2 area and masked Depth Pro features.",
        },
        {
            "category": 5,
            "category_name": "Direct SAM2 + Depth Pro Weight Model",
            "experiment": "Maximum-area feature metadata",
            "source": "reports/final_weight_prototypes_nov5/sam2_max_area_masked_depth_features.json",
            "archive": "category_5_direct_sam2_depthpro_weight_model/5a_direct_weight_model/sam2_max_area_masked_depth_features.json",
            "artifact_type": "feature_summary",
            "candidate_count": 0,
            "notes": "Feature extraction metadata.",
        },
        {
            "category": 5,
            "category_name": "Direct SAM2 + Depth Pro Weight Model",
            "experiment": "Selected-view Depth Pro maps",
            "source": "reports/final_weight_prototypes_nov5/sam2_max_area_depth_maps",
            "archive": "category_5_direct_sam2_depthpro_weight_model/5a_direct_weight_model/sam2_max_area_depth_maps",
            "artifact_type": "depth_maps_directory",
            "candidate_count": 0,
            "notes": "Numpy depth maps used by the direct model.",
        },
        {
            "category": 5,
            "category_name": "Direct SAM2 + Depth Pro Weight Model",
            "experiment": "Selected-view Depth Pro previews",
            "source": "reports/final_weight_prototypes_nov5/sam2_max_area_depth_previews",
            "archive": "category_5_direct_sam2_depthpro_weight_model/5a_direct_weight_model/sam2_max_area_depth_previews",
            "artifact_type": "visualization_directory",
            "candidate_count": 0,
            "notes": "Rendered depth previews for all 11 berries.",
        },
        {
            "category": 5,
            "category_name": "Direct SAM2 + Depth Pro Weight Model",
            "experiment": "Early uncalibrated Depth Pro layer",
            "source": "reports/depth_pro_weight_layer",
            "archive": "category_5_direct_sam2_depthpro_weight_model/5b_early_uncalibrated_depth_pro_layer",
            "artifact_type": "historical_prototype_directory",
            "candidate_count": 0,
            "notes": "Early top-three-view features and contact sheets; not a comparable calibrated candidate.",
        },
        {
            "category": 5,
            "category_name": "Direct SAM2 + Depth Pro Weight Model",
            "experiment": "Weight-estimation experiment design",
            "source": "weight_estimation_models/WEIGHT_ESTIMATION_EXPERIMENT_DESIGN.md",
            "archive": "category_5_direct_sam2_depthpro_weight_model/documentation/WEIGHT_ESTIMATION_EXPERIMENT_DESIGN.md",
            "artifact_type": "documentation",
            "candidate_count": 0,
            "notes": "Broader deterministic, hybrid, and end-to-end research design.",
        },
    ]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def create_relative_link(source: Path, destination: Path) -> None:
    source = source.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    relative_target = os.path.relpath(source, destination.parent.resolve())
    if destination.is_symlink():
        if destination.resolve() != source:
            raise RuntimeError(f"Existing link points elsewhere: {destination}")
        return
    if destination.exists():
        raise FileExistsError(f"Archive destination already exists: {destination}")
    destination.symlink_to(relative_target, target_is_directory=source.is_dir())


def files_for_source(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(
        path
        for path in source.rglob("*")
        if path.is_file() and path.name != ".DS_Store"
    )


def run(archive_root: Path) -> dict[str, Any]:
    entries = source_entries()
    archive_paths = [entry["archive"] for entry in entries]
    if len(archive_paths) != len(set(archive_paths)):
        raise RuntimeError("Archive destinations are not unique")

    manifest_rows: list[dict[str, Any]] = []
    file_rows: list[dict[str, Any]] = []
    for entry in entries:
        source = PROJECT_ROOT / entry["source"]
        destination = archive_root / entry["archive"]
        if not source.exists():
            raise FileNotFoundError(f"Historical source is missing: {source}")
        create_relative_link(source, destination)
        source_files = files_for_source(source)
        total_bytes = sum(path.stat().st_size for path in source_files)
        manifest_rows.append(
            {
                **entry,
                "source_absolute": str(source.resolve()),
                "archive_absolute": str(destination.absolute()),
                "source_file_count": len(source_files),
                "source_total_bytes": total_bytes,
                "link_type": "relative_symbolic_link",
            }
        )
        for source_file in source_files:
            relative_inside_source = (
                Path(source_file.name)
                if source.is_file()
                else source_file.relative_to(source)
            )
            archive_file = (
                destination
                if source.is_file()
                else destination / relative_inside_source
            )
            file_rows.append(
                {
                    "category": entry["category"],
                    "category_name": entry["category_name"],
                    "experiment": entry["experiment"],
                    "artifact_type": entry["artifact_type"],
                    "source_file": str(source_file.resolve()),
                    "archive_access_path": str(archive_file.absolute()),
                    "relative_inside_source": str(relative_inside_source),
                    "extension": source_file.suffix.lower(),
                    "size_bytes": source_file.stat().st_size,
                }
            )

    manifest_rows.sort(key=lambda row: (int(row["category"]), row["archive"]))
    file_rows.sort(
        key=lambda row: (
            int(row["category"]),
            row["experiment"],
            row["relative_inside_source"],
        )
    )
    write_csv(archive_root / "EXPERIMENT_MANIFEST.csv", manifest_rows)
    write_csv(archive_root / "FILE_MANIFEST.csv", file_rows)

    candidate_counts = {
        category: sum(
            int(entry["candidate_count"])
            for entry in entries
            if int(entry["category"]) == category
        )
        for category in range(1, 6)
    }
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "archive_name": "comprehensive historical candidates folder",
        "archive_root": str(archive_root.resolve()),
        "archive_strategy": "non-destructive relative symbolic links",
        "category_count": 5,
        "source_link_count": len(entries),
        "manifested_file_count": len(file_rows),
        "manifested_source_bytes": sum(int(row["size_bytes"]) for row in file_rows),
        "historical_candidate_counts_by_category": candidate_counts,
        "historical_candidate_count": sum(candidate_counts.values()),
        "candidate_count_note": (
            "8,415 is the evidence-backed count of completed candidate configurations "
            "or reconstruction/calibration variants. Supporting diagnostics and early "
            "uncalibrated prototypes are archived but not counted as candidates."
        ),
        "pruned_4691_analysis_included": False,
    }
    (archive_root / "SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args().archive_root.resolve()), indent=2, sort_keys=True))
