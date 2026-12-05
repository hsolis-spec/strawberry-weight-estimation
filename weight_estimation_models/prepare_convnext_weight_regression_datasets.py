#!/usr/bin/env python3
"""Prepare shared track crops and all frozen weight-regression regimes."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIT_ROOT = PROJECT_ROOT / "reports/weight_regression_experiment_nov30/data_audit"
OUTPUT_ROOT = PROJECT_ROOT / "reports/weight_regression_experiment_nov30/prepared_datasets"
REGIME_SEED_BASE = 20261210


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--skip-crop-extraction", action="store_true")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    return parser.parse_args()


def safe_name(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def parse_numeric_ids(value: object) -> set[int]:
    if pd.isna(value):
        return set()
    return {int(token) for token in re.findall(r"\d+", str(value))}


def standardize_boxes(
    frame: pd.DataFrame,
    *,
    sample_id: str,
    label_source: str,
    source_bucket: str,
    target_weight_g: float,
    video_path: str,
    video_id: str,
    track_id_column: str,
    x_columns: tuple[str, str, str, str],
    confidence_column: str | None,
    observation_source: str,
) -> pd.DataFrame:
    x1, y1, x2, y2 = x_columns
    result = pd.DataFrame(
        {
            "sample_id": sample_id,
            "label_source": label_source,
            "source_bucket": source_bucket,
            "target_weight_g": float(target_weight_g),
            "video_id": video_id,
            "video_path": video_path,
            "track_id": frame[track_id_column].astype(str),
            "frame_index": frame["frame_index"].astype(int),
            "x1": frame[x1].astype(float),
            "y1": frame[y1].astype(float),
            "x2": frame[x2].astype(float),
            "y2": frame[y2].astype(float),
            "detector_confidence": (
                frame[confidence_column].astype(float) if confidence_column else np.nan
            ),
            "observation_source": observation_source,
        }
    )
    return result


def build_sample_manifest() -> pd.DataFrame:
    ground_truth = pd.read_csv(AUDIT_ROOT / "ground_truth_63_frozen_splits.csv")
    pseudo = pd.read_csv(AUDIT_ROOT / "pseudo_labels_leakage_safe_429.csv")

    gt_samples = ground_truth[
        ["sample_id", "source_bucket", "recorded_weight_g", "frozen_split"]
    ].rename(columns={"recorded_weight_g": "target_weight_g"})
    gt_samples["label_source"] = "ground_truth"
    gt_samples["nested_pseudo_order"] = np.nan

    pseudo_samples = pseudo[
        ["sample_id", "source_bucket", "predicted_weight_g", "nested_pseudo_order"]
    ].rename(columns={"predicted_weight_g": "target_weight_g"})
    pseudo_samples["label_source"] = "pseudo"
    pseudo_samples["frozen_split"] = "pseudo_pool"

    samples = pd.concat([gt_samples, pseudo_samples], ignore_index=True)
    if len(samples) != 492 or samples["sample_id"].nunique() != 492:
        raise ValueError("Expected 492 unique samples: 63 ground truth plus 429 pseudo")
    return samples.sort_values(["label_source", "source_bucket", "sample_id"]).reset_index(drop=True)


def build_goodfarms_observations(samples: pd.DataFrame) -> pd.DataFrame:
    boxes_path = (
        PROJECT_ROOT
        / "reports/goodfarms_pseudo_label_corpus_nov24/physical_berry_manifest"
        / "physical_berry_tracked_boxes.csv"
    )
    boxes = pd.read_csv(boxes_path)
    pseudo_samples = samples[
        (samples["source_bucket"] == "goodfarms") & (samples["label_source"] == "pseudo")
    ]
    gt_samples = samples[
        (samples["source_bucket"] == "goodfarms") & (samples["label_source"] == "ground_truth")
    ]
    overlaps = pd.read_csv(AUDIT_ROOT / "pseudo_ground_truth_overlaps_11.csv")

    rows: list[pd.DataFrame] = []
    for sample in pseudo_samples.itertuples(index=False):
        selected = boxes[boxes["physical_berry_id"] == sample.sample_id]
        if selected.empty:
            raise ValueError(f"No GoodFarms boxes for {sample.sample_id}")
        rows.append(
            standardize_boxes(
                selected,
                sample_id=sample.sample_id,
                label_source="pseudo",
                source_bucket="goodfarms",
                target_weight_g=sample.target_weight_g,
                video_path=str(selected["processing_video"].iloc[0]),
                video_id=str(selected["video_id"].iloc[0]),
                track_id_column="track_id",
                x_columns=("x1", "y1", "x2", "y2"),
                confidence_column="confidence",
                observation_source=str(boxes_path.relative_to(PROJECT_ROOT)),
            )
        )

    for sample in gt_samples.itertuples(index=False):
        match = overlaps[overlaps["ground_truth_sample_id"] == sample.sample_id]
        if len(match) != 1:
            raise ValueError(f"Expected one GoodFarms overlap mapping for {sample.sample_id}")
        pseudo_id = str(match["pseudo_sample_id"].iloc[0])
        selected = boxes[boxes["physical_berry_id"] == pseudo_id]
        rows.append(
            standardize_boxes(
                selected,
                sample_id=sample.sample_id,
                label_source="ground_truth",
                source_bucket="goodfarms",
                target_weight_g=sample.target_weight_g,
                video_path=str(selected["processing_video"].iloc[0]),
                video_id=str(selected["video_id"].iloc[0]),
                track_id_column="track_id",
                x_columns=("x1", "y1", "x2", "y2"),
                confidence_column="confidence",
                observation_source=str(boxes_path.relative_to(PROJECT_ROOT)),
            )
        )
    return pd.concat(rows, ignore_index=True)


def build_danone_observations(samples: pd.DataFrame) -> pd.DataFrame:
    masks_path = (
        PROJECT_ROOT
        / "reports/danone_weight_full_corpus_nov24/local_sam2_masks/sam2_mask_manifest.csv"
    )
    masks = pd.read_csv(masks_path)
    masks = masks[masks["mask_status"] == "ok"].copy()
    pseudo = pd.read_csv(AUDIT_ROOT / "pseudo_labels_leakage_safe_429.csv")
    pseudo = pseudo[pseudo["source_bucket"] == "danone"].copy()
    sample_lookup = samples.set_index("sample_id")

    rows: list[pd.DataFrame] = []
    for label in pseudo.itertuples(index=False):
        track_ids = parse_numeric_ids(label.track_id)
        if not track_ids:
            raise ValueError(f"No parseable Danone track IDs for {label.sample_id}")
        selected = masks[
            (masks["video_id"] == label.video_id) & (masks["track_id"].isin(track_ids))
        ]
        if selected.empty:
            raise ValueError(f"No Danone observations for {label.sample_id}")
        sample = sample_lookup.loc[label.sample_id]
        video_path = (
            PROJECT_ROOT
            / "datasets/danone_ripe_only_clean_hand_labeled_corpus_july30/video_label_pairs"
            / str(label.video_id)
            / "video.mp4"
        )
        rows.append(
            standardize_boxes(
                selected,
                sample_id=label.sample_id,
                label_source="pseudo",
                source_bucket="danone",
                target_weight_g=sample.target_weight_g,
                video_path=str(video_path),
                video_id=str(label.video_id),
                track_id_column="track_id",
                x_columns=("detector_x1", "detector_y1", "detector_x2", "detector_y2"),
                confidence_column="detector_confidence",
                observation_source=str(masks_path.relative_to(PROJECT_ROOT)),
            )
        )
    return pd.concat(rows, ignore_index=True)


def build_blue_house_pseudo_observations(samples: pd.DataFrame) -> pd.DataFrame:
    folder = PROJECT_ROOT / "reports/blue_house_weight_pseudo_labels_nov20/filtered_tracks"
    boxes = pd.concat(
        [pd.read_csv(path) for path in sorted(folder.glob("*_retained_boxes.csv"))],
        ignore_index=True,
    )
    pseudo = pd.read_csv(AUDIT_ROOT / "pseudo_labels_leakage_safe_429.csv")
    pseudo = pseudo[pseudo["source_bucket"] == "blue_house"]
    sample_lookup = samples.set_index("sample_id")
    rows: list[pd.DataFrame] = []
    for label in pseudo.itertuples(index=False):
        selected = boxes[
            (boxes["video_id"] == label.video_id) & (boxes["track_label"] == label.track_label)
        ]
        if selected.empty:
            raise ValueError(f"No Blue House pseudo observations for {label.sample_id}")
        sample = sample_lookup.loc[label.sample_id]
        video_path = (
            PROJECT_ROOT
            / "reports/blue_house_unmeasured_tracking_2026_10_24/video_ingestion"
            / str(label.video_id)
            / f"{label.video_id}_rec709_sdr.m4v"
        )
        rows.append(
            standardize_boxes(
                selected,
                sample_id=label.sample_id,
                label_source="pseudo",
                source_bucket="blue_house",
                target_weight_g=sample.target_weight_g,
                video_path=str(video_path),
                video_id=str(label.video_id),
                track_id_column="track_id",
                x_columns=("x1", "y1", "x2", "y2"),
                confidence_column="confidence",
                observation_source=str(folder.relative_to(PROJECT_ROOT)),
            )
        )
    return pd.concat(rows, ignore_index=True)


def build_blue_house_gt_observations(samples: pd.DataFrame) -> pd.DataFrame:
    sheet_path = (
        PROJECT_ROOT
        / "label_studio_data/weight_dev_manual_tracks_nov8/identity_audit_nov9"
        / "track_weight_quality_label_sheet_user_labeled_main.csv"
    )
    sheet = pd.read_csv(sheet_path)
    sheet = sheet[sheet["physical_berry_id"].notna() & sheet["recorded_weight_g"].notna()].copy()

    auto_paths = [
        PROJECT_ROOT / "reports/field_collection_tracking_2026_10_24" / video / "tracked_boxes.csv"
        for video in ("PXL_20261024_211735194", "PXL_20261024_211902699")
    ]
    auto = pd.concat([pd.read_csv(path) for path in auto_paths], ignore_index=True)
    manual_path = (
        PROJECT_ROOT
        / "label_studio_data/weight_dev_manual_tracks_nov8/identity_audit_nov9"
        / "independent_track_boxes_per_frame.csv"
    )
    manual = pd.read_csv(manual_path).rename(
        columns={"x1_px": "x1", "y1_px": "y1", "x2_px": "x2", "y2_px": "y2"}
    )
    manual["confidence"] = np.nan
    all_boxes = pd.concat(
        [
            auto[["video_id", "track_id", "frame_index", "x1", "y1", "x2", "y2", "confidence"]],
            manual[["video_id", "track_id", "frame_index", "x1", "y1", "x2", "y2", "confidence"]],
        ],
        ignore_index=True,
    )
    sample_lookup = samples.set_index("sample_id")
    rows: list[pd.DataFrame] = []
    for physical_id, group in sheet.groupby("physical_berry_id", sort=True):
        sample_id = f"BLUE_HOUSE_BERRY_{int(physical_id):03d}"
        sample = sample_lookup.loc[sample_id]
        for track in group.itertuples(index=False):
            selected = all_boxes[
                (all_boxes["video_id"] == track.video_id)
                & (all_boxes["track_id"] == int(track.track_id))
            ]
            if len(selected) != int(track.unique_frame_count):
                raise ValueError(
                    f"Blue House GT frame mismatch for {sample_id} {track.video_id} "
                    f"track {track.track_id}: expected {int(track.unique_frame_count)}, found {len(selected)}"
                )
            video_path = (
                PROJECT_ROOT
                / "reports/field_collection_tracking_2026_10_24/video_ingestion"
                / str(track.video_id)
                / f"{track.video_id}_rec709_sdr.m4v"
            )
            rows.append(
                standardize_boxes(
                    selected,
                    sample_id=sample_id,
                    label_source="ground_truth",
                    source_bucket="blue_house",
                    target_weight_g=sample.target_weight_g,
                    video_path=str(video_path),
                    video_id=str(track.video_id),
                    track_id_column="track_id",
                    x_columns=("x1", "y1", "x2", "y2"),
                    confidence_column="confidence",
                    observation_source=str(sheet_path.relative_to(PROJECT_ROOT)),
                )
            )
    return pd.concat(rows, ignore_index=True)


def build_observation_manifest(samples: pd.DataFrame) -> pd.DataFrame:
    observations = pd.concat(
        [
            build_goodfarms_observations(samples),
            build_danone_observations(samples),
            build_blue_house_pseudo_observations(samples),
            build_blue_house_gt_observations(samples),
        ],
        ignore_index=True,
    )
    observations = observations.sort_values(
        ["sample_id", "video_id", "track_id", "frame_index"]
    ).reset_index(drop=True)
    observations["observation_index"] = observations.groupby("sample_id").cumcount()
    observations["observation_id"] = [
        f"{safe_name(sample)}__{index:05d}"
        for sample, index in zip(observations["sample_id"], observations["observation_index"])
    ]
    if observations["observation_id"].duplicated().any():
        raise ValueError("Observation IDs are not unique")
    missing_samples = sorted(set(samples["sample_id"]) - set(observations["sample_id"]))
    if missing_samples:
        raise ValueError(f"Samples without observations: {missing_samples}")
    return observations


def extract_crops(observations: pd.DataFrame, output_root: Path, jpeg_quality: int) -> pd.DataFrame:
    crop_root = output_root / "crops"
    crop_root.mkdir(parents=True, exist_ok=True)
    observations = observations.copy()
    observations["crop_path"] = ""
    observations["frame_width_px"] = np.nan
    observations["frame_height_px"] = np.nan
    observations["crop_width_px"] = np.nan
    observations["crop_height_px"] = np.nan
    observations["crop_status"] = "pending"

    for video_path, video_group in observations.groupby("video_path", sort=True):
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Missing video: {path}")
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        by_frame = {int(frame): group for frame, group in video_group.groupby("frame_index")}
        requested = sorted(by_frame)
        requested_set = set(requested)
        last_requested = requested[-1]
        frame_index = 0
        while frame_index <= last_requested:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index not in requested_set:
                frame_index += 1
                continue
            height, width = frame.shape[:2]
            for row in by_frame[frame_index].itertuples():
                x1 = max(0, min(width - 1, int(math.floor(row.x1))))
                y1 = max(0, min(height - 1, int(math.floor(row.y1))))
                x2 = max(x1 + 1, min(width, int(math.ceil(row.x2))))
                y2 = max(y1 + 1, min(height, int(math.ceil(row.y2))))
                crop = frame[y1:y2, x1:x2]
                relative = (
                    Path("crops")
                    / row.label_source
                    / row.source_bucket
                    / safe_name(row.sample_id)
                    / f"{safe_name(row.observation_id)}.jpg"
                )
                destination = output_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                write_ok = cv2.imwrite(
                    str(destination), crop, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
                )
                if not write_ok:
                    raise RuntimeError(f"Failed to write crop: {destination}")
                observations.at[row.Index, "crop_path"] = str(relative)
                observations.at[row.Index, "frame_width_px"] = width
                observations.at[row.Index, "frame_height_px"] = height
                observations.at[row.Index, "crop_width_px"] = x2 - x1
                observations.at[row.Index, "crop_height_px"] = y2 - y1
                observations.at[row.Index, "crop_status"] = "ok"
            frame_index += 1
        capture.release()
        pending = observations.loc[video_group.index, "crop_status"].ne("ok")
        if pending.any():
            failed = observations.loc[video_group.index[pending], ["sample_id", "frame_index"]]
            raise RuntimeError(f"Could not decode requested frames from {path}:\n{failed.head()}")

    observations["box_width_fraction"] = observations["crop_width_px"] / observations["frame_width_px"]
    observations["box_height_fraction"] = observations["crop_height_px"] / observations["frame_height_px"]
    observations["box_area_fraction"] = (
        observations["crop_width_px"]
        * observations["crop_height_px"]
        / (observations["frame_width_px"] * observations["frame_height_px"])
    )
    observations["box_aspect_ratio"] = observations["crop_width_px"] / observations["crop_height_px"]
    return observations


def stratified_internal_split(samples: pd.DataFrame, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    desired_validation = int(round(len(samples) * 0.2))
    groups = list(samples.groupby(["label_source", "source_bucket"], sort=True))
    quotas: dict[tuple[str, str], int] = {}
    fractions: list[tuple[float, tuple[str, str]]] = []
    for key, group in groups:
        exact = len(group) * 0.2
        base = int(math.floor(exact))
        quotas[key] = base
        fractions.append((exact - base, key))
    remaining = desired_validation - sum(quotas.values())
    for _, key in sorted(fractions, key=lambda item: (item[0], item[1]), reverse=True)[:remaining]:
        quotas[key] += 1

    assignments = pd.Series("internal_train", index=samples.index, dtype=object)
    for key, group in groups:
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        assignments.loc[indices[: quotas[key]]] = "internal_validation"
    if int((assignments == "internal_validation").sum()) != desired_validation:
        raise ValueError("Internal validation count mismatch")
    return assignments


def write_regimes(samples: pd.DataFrame, observations: pd.DataFrame, output_root: Path) -> None:
    regimes = pd.read_csv(AUDIT_ROOT / "experiment_regime_summary.csv")
    regime_root = output_root / "regimes"
    regime_root.mkdir(parents=True, exist_ok=True)
    for regime in regimes.itertuples(index=False):
        if regime.ground_truth_count:
            gt = samples[
                (samples["label_source"] == "ground_truth")
                & (samples["frozen_split"] == "experiment_pool")
            ]
        else:
            gt = samples.iloc[0:0]
        pseudo = samples[
            (samples["label_source"] == "pseudo")
            & (samples["nested_pseudo_order"] <= regime.pseudo_count)
        ]
        selected = pd.concat([gt, pseudo], ignore_index=True)
        selected["regime_split"] = stratified_internal_split(
            selected, REGIME_SEED_BASE + int(regime.regime_index)
        ).to_numpy()
        folder = regime_root / (
            f"regime_{int(regime.regime_index):02d}_gt{int(regime.ground_truth_count):03d}"
            f"_pseudo{int(regime.pseudo_count):03d}"
        )
        folder.mkdir(parents=True, exist_ok=True)
        selected.to_csv(folder / "samples.csv", index=False)
        selected_observations = observations[observations["sample_id"].isin(selected["sample_id"])].copy()
        selected_observations = selected_observations.merge(
            selected[["sample_id", "regime_split"]], on="sample_id", how="left", validate="many_to_one"
        )
        selected_observations.to_csv(folder / "observations.csv", index=False)
        summary = {
            "regime_index": int(regime.regime_index),
            "ground_truth_count": int(regime.ground_truth_count),
            "pseudo_count": int(regime.pseudo_count),
            "sample_count": int(len(selected)),
            "observation_count": int(len(selected_observations)),
            "internal_train_count": int((selected["regime_split"] == "internal_train").sum()),
            "internal_validation_count": int(
                (selected["regime_split"] == "internal_validation").sum()
            ),
            "split_seed": REGIME_SEED_BASE + int(regime.regime_index),
        }
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    final_test = samples[
        (samples["label_source"] == "ground_truth") & (samples["frozen_split"] == "final_test")
    ].copy()
    test_folder = output_root / "final_test_locked"
    test_folder.mkdir(parents=True, exist_ok=True)
    final_test.to_csv(test_folder / "samples.csv", index=False)
    observations[observations["sample_id"].isin(final_test["sample_id"])].to_csv(
        test_folder / "observations.csv", index=False
    )


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    samples = build_sample_manifest()
    observations = build_observation_manifest(samples)
    if args.skip_crop_extraction:
        observations["crop_path"] = ""
        observations["crop_status"] = "not_extracted"
    else:
        observations = extract_crops(observations, output_root, args.jpeg_quality)

    samples.to_csv(output_root / "canonical_samples.csv", index=False)
    observations.to_csv(output_root / "canonical_observations.csv", index=False)
    write_regimes(samples, observations, output_root)

    summary = {
        "sample_count": int(len(samples)),
        "ground_truth_count": int((samples["label_source"] == "ground_truth").sum()),
        "pseudo_count": int((samples["label_source"] == "pseudo").sum()),
        "observation_count": int(len(observations)),
        "crop_count": int((observations["crop_status"] == "ok").sum()),
        "regime_count": 7,
        "final_test_count": int(
            ((samples["label_source"] == "ground_truth") & (samples["frozen_split"] == "final_test")).sum()
        ),
    }
    (output_root / "preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Prepared datasets at {output_root}")


if __name__ == "__main__":
    main()
