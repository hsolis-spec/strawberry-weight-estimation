"""Evaluate strawberry detectors and trackers on cleaned Danone video labels.

Inputs:
- cleaned Label Studio ground truth CSV from
  preprocess_label_studio_tracking_ground_truth.py
- the source video
- one or more YOLO detector weights

Outputs:
- detector metrics per model
- tracker metrics per model/tracker pair
- raw prediction CSV files for traceability
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO


DEFAULT_VIDEO = "datasets/Danaone Data/google_photos_extracted/PXL_20260427_161805869.LS.mp4"
DEFAULT_GT = "datasets/Danaone Data/project-16-cleaned-ground-truth.csv"
DEFAULT_OUTPUT = "runs/evaluation/danone_project16_detector_tracker"
DEFAULT_MODELS = {
    "best_may18": "detection_models/model_versions/best_may18.pt",
    "best_june11": "detection_models/model_versions/best_june11.pt",
    "best_june21_from_best_may18_clean_quick": (
        "detection_models/model_versions/best_june21_from_best_may18_clean_quick.pt"
    ),
    "best_june21_from_best_june11_clean_quick": (
        "detection_models/model_versions/best_june21_from_best_june11_clean_quick.pt"
    ),
}


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def load_ground_truth(path: Path) -> tuple[dict[int, list[dict[str, Any]]], list[int]]:
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            frame_index = int(row["frame_zero_indexed"])
            by_frame[frame_index].append(
                {
                    "frame_index": frame_index,
                    "track_id": row["label_studio_track_id"],
                    "track_index": int(row["track_index"]),
                    "box": (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
                }
            )
    return dict(by_frame), sorted(by_frame)


def greedy_match(
    gt_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    candidates = []
    for gt_index, gt in enumerate(gt_rows):
        for pred_index, pred in enumerate(pred_rows):
            iou = box_iou(gt["box"], pred["box"])
            if iou >= iou_threshold:
                candidates.append((iou, gt_index, pred_index))
    candidates.sort(reverse=True)
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches = []
    for iou, gt_index, pred_index in candidates:
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        matches.append((gt_index, pred_index, iou))
    return matches


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def average_precision(recalls: list[float], precisions: list[float]) -> float:
    if not recalls:
        return 0.0
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = max(mpre[index], mpre[index + 1])
    ap = 0.0
    for index in range(1, len(mrec)):
        if mrec[index] != mrec[index - 1]:
            ap += (mrec[index] - mrec[index - 1]) * mpre[index]
    return ap


def compute_ap(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    predictions: list[dict[str, Any]],
    iou_threshold: float,
) -> float:
    gt_total = sum(len(rows) for rows in gt_by_frame.values())
    matched_gt: dict[int, set[int]] = defaultdict(set)
    tp_values = []
    fp_values = []
    for pred in sorted(predictions, key=lambda row: row["confidence"], reverse=True):
        frame = pred["frame_index"]
        gt_rows = gt_by_frame.get(frame, [])
        best_gt_index = None
        best_iou = 0.0
        for gt_index, gt in enumerate(gt_rows):
            if gt_index in matched_gt[frame]:
                continue
            iou = box_iou(gt["box"], pred["box"])
            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index
        if best_gt_index is not None and best_iou >= iou_threshold:
            matched_gt[frame].add(best_gt_index)
            tp_values.append(1)
            fp_values.append(0)
        else:
            tp_values.append(0)
            fp_values.append(1)

    cumulative_tp = 0
    cumulative_fp = 0
    recalls = []
    precisions = []
    for tp, fp in zip(tp_values, fp_values):
        cumulative_tp += tp
        cumulative_fp += fp
        recalls.append(cumulative_tp / gt_total if gt_total else 0.0)
        precisions.append(cumulative_tp / (cumulative_tp + cumulative_fp) if cumulative_tp + cumulative_fp else 0.0)
    return average_precision(recalls, precisions)


def detector_metrics(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    predictions: list[dict[str, Any]],
    conf_threshold: float,
    match_iou: float,
) -> dict[str, Any]:
    filtered_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for pred in predictions:
        if pred["confidence"] >= conf_threshold:
            filtered_by_frame[pred["frame_index"]].append(pred)

    tp = fp = fn = 0
    matched_ious = []
    for frame, gt_rows in gt_by_frame.items():
        pred_rows = filtered_by_frame.get(frame, [])
        matches = greedy_match(gt_rows, pred_rows, match_iou)
        tp += len(matches)
        fp += len(pred_rows) - len(matches)
        fn += len(gt_rows) - len(matches)
        matched_ious.extend(iou for _, _, iou in matches)

    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    ap50 = compute_ap(gt_by_frame, predictions, 0.50)
    thresholds = [round(0.50 + 0.05 * index, 2) for index in range(10)]
    aps = [compute_ap(gt_by_frame, predictions, threshold) for threshold in thresholds]
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": sum(matched_ious) / len(matched_ious) if matched_ious else 0.0,
        "mAP50": ap50,
        "mAP50-95": sum(aps) / len(aps) if aps else 0.0,
        "predictions_at_conf_threshold": sum(len(rows) for rows in filtered_by_frame.values()),
        "all_predictions_for_ap": len(predictions),
    }


def write_prediction_csv(rows: list[dict[str, Any]], output_path: Path, include_track: bool = False) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["frame_index", "confidence", "x1", "y1", "x2", "y2"]
    if include_track:
        fieldnames.insert(1, "track_id")
        fieldnames.insert(1, "tracker")
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def run_detector(
    model: YOLO,
    video_path: Path,
    eval_frames: list[int],
    imgsz: int,
    ap_conf: float,
) -> list[dict[str, Any]]:
    eval_set = set(eval_frames)
    max_frame = max(eval_frames)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    rows = []
    frame_index = 0
    while frame_index <= max_frame:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index in eval_set:
            result = model.predict(frame, conf=ap_conf, imgsz=imgsz, verbose=False)[0]
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                    rows.append(
                        {
                            "frame_index": frame_index,
                            "confidence": float(box.conf[0].item()),
                            "box": (x1, y1, x2, y2),
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                        }
                    )
        frame_index += 1
    capture.release()
    return rows


def run_bytetrack_or_botsort(
    tracker_name: str,
    model: YOLO,
    video_path: Path,
    eval_frames: list[int],
    imgsz: int,
    conf: float,
) -> list[dict[str, Any]]:
    tracker_yaml = "bytetrack.yaml" if tracker_name == "bytetrack" else "botsort.yaml"
    eval_set = set(eval_frames)
    max_frame = max(eval_frames)
    rows = []
    results = model.track(
        source=str(video_path),
        tracker=tracker_yaml,
        conf=conf,
        imgsz=imgsz,
        persist=True,
        save=False,
        verbose=False,
        stream=True,
    )
    for frame_index, result in enumerate(results):
        if frame_index > max_frame:
            break
        if frame_index not in eval_set:
            continue
        if result.boxes is None or result.boxes.id is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
            rows.append(
                {
                    "tracker": tracker_name,
                    "frame_index": frame_index,
                    "track_id": int(box.id[0].item()),
                    "confidence": float(box.conf[0].item()),
                    "box": (x1, y1, x2, y2),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
    return rows


def run_deepsort(
    model: YOLO,
    video_path: Path,
    eval_frames: list[int],
    imgsz: int,
    conf: float,
    max_age: int,
) -> list[dict[str, Any]]:
    try:
        from deep_sort_realtime.deepsort_tracker import DeepSort
    except ImportError as error:
        raise RuntimeError("deep-sort-realtime is not installed") from error

    eval_set = set(eval_frames)
    max_frame = max(eval_frames)
    tracker = DeepSort(max_age=max_age)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    rows = []
    frame_index = 0
    while frame_index <= max_frame:
        ok, frame = capture.read()
        if not ok:
            break
        result = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                detections.append(([x1, y1, x2 - x1, y2 - y1], float(box.conf[0].item()), "strawberry"))
        tracks = tracker.update_tracks(detections, frame=frame)
        if frame_index in eval_set:
            for track in tracks:
                if not track.is_confirmed():
                    continue
                x1, y1, x2, y2 = [float(value) for value in track.to_ltrb()]
                rows.append(
                    {
                        "tracker": "deepsort",
                        "frame_index": frame_index,
                        "track_id": int(track.track_id),
                        "confidence": getattr(track, "det_conf", None) or 0.0,
                        "box": (x1, y1, x2, y2),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    }
                )
        frame_index += 1
    capture.release()
    return rows


def greedy_identity_score(pair_counts: dict[tuple[str, int], int], total_gt: int, total_pred: int) -> tuple[int, float]:
    assigned_gt: set[str] = set()
    assigned_pred: set[int] = set()
    idtp = 0
    for (gt_id, pred_id), count in sorted(pair_counts.items(), key=lambda item: item[1], reverse=True):
        if gt_id in assigned_gt or pred_id in assigned_pred:
            continue
        assigned_gt.add(gt_id)
        assigned_pred.add(pred_id)
        idtp += count
    idfp = max(0, total_pred - idtp)
    idfn = max(0, total_gt - idtp)
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if (2 * idtp + idfp + idfn) else 0.0
    return idtp, idf1


def tracker_metrics(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    tracked_rows: list[dict[str, Any]],
    match_iou: float,
) -> dict[str, Any]:
    pred_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in tracked_rows:
        pred_by_frame[row["frame_index"]].append(row)

    tp = fp = fn = id_switches = 0
    matched_ious = []
    previous_assignment: dict[str, int] = {}
    pair_counts: dict[tuple[str, int], int] = defaultdict(int)
    gt_visible_counts: dict[str, int] = defaultdict(int)
    gt_matched_counts: dict[str, int] = defaultdict(int)

    for frame in sorted(gt_by_frame):
        gt_rows = gt_by_frame[frame]
        pred_rows = pred_by_frame.get(frame, [])
        for gt in gt_rows:
            gt_visible_counts[gt["track_id"]] += 1
        matches = greedy_match(gt_rows, pred_rows, match_iou)
        tp += len(matches)
        fp += len(pred_rows) - len(matches)
        fn += len(gt_rows) - len(matches)
        for gt_index, pred_index, iou in matches:
            gt_id = gt_rows[gt_index]["track_id"]
            pred_id = int(pred_rows[pred_index]["track_id"])
            if gt_id in previous_assignment and previous_assignment[gt_id] != pred_id:
                id_switches += 1
            previous_assignment[gt_id] = pred_id
            pair_counts[(gt_id, pred_id)] += 1
            gt_matched_counts[gt_id] += 1
            matched_ious.append(iou)

    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    gt_total = sum(len(rows) for rows in gt_by_frame.values())
    pred_total = len(tracked_rows)
    idtp, idf1 = greedy_identity_score(pair_counts, gt_total, pred_total)
    mota = 1 - (fn + fp + id_switches) / gt_total if gt_total else 0.0
    mostly_tracked = sum(
        1 for gt_id, count in gt_visible_counts.items()
        if gt_matched_counts.get(gt_id, 0) / count >= 0.80
    )
    mostly_lost = sum(
        1 for gt_id, count in gt_visible_counts.items()
        if gt_matched_counts.get(gt_id, 0) / count <= 0.20
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": sum(matched_ious) / len(matched_ious) if matched_ious else 0.0,
        "id_switches": id_switches,
        "mota": mota,
        "idtp_greedy": idtp,
        "idf1_greedy": idf1,
        "mostly_tracked_gt_tracks": mostly_tracked,
        "mostly_lost_gt_tracks": mostly_lost,
        "gt_tracks": len(gt_visible_counts),
        "predicted_tracks": len({int(row["track_id"]) for row in tracked_rows}),
        "tracked_predictions": pred_total,
    }


def save_metrics_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Danone detector/tracker models.")
    parser.add_argument("--video", default=DEFAULT_VIDEO)
    parser.add_argument("--ground-truth", default=DEFAULT_GT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--ap-conf", type=float, default=0.001)
    parser.add_argument("--eval-conf", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--deep-sort-max-age", type=int, default=30)
    parser.add_argument("--skip-trackers", action="store_true")
    parser.add_argument("--model-name", default=None, help="Evaluate one model with this display name.")
    parser.add_argument("--weights", default=None, help="Evaluate one model from this weights path.")
    args = parser.parse_args()

    video_path = Path(args.video)
    gt_by_frame, eval_frames = load_ground_truth(Path(args.ground_truth))
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    detector_rows = []
    tracker_rows = []
    all_metrics: dict[str, Any] = {
        "video": str(video_path),
        "ground_truth": str(args.ground_truth),
        "evaluated_frames": len(eval_frames),
        "gt_boxes": sum(len(rows) for rows in gt_by_frame.values()),
        "gt_tracks": len({row["track_id"] for rows in gt_by_frame.values() for row in rows}),
        "detectors": {},
        "trackers": {},
    }

    if args.model_name or args.weights:
        if not args.model_name or not args.weights:
            raise SystemExit("--model-name and --weights must be provided together.")
        models = {args.model_name: args.weights}
    else:
        models = DEFAULT_MODELS

    for model_name, weights in models.items():
        print(f"\n=== Detector {model_name} ===")
        model = YOLO(weights)
        predictions = run_detector(model, video_path, eval_frames, args.imgsz, args.ap_conf)
        prediction_csv = output_root / "predictions" / f"{model_name}_detections.csv"
        write_prediction_csv(predictions, prediction_csv)
        metrics = detector_metrics(gt_by_frame, predictions, args.eval_conf, args.match_iou)
        detector_rows.append({"model": model_name, "weights": weights, **metrics})
        all_metrics["detectors"][model_name] = metrics
        print(json.dumps(metrics, indent=2))

        if args.skip_trackers:
            continue

        for tracker_name in ("bytetrack", "botsort", "deepsort"):
            print(f"--- Tracker {tracker_name} with {model_name} ---")
            try:
                if tracker_name in {"bytetrack", "botsort"}:
                    tracked = run_bytetrack_or_botsort(
                        tracker_name, model, video_path, eval_frames, args.imgsz, args.eval_conf
                    )
                else:
                    tracked = run_deepsort(
                        model, video_path, eval_frames, args.imgsz, args.eval_conf, args.deep_sort_max_age
                    )
            except Exception as error:  # Keep other tracker runs alive.
                metrics_tracker = {"error": str(error)}
                tracked = []
                print(f"{tracker_name} failed: {error}")
            else:
                metrics_tracker = tracker_metrics(gt_by_frame, tracked, args.match_iou)
                print(json.dumps(metrics_tracker, indent=2))
            tracker_csv = output_root / "predictions" / f"{model_name}_{tracker_name}_tracks.csv"
            write_prediction_csv(tracked, tracker_csv, include_track=True)
            tracker_rows.append(
                {
                    "model": model_name,
                    "weights": weights,
                    "tracker": tracker_name,
                    **metrics_tracker,
                }
            )
            all_metrics["trackers"][f"{model_name}_{tracker_name}"] = metrics_tracker

    save_metrics_csv(detector_rows, output_root / "detector_metrics.csv")
    save_metrics_csv(tracker_rows, output_root / "tracker_metrics.csv")
    (output_root / "metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\nSaved detector metrics to {output_root / 'detector_metrics.csv'}")
    print(f"Saved tracker metrics to {output_root / 'tracker_metrics.csv'}")
    print(f"Saved all metrics to {output_root / 'metrics.json'}")


if __name__ == "__main__":
    main()
