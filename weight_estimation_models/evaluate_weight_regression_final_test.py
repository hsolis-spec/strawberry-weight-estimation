#!/usr/bin/env python3
"""Evaluate validation-selected weight regressors once on the locked final test set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from matplotlib.lines import Line2D
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.train_weight_track_regression_cached import (
    CachedTrackDataset,
    collate_tracks,
    evaluate,
    resolve_device,
)
from weight_estimation_models.weight_track_regression import FeatureTrackRegressor


DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT / "reports/weight_regression_experiment_nov30/prepared_datasets"
)
DEFAULT_CACHE_ROOT = (
    PROJECT_ROOT
    / "farmshare_results/weight_regression_14x3_completed_20261202/feature_cache"
)
DEFAULT_MODEL_ROOT = (
    PROJECT_ROOT
    / "farmshare_results/weight_regression_14x25_dropout04_lr1e4_dec2/models"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/weight_regression_experiment_nov30/final_test_evaluation_dec2"
)

REGIME_LABELS = {
    0: "50 GT + 0 pseudo",
    1: "50 GT + 50 pseudo",
    2: "50 GT + 100 pseudo",
    3: "50 GT + 200 pseudo",
    4: "50 GT + 300 pseudo",
    5: "50 GT + 379 pseudo",
    6: "0 GT + 429 pseudo",
}
ARCHITECTURE_STYLES = {
    "convnext_tiny": {
        "label": "ConvNeXt-Tiny",
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
    },
    "dinov2_vits14": {
        "label": "DINOv2 ViT-S/14",
        "color": "#D55E00",
        "marker": "s",
        "linestyle": "--",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def regime_label_from_name(regime: str) -> str:
    parts = regime.split("_")
    gt_count = int(parts[2].removeprefix("gt"))
    pseudo_count = int(parts[3].removeprefix("pseudo"))
    return f"{gt_count} GT + {pseudo_count} pseudo"


def collect_selections(
    model_root: Path,
    selection_metric: str,
    expected_selections: int,
) -> list[dict[str, Any]]:
    selections: list[dict[str, Any]] = []
    for summary_path in sorted(model_root.glob("*/regime_*/best_summary.json")):
        summary = json.loads(summary_path.read_text())
        architecture = str(summary["architecture"])
        regime = str(summary["regime"])
        regime_index = int(regime.split("_")[1])
        best_epoch = int(summary["best_epoch"])
        checkpoint = summary_path.parent / f"checkpoint_epoch_{best_epoch:03d}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing selected checkpoint: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("architecture") != architecture:
            raise ValueError(f"Architecture mismatch: {checkpoint}")
        if payload.get("regime") != regime:
            raise ValueError(f"Regime mismatch: {checkpoint}")
        if int(payload.get("epoch", -1)) != best_epoch:
            raise ValueError(f"Epoch mismatch: {checkpoint}")
        checkpoint_val_mae = float(payload["metrics"][selection_metric])
        summary_val_mae = float(summary[selection_metric])
        if abs(checkpoint_val_mae - summary_val_mae) > 1e-6:
            raise ValueError(f"Validation metric mismatch: {checkpoint}")
        selections.append(
            {
                "architecture": architecture,
                "regime_index": regime_index,
                "regime": regime,
                "regime_label": regime_label_from_name(regime),
                "selected_epoch": best_epoch,
                "selection_metric": selection_metric,
                "selection_value": summary_val_mae,
                "checkpoint_path": str(checkpoint.resolve()),
                "checkpoint_sha256": sha256(checkpoint),
            }
        )
    selections.sort(key=lambda row: (row["architecture"], row["regime_index"]))
    if len(selections) != expected_selections:
        raise ValueError(
            f"Expected {expected_selections} validation-selected checkpoints, "
            f"found {len(selections)}"
        )
    return selections


def validate_inputs(
    dataset_root: Path,
    cache_root: Path,
    model_root: Path,
    selection_metric: str,
    expected_selections: int,
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    selections = collect_selections(model_root, selection_metric, expected_selections)
    samples_path = dataset_root / "final_test_locked/samples.csv"
    observations_path = dataset_root / "final_test_locked/observations.csv"
    if not samples_path.is_file() or not observations_path.is_file():
        raise FileNotFoundError("Locked final-test manifests are missing")
    samples = pd.read_csv(samples_path)
    observations = pd.read_csv(observations_path)
    if len(samples) != 13 or samples["sample_id"].nunique() != 13:
        raise ValueError("The locked final test set must contain exactly 13 unique berries")
    if set(samples["label_source"]) != {"ground_truth"}:
        raise ValueError("The final test set must contain ground-truth labels only")
    if set(observations["sample_id"]) != set(samples["sample_id"]):
        raise ValueError("Final-test sample and observation manifests disagree")
    if observations["observation_id"].duplicated().any():
        raise ValueError("Final-test observation IDs are not unique")
    for architecture in ARCHITECTURE_STYLES:
        cache_path = cache_root / f"{architecture}.pt"
        if not cache_path.is_file():
            raise FileNotFoundError(f"Missing feature cache: {cache_path}")
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cache.get("architecture") != architecture:
            raise ValueError(f"Feature-cache architecture mismatch: {cache_path}")
        missing = set(observations["observation_id"]) - set(cache["observation_ids"])
        if missing:
            raise ValueError(
                f"{len(missing)} final-test observations are absent from {cache_path}"
            )
    return selections, samples, observations


def run_selected_model(
    selection: dict[str, Any],
    samples: pd.DataFrame,
    observations: pd.DataFrame,
    cache_root: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    architecture = str(selection["architecture"])
    checkpoint_path = Path(str(selection["checkpoint_path"]))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cache = torch.load(
        cache_root / f"{architecture}.pt", map_location="cpu", weights_only=False
    )
    run_args = checkpoint["run_config"]["args"]
    dataset = CachedTrackDataset(
        samples,
        observations,
        cache,
        target_mean=float(checkpoint["target_mean"]),
        target_std=float(checkpoint["target_std"]),
        geometry_mean=checkpoint["geometry_mean"].float(),
        geometry_std=checkpoint["geometry_std"].float(),
        augmented=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_tracks,
        pin_memory=device.type == "cuda",
    )
    input_dim = int(cache["feature_dim"]) + int(cache["geometry"].shape[1])
    model = FeatureTrackRegressor(
        input_dim,
        attention_hidden_dim=int(run_args["attention_hidden_dim"]),
        head_hidden_dim=int(run_args["head_hidden_dim"]),
        dropout=float(run_args["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    metrics, predictions = evaluate(
        model,
        loader,
        device,
        float(checkpoint["target_mean"]),
        float(checkpoint["target_std"]),
    )
    source_by_sample = samples.set_index("sample_id")["source_bucket"].to_dict()
    for row in predictions:
        row.update(
            {
                "source_bucket": source_by_sample[row["sample_id"]],
                "architecture": architecture,
                "regime_index": int(selection["regime_index"]),
                "regime": selection["regime"],
                "regime_label": selection["regime_label"],
                "selected_epoch": int(selection["selected_epoch"]),
            }
        )
    result = {
        **selection,
        "test_berries": len(samples),
        "test_mae_g": metrics["mae_g"],
        "test_rmse_g": metrics["rmse_g"],
        "test_mean_signed_error_g": metrics["mean_signed_error_g"],
        "test_r2": metrics["r2"],
    }
    return result, predictions


def plot_test_mae(scorecard: pd.DataFrame, output_root: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 20,
            "axes.labelsize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 11,
        }
    )
    fig, ax = plt.subplots(figsize=(13.5, 7.5))
    for architecture, group in scorecard.groupby("architecture", sort=True):
        style = ARCHITECTURE_STYLES[architecture]
        group = group.sort_values("regime_index")
        ax.plot(
            group["regime_index"] + 1,
            group["test_mae_g"],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.5,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=style["label"],
        )
    ax.set_title("Holdout MAE by Data Regime", loc="left", fontweight="bold", pad=18)
    ax.text(
        0,
        1.01,
        "Evaluation across 13 ground-truth berries; lower MAE is better",
        transform=ax.transAxes,
        color="#52606A",
        fontsize=11,
        ha="left",
        va="bottom",
    )
    ax.set_xlabel("Data regime")
    ax.set_ylabel("Mean absolute error (g)")
    labels = scorecard.sort_values("regime_index").drop_duplicates("regime_index")
    ax.set_xticks(
        labels["regime_index"] + 1,
        [
            f"R{int(index) + 1}\n{label}"
            for index, label in zip(labels["regime_index"], labels["regime_label"])
        ],
    )
    ax.grid(True, color="#D7DDE1", linewidth=0.8, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(output_root / "final_test_mae_by_regime.png", dpi=220, facecolor="white")
    fig.savefig(output_root / "final_test_mae_by_regime.pdf", facecolor="white")
    plt.close(fig)


def plot_validation_vs_test(scorecard: pd.DataFrame, output_root: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    low = min(scorecard["selection_value"].min(), scorecard["test_mae_g"].min())
    high = max(scorecard["selection_value"].max(), scorecard["test_mae_g"].max())
    padding = max(1.0, (high - low) * 0.08)
    ax.plot(
        [low - padding, high + padding],
        [low - padding, high + padding],
        color="#9CA3AF",
        linestyle=":",
        linewidth=1.5,
        label="Equal validation and test MAE",
    )
    for architecture, group in scorecard.groupby("architecture", sort=True):
        style = ARCHITECTURE_STYLES[architecture]
        ax.scatter(
            group["selection_value"],
            group["test_mae_g"],
            s=85,
            color=style["color"],
            marker=style["marker"],
            edgecolor="white",
            linewidth=0.8,
            label=style["label"],
            zorder=3,
        )
        for row in group.itertuples(index=False):
            ax.annotate(
                f"R{row.regime_index + 1}",
                (row.selection_value, row.test_mae_g),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
            )
    weighted = set(scorecard["selection_metric"]) == {"validation_weighted_mae_g"}
    validation_label = "Weighted Internal Validation" if weighted else "Internal Validation"
    ax.set_title(f"{validation_label} vs. Holdout MAE", loc="left", fontweight="bold")
    ax.set_xlabel(f"Selected checkpoint {validation_label.lower()} MAE (g)")
    ax.set_ylabel("Holdout MAE (g)")
    ax.grid(True, color="#D7DDE1", linewidth=0.8, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_root / "validation_vs_final_test_mae.png", dpi=220, facecolor="white")
    fig.savefig(output_root / "validation_vs_final_test_mae.pdf", facecolor="white")
    plt.close(fig)


def write_markdown(scorecard: pd.DataFrame, output_root: Path) -> None:
    lines = [
        "# Holdout Evaluation",
        "",
        "Each checkpoint was selected by its configured internal-validation metric before holdout inference.",
        "The previously used 13-berry ground-truth holdout was evaluated once per selected model in this screen.",
        "All metrics are computed across the 13 physical berries, with one prediction per berry.",
        "",
        "| Architecture | Regime | Selected epoch | Validation MAE (g) | Test MAE (g) | Test RMSE (g) | Test signed error (g) | Test R2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in scorecard.itertuples(index=False):
        lines.append(
            f"| {ARCHITECTURE_STYLES[row.architecture]['label']} | {row.regime_index + 1} | "
            f"{row.selected_epoch} | {row.selection_value:.3f} | {row.test_mae_g:.3f} | "
            f"{row.test_rmse_g:.3f} | {row.test_mean_signed_error_g:+.3f} | {row.test_r2:.3f} |"
        )
    (output_root / "FINAL_TEST_SCORECARD.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--selection-metric", default="validation_mae_g")
    parser.add_argument("--expected-selections", type=int, default=14)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    cache_root = args.cache_root.resolve()
    model_root = args.model_root.resolve()
    output_root = args.output_root.resolve()
    selections, samples, observations = validate_inputs(
        dataset_root,
        cache_root,
        model_root,
        args.selection_metric,
        args.expected_selections,
    )
    if args.preflight_only:
        print("PRECHECK PASSED")
        print(f"Validation-selected checkpoints: {len(selections)}")
        print(f"Locked ground-truth test berries: {len(samples)}")
        print(f"Cached final-test observations: {len(observations)}")
        return
    if output_root.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing final-test evaluation: {output_root}"
        )

    staging_root = output_root.with_name(output_root.name + ".staging")
    if staging_root.exists():
        raise FileExistsError(f"Staging directory already exists: {staging_root}")
    staging_root.mkdir(parents=True)
    write_csv(staging_root / "selected_checkpoints_frozen.csv", selections)
    (staging_root / "selected_checkpoints_frozen.json").write_text(
        json.dumps(selections, indent=2) + "\n"
    )
    protocol = {
        "selection_rule": f"minimum {args.selection_metric} across available epochs",
        "selection_frozen_before_test_inference": True,
        "test_set": "final_test_locked",
        "test_berries": len(samples),
        "test_observations": len(observations),
        "test_label_source": "ground_truth",
        "test_augmentation": "original views only",
        "test_metrics": ["MAE_g", "RMSE_g", "mean_signed_error_g", "R2"],
        "checkpoint_count": len(selections),
    }
    (staging_root / "evaluation_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n"
    )

    device = resolve_device(args.device)
    score_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for selection in selections:
        result, predictions = run_selected_model(
            selection,
            samples,
            observations,
            cache_root,
            device,
            args.batch_size,
        )
        score_rows.append(result)
        prediction_rows.extend(predictions)
        print(
            f"[{selection['architecture']}/R{selection['regime_index'] + 1}] "
            f"epoch={selection['selected_epoch']} test_MAE={result['test_mae_g']:.3f}g",
            flush=True,
        )

    scorecard = pd.DataFrame(score_rows).sort_values(
        ["architecture", "regime_index"]
    )
    predictions = pd.DataFrame(prediction_rows).sort_values(
        ["architecture", "regime_index", "sample_id"]
    )
    scorecard.to_csv(staging_root / "final_test_scorecard.csv", index=False)
    (staging_root / "final_test_scorecard.json").write_text(
        scorecard.to_json(orient="records", indent=2) + "\n"
    )
    predictions.to_csv(staging_root / "final_test_predictions.csv", index=False)
    write_markdown(scorecard, staging_root)
    plot_test_mae(scorecard, staging_root)
    plot_validation_vs_test(scorecard, staging_root)
    shutil.move(str(staging_root), str(output_root))
    print(f"Final-test evaluation written to {output_root}")


if __name__ == "__main__":
    main()
