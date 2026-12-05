#!/usr/bin/env python3
"""Evaluate eight GT-validation-selected weighted regressors on the 13-berry holdout."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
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
DEFAULT_CACHE_ROOT = PROJECT_ROOT / "runs/weight_regression_14x3_dec1/feature_cache"
DEFAULT_SELECTION_MANIFEST = (
    PROJECT_ROOT
    / "reports/weight_regression_experiment_nov30/gt_weighted_selected8_final_test_dec3"
    / "selected_checkpoints_pretest.csv"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "runs/weight_regression_gt_weighted_selected8_final_test_dec3"
)
EXPECTED_PAIRS = {
    (architecture, regime_index)
    for architecture in ("convnext_tiny", "dinov2_vits14")
    for regime_index in (2, 3, 4, 5)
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


def load_selections(manifest_path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(manifest_path)
    required = {
        "architecture", "regime_index", "regime", "regime_label", "selected_epoch",
        "selection_metric", "selection_value", "branch", "checkpoint_relative_path",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Selection manifest is missing columns: {sorted(missing)}")
    pairs = set(zip(frame["architecture"], frame["regime_index"].astype(int)))
    if len(frame) != 8 or pairs != EXPECTED_PAIRS:
        raise ValueError(f"Expected exactly 8 unique architecture/regime selections; found {pairs}")
    if set(frame["selection_metric"]) != {"validation_gt_mae_g"}:
        raise ValueError("All checkpoints must be selected by validation_gt_mae_g")

    selections: list[dict[str, Any]] = []
    for row in frame.sort_values(["architecture", "regime_index"]).to_dict(orient="records"):
        checkpoint_path = (PROJECT_ROOT / row["checkpoint_relative_path"]).resolve()
        if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing selected checkpoint: {checkpoint_path}")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if payload.get("architecture") != row["architecture"]:
            raise ValueError(f"Architecture mismatch: {checkpoint_path}")
        if payload.get("regime") != row["regime"]:
            raise ValueError(f"Regime mismatch: {checkpoint_path}")
        if int(payload.get("epoch", -1)) != int(row["selected_epoch"]):
            raise ValueError(f"Epoch mismatch: {checkpoint_path}")
        recorded = float(payload["metrics"]["validation_gt_mae_g"])
        if abs(recorded - float(row["selection_value"])) > 1e-6:
            raise ValueError(
                f"GT-validation MAE mismatch for {checkpoint_path}: "
                f"checkpoint={recorded}, manifest={row['selection_value']}"
            )
        selections.append(
            {
                **row,
                "regime_index": int(row["regime_index"]),
                "selected_epoch": int(row["selected_epoch"]),
                "selection_value": float(row["selection_value"]),
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": sha256(checkpoint_path),
            }
        )
    return selections


def validate_inputs(
    dataset_root: Path,
    cache_root: Path,
    selection_manifest: Path,
) -> tuple[list[dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    selections = load_selections(selection_manifest)
    samples = pd.read_csv(dataset_root / "final_test_locked/samples.csv")
    observations = pd.read_csv(dataset_root / "final_test_locked/observations.csv")
    if len(samples) != 13 or samples["sample_id"].nunique() != 13:
        raise ValueError("The holdout must contain exactly 13 unique berries")
    if set(samples["label_source"]) != {"ground_truth"}:
        raise ValueError("The holdout must contain only ground-truth labels")
    if set(observations["sample_id"]) != set(samples["sample_id"]):
        raise ValueError("Holdout sample and observation manifests disagree")
    if observations["observation_id"].duplicated().any():
        raise ValueError("Holdout observation IDs are not unique")
    for architecture in ARCHITECTURE_STYLES:
        cache_path = cache_root / f"{architecture}.pt"
        if not cache_path.is_file() or cache_path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing feature cache: {cache_path}")
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cache.get("architecture") != architecture:
            raise ValueError(f"Feature-cache architecture mismatch: {cache_path}")
        missing = set(observations["observation_id"]) - set(cache["observation_ids"])
        if missing:
            raise ValueError(f"{len(missing)} holdout observations absent from {cache_path}")
    return selections, samples, observations


def plot_test_mae(scorecard: pd.DataFrame, output_root: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.8, 7.2))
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
    fig.suptitle(
        "GT-Upweighted Models: Holdout MAE",
        x=0.08,
        y=0.98,
        ha="left",
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.935,
        "Eight checkpoints frozen by lowest GT-only internal-validation MAE; lower is better",
        color="#52606A",
        fontsize=11,
        ha="left",
        va="top",
    )
    ax.set_xlabel("Data regime")
    ax.set_ylabel("Holdout mean absolute error (g)")
    labels = scorecard.sort_values("regime_index").drop_duplicates("regime_index")
    ax.set_xticks(labels["regime_index"] + 1, [f"R{i + 1}\n{label}" for i, label in zip(labels["regime_index"], labels["regime_label"])])
    ax.grid(True, color="#D7DDE1", linewidth=0.8, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(output_root / "holdout_mae_by_regime.png", dpi=220, facecolor="white")
    fig.savefig(output_root / "holdout_mae_by_regime.pdf", facecolor="white")
    plt.close(fig)


def plot_validation_vs_test(scorecard: pd.DataFrame, output_root: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.2, 7.8))
    low = min(scorecard["selection_value"].min(), scorecard["test_mae_g"].min())
    high = max(scorecard["selection_value"].max(), scorecard["test_mae_g"].max())
    padding = max(1.0, (high - low) * 0.08)
    ax.plot(
        [low - padding, high + padding],
        [low - padding, high + padding],
        color="#9CA3AF",
        linestyle=":",
        linewidth=1.5,
        label="Equal validation and holdout MAE",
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
    ax.set_title("GT-Only Validation vs. Holdout MAE", loc="left", fontsize=18, fontweight="bold")
    ax.set_xlabel("GT-only internal-validation MAE (g)")
    ax.set_ylabel("Holdout MAE (g)")
    ax.grid(True, color="#D7DDE1", linewidth=0.8, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_root / "gt_validation_vs_holdout_mae.png", dpi=220, facecolor="white")
    fig.savefig(output_root / "gt_validation_vs_holdout_mae.pdf", facecolor="white")
    plt.close(fig)


def write_markdown(scorecard: pd.DataFrame, output_root: Path) -> None:
    lines = [
        "# GT-Upweighted Eight-Model Holdout Evaluation",
        "",
        "One checkpoint per architecture/regime pair was frozen by minimum GT-only internal-validation MAE before this evaluation.",
        "The 13-berry ground-truth holdout had been evaluated in a prior experiment and is therefore not an untouched test set.",
        "All metrics use one prediction per physical berry.",
        "",
        "| Architecture | Regime | Branch | Epoch | GT val MAE (g) | Holdout MAE (g) | Holdout RMSE (g) | Holdout signed error (g) | Holdout R2 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in scorecard.itertuples(index=False):
        lines.append(
            f"| {ARCHITECTURE_STYLES[row.architecture]['label']} | R{row.regime_index + 1} | "
            f"{row.branch} | {row.selected_epoch} | {row.selection_value:.3f} | "
            f"{row.test_mae_g:.3f} | {row.test_rmse_g:.3f} | "
            f"{row.test_mean_signed_error_g:+.3f} | {row.test_r2:.3f} |"
        )
    (output_root / "HOLDOUT_SCORECARD.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--selection-manifest", type=Path, default=DEFAULT_SELECTION_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    selections, samples, observations = validate_inputs(
        args.dataset_root.resolve(),
        args.cache_root.resolve(),
        args.selection_manifest.resolve(),
    )
    if args.preflight_only:
        print("PRECHECK PASSED")
        print(f"Frozen checkpoints: {len(selections)}")
        print(f"Ground-truth holdout berries: {len(samples)}")
        print(f"Cached holdout observations: {len(observations)}")
        return

    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation: {output_root}")
    staging_root = output_root.with_name(output_root.name + ".staging")
    if staging_root.exists():
        raise FileExistsError(f"Staging directory already exists: {staging_root}")
    staging_root.mkdir(parents=True)
    write_csv(staging_root / "selected_checkpoints_frozen.csv", selections)
    (staging_root / "selected_checkpoints_frozen.json").write_text(
        json.dumps(selections, indent=2) + "\n"
    )
    protocol = {
        "selection_rule": "minimum GT-only internal-validation MAE across both epoch-35 branches",
        "selection_frozen_before_holdout_inference": True,
        "holdout_previously_evaluated": True,
        "holdout_berries": len(samples),
        "holdout_observations": len(observations),
        "holdout_label_source": "ground_truth",
        "augmentation": "none; original observations only",
        "metrics": ["MAE_g", "RMSE_g", "mean_signed_error_g", "R2"],
        "checkpoint_count": len(selections),
        "plots_generated_on_cluster": not args.skip_plots,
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
            args.cache_root.resolve(),
            device,
            args.batch_size,
        )
        score_rows.append(result)
        prediction_rows.extend(predictions)
        print(
            f"[{selection['architecture']}/R{selection['regime_index'] + 1}] "
            f"branch={selection['branch']} epoch={selection['selected_epoch']} "
            f"holdout_MAE={result['test_mae_g']:.3f}g",
            flush=True,
        )

    scorecard = pd.DataFrame(score_rows).sort_values(["architecture", "regime_index"])
    predictions = pd.DataFrame(prediction_rows).sort_values(
        ["architecture", "regime_index", "sample_id"]
    )
    scorecard.to_csv(staging_root / "holdout_scorecard.csv", index=False)
    (staging_root / "holdout_scorecard.json").write_text(
        scorecard.to_json(orient="records", indent=2) + "\n"
    )
    predictions.to_csv(staging_root / "holdout_predictions.csv", index=False)
    write_markdown(scorecard, staging_root)
    if not args.skip_plots:
        plot_test_mae(scorecard, staging_root)
        plot_validation_vs_test(scorecard, staging_root)
    shutil.move(str(staging_root), str(output_root))
    print(f"Holdout evaluation written to {output_root}")


if __name__ == "__main__":
    main()
