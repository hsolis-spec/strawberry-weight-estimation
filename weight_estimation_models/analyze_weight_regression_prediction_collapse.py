#!/usr/bin/env python3
"""Diagnose regression-to-the-mean behavior across completed weight screens."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/weight_regression_cross_round_prediction_diagnostics_dec4"
)
ROUNDS = {
    "initial_training": (
        "Initial training",
        PROJECT_ROOT
        / "reports/weight_regression_experiment_nov30/final_test_evaluation_dec2"
        / "final_test_predictions.csv",
    ),
    "gt_upweighted": (
        "GT upweighting",
        PROJECT_ROOT
        / "farmshare_results/weight_regression_gt_weighted_selected8_final_test_dec3"
        / "holdout_predictions.csv",
    ),
    "gt_upweighted_cleaned": (
        "GT upweighting + cleaned pseudo",
        PROJECT_ROOT
        / "reports/weight_regression_experiment_dec3_cleaned_pseudo"
        / "dropout05_holdout_evaluation/final_test_predictions.csv",
    ),
}
ARCHITECTURES = {
    "convnext_tiny": {"label": "ConvNeXt-Tiny", "color": "#0072B2", "marker": "o"},
    "dinov2_vits14": {"label": "DINOv2 ViT-S/14", "color": "#D55E00", "marker": "s"},
}
SOURCE_COLORS = {"blue_house": "#56B4E9", "goodfarms": "#009E73"}
SOURCE_LABELS = {"blue_house": "Blue House", "goodfarms": "GoodFarms"}
ROUND_COLORS = {
    "initial_training": "#0072B2",
    "gt_upweighted": "#D55E00",
    "gt_upweighted_cleaned": "#009E73",
}


def read_rounds() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for round_id, (round_label, path) in ROUNDS.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        frame.insert(0, "round_id", round_id)
        frame.insert(1, "round_label", round_label)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    required = {
        "sample_id",
        "target_weight_g",
        "predicted_weight_g",
        "signed_error_g",
        "source_bucket",
        "architecture",
        "regime_index",
        "regime_label",
        "selected_epoch",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Prediction tables are missing columns: {sorted(missing)}")
    return data


def summarize_actuals(data: pd.DataFrame) -> pd.DataFrame:
    actuals = data[
        ["sample_id", "target_weight_g", "source_bucket"]
    ].drop_duplicates()
    if actuals["sample_id"].nunique() != 13:
        raise ValueError("Expected the same 13 holdout berries in all rounds")
    rows = []
    for source, group in [("all", actuals), *actuals.groupby("source_bucket")]:
        rows.append(
            {
                "source_bucket": source,
                "berry_count": len(group),
                "actual_mean_g": group["target_weight_g"].mean(),
                "actual_std_g": group["target_weight_g"].std(ddof=1),
                "actual_min_g": group["target_weight_g"].min(),
                "actual_max_g": group["target_weight_g"].max(),
            }
        )
    return pd.DataFrame(rows)


def summarize_models(data: pd.DataFrame, actual_std: float) -> pd.DataFrame:
    keys = [
        "round_id",
        "round_label",
        "architecture",
        "regime_index",
        "regime_label",
        "selected_epoch",
    ]
    rows = []
    for key, group in data.groupby(keys, sort=True, dropna=False):
        if len(group) != 13 or group["sample_id"].nunique() != 13:
            raise ValueError(f"Model {key} does not have exactly 13 berry predictions")
        target = group["target_weight_g"].to_numpy(dtype=float)
        predicted = group["predicted_weight_g"].to_numpy(dtype=float)
        prediction_std = float(np.std(predicted, ddof=1))
        correlation = float(np.corrcoef(target, predicted)[0, 1])
        row = dict(zip(keys, key))
        row.update(
            {
                "model_id": f"{key[2]}__R{int(key[3]) + 1}",
                "holdout_count": len(group),
                "target_std_g": actual_std,
                "prediction_mean_g": float(np.mean(predicted)),
                "prediction_std_g": prediction_std,
                "prediction_to_actual_std_ratio": prediction_std / actual_std,
                "prediction_target_pearson_r": correlation,
                "holdout_mae_g": float(group["signed_error_g"].abs().mean()),
                "holdout_mean_signed_error_g": float(group["signed_error_g"].mean()),
            }
        )
        for source, source_group in group.groupby("source_bucket"):
            row[f"{source}_count"] = len(source_group)
            row[f"{source}_prediction_mean_g"] = source_group["predicted_weight_g"].mean()
            row[f"{source}_mean_signed_error_g"] = source_group["signed_error_g"].mean()
            row[f"{source}_mae_g"] = source_group["signed_error_g"].abs().mean()
        row["corpus_signed_error_gap_g"] = (
            row["goodfarms_mean_signed_error_g"]
            - row["blue_house_mean_signed_error_g"]
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["round_id", "architecture", "regime_index"]
    )


def summarize_constant_baselines(data: pd.DataFrame) -> pd.DataFrame:
    actuals = data[
        ["sample_id", "target_weight_g", "source_bucket"]
    ].drop_duplicates()
    rows = []
    constants = {
        "holdout_mean": actuals["target_weight_g"].mean(),
        "holdout_median": actuals["target_weight_g"].median(),
    }
    for name, prediction in constants.items():
        errors = prediction - actuals["target_weight_g"]
        row = {
            "baseline": name,
            "constant_prediction_g": prediction,
            "prediction_std_g": 0.0,
            "mae_g": errors.abs().mean(),
            "rmse_g": float(np.sqrt(np.mean(errors**2))),
            "mean_signed_error_g": errors.mean(),
        }
        for source, group in actuals.assign(error=errors).groupby("source_bucket"):
            row[f"{source}_mean_signed_error_g"] = group["error"].mean()
            row[f"{source}_mae_g"] = group["error"].abs().mean()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_prediction_spread(models: pd.DataFrame, actual_std: float, path: Path) -> None:
    round_order = list(ROUNDS)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.8), sharey=True)
    for ax, round_id in zip(axes, round_order):
        group = models[models["round_id"] == round_id].sort_values(
            ["regime_index", "architecture"]
        )
        x = np.arange(len(group))
        for architecture, arch_group in group.groupby("architecture", sort=True):
            positions = [group.index.get_loc(index) for index in arch_group.index]
            style = ARCHITECTURES[architecture]
            ax.scatter(
                positions,
                arch_group["prediction_std_g"],
                color=style["color"],
                marker=style["marker"],
                s=70,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
        ax.axhline(
            actual_std,
            color="#222222",
            linestyle="--",
            linewidth=1.6,
            label=f"Actual holdout SD: {actual_std:.2f} g",
        )
        labels = [
            f"{'C' if row.architecture == 'convnext_tiny' else 'D'}-R{int(row.regime_index) + 1}"
            for row in group.itertuples(index=False)
        ]
        ax.set_xticks(x, labels, rotation=50, ha="right")
        ax.set_title(group["round_label"].iloc[0], fontweight="bold")
        ax.grid(axis="y", color="#D7DDE1", linewidth=0.8, alpha=0.75)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Standard deviation of 13 predictions (g)")
    fig.suptitle(
        "Prediction Spread Compared With the True Holdout Spread",
        x=0.06,
        y=0.98,
        ha="left",
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.925,
        "Lower-than-actual spread indicates compressed predictions; C = ConvNeXt, D = DINOv2",
        color="#52606A",
        fontsize=11,
        ha="left",
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker=style["marker"],
            color="none",
            markerfacecolor=style["color"],
            markeredgecolor="white",
            markersize=8,
            label=style["label"],
        )
        for style in ARCHITECTURES.values()
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color="#222222",
            linestyle="--",
            linewidth=1.6,
            label=f"Actual holdout SD: {actual_std:.2f} g",
        )
    )
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.965), frameon=False)
    fig.tight_layout(rect=(0.03, 0.03, 0.98, 0.89))
    fig.savefig(path, dpi=220, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot_corpus_bias(models: pd.DataFrame, path: Path) -> None:
    round_order = list(ROUNDS)
    fig, axes = plt.subplots(1, 3, figsize=(18, 9.5), sharex=True)
    for ax, round_id in zip(axes, round_order):
        group = models[models["round_id"] == round_id].sort_values(
            ["architecture", "regime_index"], ascending=[False, True]
        )
        y = np.arange(len(group))
        for position, row in enumerate(group.itertuples(index=False)):
            values = [row.blue_house_mean_signed_error_g, row.goodfarms_mean_signed_error_g]
            ax.plot(values, [position, position], color="#B8C0C7", linewidth=1.5, zorder=1)
            for source, value in zip(("blue_house", "goodfarms"), values):
                ax.scatter(
                    value,
                    position,
                    color=SOURCE_COLORS[source],
                    s=65,
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=2,
                )
        labels = [
            f"{'ConvNeXt' if row.architecture == 'convnext_tiny' else 'DINOv2'} R{int(row.regime_index) + 1}"
            for row in group.itertuples(index=False)
        ]
        ax.set_yticks(y, labels)
        ax.axvline(0, color="#222222", linestyle="--", linewidth=1.2)
        ax.set_title(group["round_label"].iloc[0], fontweight="bold")
        ax.grid(axis="x", color="#D7DDE1", linewidth=0.8, alpha=0.75)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xlabel("Mean signed error (g): positive = overprediction")
    fig.suptitle(
        "Corpus-Specific Signed Error on the 13-Berry Holdout",
        x=0.04,
        y=0.985,
        ha="left",
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.945,
        "Blue House n=11; GoodFarms n=2. GoodFarms estimates are exploratory because the subgroup is very small.",
        color="#52606A",
        fontsize=11,
        ha="left",
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markeredgecolor="white",
            markersize=8,
            label=f"{SOURCE_LABELS[source]} (n={'11' if source == 'blue_house' else '2'})",
        )
        for source, color in SOURCE_COLORS.items()
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.98), frameon=False)
    fig.tight_layout(rect=(0.02, 0.03, 0.98, 0.91))
    fig.savefig(path, dpi=220, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot_mae_and_correlation(
    models: pd.DataFrame,
    constant_mae: float,
    path: Path,
) -> None:
    ordered_parts = []
    block_boundaries: list[tuple[int, int, str]] = []
    cursor = 0
    for round_id, (round_label, _) in ROUNDS.items():
        for architecture in ARCHITECTURES:
            part = models[
                (models["round_id"] == round_id)
                & (models["architecture"] == architecture)
            ].sort_values("regime_index")
            if part.empty:
                continue
            part = part.copy()
            part["x_position"] = np.arange(cursor, cursor + len(part))
            ordered_parts.append(part)
            block_boundaries.append((cursor, cursor + len(part) - 1, round_label))
            cursor += len(part) + 1
    plot_data = pd.concat(ordered_parts, ignore_index=True)

    fig, axes = plt.subplots(2, 1, figsize=(19, 9.5), sharex=True)
    metric_specs = [
        ("holdout_mae_g", "Holdout MAE (g)", constant_mae, "Oracle constant-median MAE"),
        ("prediction_target_pearson_r", "Prediction–target Pearson r", 0.0, "Zero correlation"),
    ]
    for ax, (metric, ylabel, reference, reference_label) in zip(axes, metric_specs):
        for (round_id, architecture), group in plot_data.groupby(
            ["round_id", "architecture"], sort=False
        ):
            style = ARCHITECTURES[architecture]
            ax.plot(
                group["x_position"],
                group[metric],
                color=ROUND_COLORS[round_id],
                marker=style["marker"],
                linestyle="-" if architecture == "convnext_tiny" else "--",
                linewidth=2.0,
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=0.7,
                alpha=0.95,
            )
        ax.axhline(
            reference,
            color="#333333",
            linestyle=":",
            linewidth=1.5,
            label=f"{reference_label}: {reference:.2f}" if metric != "prediction_target_pearson_r" else reference_label,
        )
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#D7DDE1", linewidth=0.8, alpha=0.75)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper right", fontsize=9)
        for start, end, _ in block_boundaries[:-1]:
            ax.axvline(end + 0.5, color="#C7CDD2", linewidth=0.7, alpha=0.65)
    axes[1].set_ylim(-0.1, 1.0)

    labels = [
        f"{'C' if row.architecture == 'convnext_tiny' else 'D'}-R{int(row.regime_index) + 1}"
        for row in plot_data.itertuples(index=False)
    ]
    axes[1].set_xticks(plot_data["x_position"], labels, rotation=55, ha="right")
    axes[1].set_xlabel("Trial (C = ConvNeXt-Tiny, D = DINOv2 ViT-S/14)")

    for start, end, label in block_boundaries:
        center = (start + end) / 2
        axes[0].text(
            center,
            1.03,
            label,
            transform=axes[0].get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9,
            color="#52606A",
        )

    round_handles = [
        Line2D([0], [0], color=color, linewidth=3, label=ROUNDS[round_id][0])
        for round_id, color in ROUND_COLORS.items()
    ]
    architecture_handles = [
        Line2D(
            [0],
            [0],
            color="#333333",
            marker=style["marker"],
            linestyle="-" if architecture == "convnext_tiny" else "--",
            linewidth=2,
            markersize=7,
            label=style["label"],
        )
        for architecture, style in ARCHITECTURES.items()
    ]
    fig.suptitle(
        "Holdout Performance and Correlation Across All Trials",
        x=0.055,
        y=0.985,
        ha="left",
        fontsize=21,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.935,
        "Both metrics use the same 13 ground-truth berries; lower MAE and higher correlation are better",
        ha="left",
        fontsize=11,
        color="#52606A",
    )
    first_legend = fig.legend(
        handles=round_handles,
        title="Experiment round (color)",
        loc="upper right",
        bbox_to_anchor=(0.985, 0.975),
        frameon=False,
    )
    fig.add_artist(first_legend)
    fig.legend(
        handles=architecture_handles,
        title="Architecture (marker/line)",
        loc="upper right",
        bbox_to_anchor=(0.985, 0.850),
        frameon=False,
    )
    fig.tight_layout(rect=(0.035, 0.035, 0.86, 0.885))
    fig.savefig(path, dpi=220, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def write_report(
    actuals: pd.DataFrame,
    models: pd.DataFrame,
    baselines: pd.DataFrame,
    path: Path,
) -> None:
    overall = actuals[actuals["source_bucket"] == "all"].iloc[0]
    lines = [
        "# Cross-Round Prediction-Collapse Diagnostic",
        "",
        f"The 13 ground-truth holdout weights have mean {overall.actual_mean_g:.3f} g and sample standard deviation {overall.actual_std_g:.3f} g.",
        "Prediction standard deviation is the primary regression-to-the-mean diagnostic. Pearson correlation is included because prediction spread alone does not establish that models rank berries correctly.",
        "Corpus-specific signed error is exploratory: the holdout contains 11 Blue House berries but only 2 GoodFarms berries.",
        "",
        "## Constant-prediction baselines",
        "",
        "These are optimistic diagnostic baselines because they use the holdout's own mean or median.",
        "",
        "| Baseline | Constant prediction (g) | Holdout MAE (g) | Blue House signed error (g) | GoodFarms signed error (g) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in baselines.itertuples(index=False):
        lines.append(
            f"| {row.baseline} | {row.constant_prediction_g:.3f} | {row.mae_g:.3f} | "
            f"{row.blue_house_mean_signed_error_g:+.3f} | "
            f"{row.goodfarms_mean_signed_error_g:+.3f} |"
        )
    lines.extend(
        [
            "",
            "## Model diagnostics",
            "",
        "| Round | Architecture | Regime | Epoch | Pred. SD (g) | SD / actual SD | Pearson r | Holdout MAE (g) | Blue House signed error (g) | GoodFarms signed error (g) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in models.itertuples(index=False):
        lines.append(
            f"| {row.round_label} | {ARCHITECTURES[row.architecture]['label']} | "
            f"R{int(row.regime_index) + 1} | {int(row.selected_epoch)} | "
            f"{row.prediction_std_g:.3f} | {row.prediction_to_actual_std_ratio:.3f} | "
            f"{row.prediction_target_pearson_r:+.3f} | {row.holdout_mae_g:.3f} | "
            f"{row.blue_house_mean_signed_error_g:+.3f} | "
            f"{row.goodfarms_mean_signed_error_g:+.3f} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    data = read_rounds()
    actuals = summarize_actuals(data)
    actual_std = float(
        actuals.loc[actuals["source_bucket"] == "all", "actual_std_g"].iloc[0]
    )
    models = summarize_models(data, actual_std)
    baselines = summarize_constant_baselines(data)
    actuals.to_csv(output_root / "holdout_actual_distribution.csv", index=False)
    models.to_csv(output_root / "cross_round_model_diagnostics.csv", index=False)
    baselines.to_csv(output_root / "constant_prediction_baselines.csv", index=False)
    plot_prediction_spread(
        models, actual_std, output_root / "prediction_spread_by_round.png"
    )
    plot_corpus_bias(models, output_root / "corpus_signed_error_by_round.png")
    plot_mae_and_correlation(
        models,
        float(
            baselines.loc[baselines["baseline"] == "holdout_median", "mae_g"].iloc[0]
        ),
        output_root / "all_trials_mae_correlation.png",
    )
    write_report(
        actuals,
        models,
        baselines,
        output_root / "PREDICTION_COLLAPSE_DIAGNOSTIC.md",
    )
    print(output_root / "prediction_spread_by_round.png")
    print(output_root / "corpus_signed_error_by_round.png")
    print(output_root / "cross_round_model_diagnostics.csv")
    print(output_root / "all_trials_mae_correlation.png")


if __name__ == "__main__":
    main()
