"""Create reproducible diagnostics for deterministic slice calibration results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = PROJECT_ROOT / "reports/deterministic_slice_calibration_oct21_full_recompute"
DEFAULT_MEASUREMENTS = (
    PROJECT_ROOT
    / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13"
    / "recorded_weight_volume_matches/physical_berry_measurements.csv"
)
AGGREGATIONS = ("mean", "median", "confidence_weighted_mean")


def aggregate_berry_coefficients(rows: pd.DataFrame, method: str) -> pd.Series:
    grouped = rows.groupby("physical_berry_id", sort=True)
    if method == "mean":
        return grouped["unit_alpha_volume_cm3"].mean()
    if method == "median":
        return grouped["unit_alpha_volume_cm3"].median()
    if method == "confidence_weighted_mean":
        return grouped.apply(
            lambda frame: np.average(
                frame["unit_alpha_volume_cm3"], weights=frame["confidence"]
            ),
            include_groups=False,
        )
    raise ValueError(method)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    sorted_values = values[order]
    cumulative = np.cumsum(weights[order])
    index = int(np.searchsorted(cumulative, 0.5 * weights.sum(), side="left"))
    return float(sorted_values[index])


def mape_scale(coefficient: np.ndarray, truth: np.ndarray) -> float:
    ratios = truth / coefficient
    weights = coefficient / truth
    return weighted_median(ratios, weights)


def correlation(x: np.ndarray, y: np.ndarray, method: str) -> float:
    return float(pd.Series(x).corr(pd.Series(y), method=method))


def structural_analysis(geometry: pd.DataFrame, measurements: pd.DataFrame) -> pd.DataFrame:
    measurements = measurements.set_index("physical_berry_id")
    output = []
    for (slice_width, depth_statistic), rows in geometry.groupby(
        ["slice_width_px", "depth_statistic"], sort=True
    ):
        for aggregation in AGGREGATIONS:
            coefficient = aggregate_berry_coefficients(rows, aggregation)
            volume_truth = measurements["recorded_volume_ml"].dropna()
            volume_coefficient = coefficient.reindex(volume_truth.index).to_numpy()
            volume_values = volume_truth.to_numpy()
            weight_truth = measurements["recorded_weight_g"]
            weight_coefficient = coefficient.reindex(weight_truth.index).to_numpy()
            weight_values = weight_truth.to_numpy()

            alpha = mape_scale(volume_coefficient, volume_values)
            beta = mape_scale(weight_coefficient, weight_values)
            volume_prediction = alpha * volume_coefficient
            weight_prediction = beta * weight_coefficient
            volume_mape = float(np.mean(np.abs(volume_prediction - volume_values) / volume_values))
            weight_mape = float(np.mean(np.abs(weight_prediction - weight_values) / weight_values))
            output.append(
                {
                    "slice_width_px": slice_width,
                    "depth_statistic": depth_statistic,
                    "track_aggregation": aggregation,
                    "unbounded_mape_optimal_alpha": alpha,
                    "unbounded_mape_optimal_weight_scale": beta,
                    "unbounded_implied_density_g_per_ml": beta / alpha,
                    "unbounded_volume_mape": volume_mape,
                    "unbounded_weight_mape": weight_mape,
                    "unbounded_combined_equal_weight_mape": 0.5
                    * (volume_mape + weight_mape),
                    "volume_pearson": correlation(
                        volume_coefficient, volume_values, "pearson"
                    ),
                    "volume_spearman": correlation(
                        volume_coefficient, volume_values, "spearman"
                    ),
                    "weight_pearson": correlation(
                        weight_coefficient, weight_values, "pearson"
                    ),
                    "weight_spearman": correlation(
                        weight_coefficient, weight_values, "spearman"
                    ),
                }
            )
    return pd.DataFrame(output).sort_values("unbounded_combined_equal_weight_mape")


def per_berry_diagnostics(
    geometry: pd.DataFrame,
    measurements: pd.DataFrame,
    best_candidate: pd.Series,
) -> pd.DataFrame:
    matching = geometry[
        (geometry["slice_width_px"] == best_candidate["slice_width_px"])
        & (geometry["depth_statistic"] == best_candidate["depth_statistic"])
    ]
    coefficient = aggregate_berry_coefficients(
        matching, str(best_candidate["track_aggregation"])
    )
    frame_summary = matching.groupby("physical_berry_id").agg(
        observation_count=("unit_alpha_volume_cm3", "size"),
        track_fragment_count_observed=("track_id", "nunique"),
        coefficient_frame_mean=("unit_alpha_volume_cm3", "mean"),
        coefficient_frame_median=("unit_alpha_volume_cm3", "median"),
        coefficient_frame_std=("unit_alpha_volume_cm3", "std"),
        coefficient_frame_min=("unit_alpha_volume_cm3", "min"),
        coefficient_frame_max=("unit_alpha_volume_cm3", "max"),
        mean_detector_confidence=("confidence", "mean"),
        mean_major_axis_px=("major_axis_length_px", "mean"),
        mean_visible_width_px=("maximum_visible_width_px", "mean"),
    )
    output = measurements.set_index("physical_berry_id").join(frame_summary)
    output["selected_unit_alpha_volume_cm3"] = coefficient
    alpha = float(best_candidate["hidden_thickness_ratio_alpha"])
    density = float(best_candidate["density_g_per_cm3"])
    output["sampled_best_predicted_volume_ml"] = coefficient * alpha
    output["sampled_best_volume_error_ml"] = (
        output["sampled_best_predicted_volume_ml"] - output["recorded_volume_ml"]
    )
    output["sampled_best_volume_percent_error"] = (
        100.0 * output["sampled_best_volume_error_ml"] / output["recorded_volume_ml"]
    )
    output["sampled_best_predicted_weight_g"] = (
        output["sampled_best_predicted_volume_ml"] * density
    )
    output["sampled_best_weight_error_g"] = (
        output["sampled_best_predicted_weight_g"] - output["recorded_weight_g"]
    )
    output["sampled_best_weight_percent_error"] = (
        100.0 * output["sampled_best_weight_error_g"] / output["recorded_weight_g"]
    )
    return output.reset_index()


def factor_analysis(candidates: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for factor in ("slice_width_px", "depth_statistic", "track_aggregation"):
        summary = (
            candidates.groupby(factor)["combined_equal_weight_mape_loss"]
            .agg(["min", "mean", "median"])
            .reset_index()
            .rename(columns={factor: "factor_value"})
        )
        summary.insert(0, "factor", factor)
        frames.append(summary)
    return pd.concat(frames, ignore_index=True)


def create_figure(per_berry: pd.DataFrame, factors: pd.DataFrame, output: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    volume = per_berry.dropna(subset=["recorded_volume_ml"])
    axes[0, 0].scatter(
        volume["recorded_volume_ml"], volume["sampled_best_predicted_volume_ml"], s=55
    )
    axes[0, 0].plot([15, 35], [15, 35], linestyle="--", color="black", linewidth=1)
    axes[0, 0].set(title="Volume: measured vs sampled-best prediction", xlabel="Measured mL", ylabel="Predicted mL", xlim=(15, 35), ylim=(0, 35))

    axes[0, 1].scatter(
        per_berry["recorded_weight_g"], per_berry["sampled_best_predicted_weight_g"], s=55
    )
    axes[0, 1].plot([15, 35], [15, 35], linestyle="--", color="black", linewidth=1)
    axes[0, 1].set(title="Weight: measured vs sampled-best prediction", xlabel="Measured g", ylabel="Predicted g", xlim=(15, 35), ylim=(0, 35))

    labels = [f"{row.video_id[-3:]}-B{index + 1:02d}" for index, row in per_berry.iterrows()]
    x = np.arange(len(per_berry))
    axes[1, 0].bar(x - 0.2, per_berry["recorded_weight_g"], width=0.4, label="Measured")
    axes[1, 0].bar(x + 0.2, per_berry["sampled_best_predicted_weight_g"], width=0.4, label="Predicted")
    axes[1, 0].set(title="Per-berry weight comparison", ylabel="Weight (g)", xticks=x, xticklabels=labels)
    axes[1, 0].tick_params(axis="x", rotation=55)
    axes[1, 0].legend()

    best_factor = factors.sort_values("min")
    labels = [f"{row.factor}: {row.factor_value}" for _, row in best_factor.iterrows()]
    axes[1, 1].barh(labels, 100.0 * best_factor["min"])
    axes[1, 1].invert_yaxis()
    axes[1, 1].set(title="Best sampled loss within each factor value", xlabel="Combined MAPE (%)")

    fig.suptitle("Deterministic Slice Calibration Diagnostics", fontsize=16)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def create_all_candidate_weight_loss_figure(
    candidates: pd.DataFrame, output: Path
) -> pd.DataFrame:
    ranked = candidates.sort_values(
        ["weight_g_mape", "weight_g_mae", "candidate_id"]
    ).reset_index(drop=True)
    ranked.insert(0, "weight_loss_rank", np.arange(1, len(ranked) + 1))
    weight_mape_percent = 100.0 * ranked["weight_g_mape"]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axis = plt.subplots(figsize=(14, 8))
    axis.plot(
        ranked["weight_loss_rank"],
        weight_mape_percent,
        color="#9aa0a6",
        linewidth=1.0,
        alpha=0.65,
        zorder=1,
    )
    points = axis.scatter(
        ranked["weight_loss_rank"],
        weight_mape_percent,
        c=ranked["hidden_thickness_ratio_alpha"],
        cmap="viridis",
        s=15,
        alpha=0.8,
        linewidths=0,
        zorder=2,
    )
    best = ranked.iloc[0]
    median_loss = float(weight_mape_percent.median())
    axis.scatter(
        [1],
        [100.0 * float(best["weight_g_mape"])],
        color="#c62828",
        marker="*",
        s=190,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        label="Lowest aggregate weight MAPE",
    )
    axis.axhline(
        median_loss,
        color="#455a64",
        linestyle="--",
        linewidth=1.2,
        label=f"Median: {median_loss:.2f}%",
    )
    axis.set(
        xlabel="Candidate rank by aggregate weight loss (best to worst)",
        ylabel="Weight MAPE across all 11 ground-truth berries (%)",
        xlim=(-35, len(ranked) + 25),
    )
    axis.text(
        0.985,
        0.035,
        (
            f"Best: {100.0 * float(best['weight_g_mape']):.2f}% MAPE\n"
            f"MAE: {float(best['weight_g_mae']):.2f} g\n"
            f"RMSE: {float(best['weight_g_rmse']):.2f} g"
        ),
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#b0b0b0"},
    )
    colorbar = fig.colorbar(points, ax=axis, pad=0.015)
    colorbar.set_label("Sampled hidden-thickness ratio alpha")
    axis.legend(loc="upper left")
    fig.suptitle("All 3,600 Deterministic Calibration Candidates", fontsize=18, y=0.985)
    fig.text(
        0.5,
        0.947,
        "Each point is one complete parameter combination; lower is better",
        ha="center",
        va="center",
        fontsize=11,
        color="#4a4a4a",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return ranked


def add_weight_mse(candidates: pd.DataFrame) -> pd.DataFrame:
    output = candidates.copy()
    # Existing RMSE was calculated over all 11 measured berries, so squaring
    # it exactly recovers mean((predicted_weight - measured_weight) ** 2).
    output["weight_mse_g2"] = np.square(output["weight_g_rmse"])
    return output


def mse_scatter(
    data: pd.DataFrame,
    x_column: str,
    title: str,
    x_label: str,
    output: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axis = plt.subplots(figsize=(12, 7.5))
    axis.scatter(
        data[x_column],
        data["weight_mse_g2"],
        s=18,
        alpha=0.45,
        color="#1565c0",
        linewidths=0,
    )
    axis.set_title(title, fontsize=17, pad=14)
    axis.set_xlabel(x_label, fontsize=12)
    axis.set_ylabel("Weight MSE across 11 ground-truth berries (g²)", fontsize=12)
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def grouped_mse_scatter(
    data: pd.DataFrame,
    group_column: str,
    group_order: tuple[str, ...],
    colors: tuple[str, ...],
    title: str,
    legend_title: str,
    output: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axis = plt.subplots(figsize=(12, 7.5))
    for value, color in zip(group_order, colors):
        rows = data[data[group_column] == value]
        axis.scatter(
            rows["hidden_thickness_ratio_alpha"],
            rows["weight_mse_g2"],
            s=19,
            alpha=0.5,
            color=color,
            linewidths=0,
            label=f"{value} (n={len(rows)})",
        )
    axis.set_title(title, fontsize=17, pad=14)
    axis.set_xlabel("Hidden-thickness ratio alpha", fontsize=12)
    axis.set_ylabel("Weight MSE across 11 ground-truth berries (g²)", fontsize=12)
    axis.grid(True, alpha=0.3)
    axis.legend(title=legend_title, frameon=True)
    fig.tight_layout()
    fig.savefig(output, dpi=190, bbox_inches="tight")
    plt.close(fig)


def create_weight_mse_outputs(candidates: pd.DataFrame, results: Path) -> None:
    data = add_weight_mse(candidates)
    data.to_csv(results / "all_3600_candidates_weight_mse.csv", index=False)

    slice_summary = (
        data.groupby("slice_width_px")["weight_mse_g2"]
        .agg(candidate_count="count", average_weight_mse_g2="mean")
        .reset_index()
    )
    slice_summary.to_csv(results / "slice_width_average_weight_mse.csv", index=False)

    mse_scatter(
        data,
        "hidden_thickness_ratio_alpha",
        "Alpha vs Weight Mean Squared Error: All 3,600 Candidates",
        "Hidden-thickness ratio alpha",
        results / "weight_mse_vs_alpha_all_3600.png",
    )
    mse_scatter(
        data,
        "density_g_per_cm3",
        "Density vs Weight Mean Squared Error: All 3,600 Candidates",
        "Density (g/mL)",
        results / "weight_mse_vs_density_all_3600.png",
    )
    grouped_mse_scatter(
        data,
        "depth_statistic",
        ("mean", "median", "percentile_05", "percentile_95"),
        ("#1565c0", "#ef6c00", "#2e7d32", "#ad1457"),
        "Depth Statistic, Alpha, and Weight MSE: All 3,600 Candidates",
        "Depth statistic",
        results / "weight_mse_by_depth_statistic_all_3600.png",
    )
    grouped_mse_scatter(
        data,
        "track_aggregation",
        ("mean", "median", "confidence_weighted_mean"),
        ("#1565c0", "#ef6c00", "#6a1b9a"),
        "Track Aggregation, Alpha, and Weight MSE: All 3,600 Candidates",
        "Track aggregation",
        results / "weight_mse_by_track_aggregation_all_3600.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--measurements", type=Path, default=DEFAULT_MEASUREMENTS)
    args = parser.parse_args()

    results = args.results.resolve()
    candidates = pd.read_csv(results / "candidate_metrics_ranked.csv")
    geometry = pd.read_csv(results / "per_observation_geometry_variants.csv")
    measurements = pd.read_csv(args.measurements.resolve())
    best = candidates.sort_values("rank").iloc[0]

    structures = structural_analysis(geometry, measurements)
    per_berry = per_berry_diagnostics(geometry, measurements, best)
    factors = factor_analysis(candidates)
    structures.to_csv(results / "analysis_structural_configurations.csv", index=False)
    per_berry.to_csv(results / "analysis_per_berry_diagnostics.csv", index=False)
    factors.to_csv(results / "analysis_factor_effects.csv", index=False)
    create_figure(per_berry, factors, results / "calibration_diagnostics.png")
    create_weight_mse_outputs(candidates, results)

    volume_rows = per_berry.dropna(subset=["recorded_volume_ml"])
    summary = {
        "analysis_scope": "in_sample_calibration_diagnostics",
        "fresh_depth_pro_frame_count": int(
            geometry[["video_id", "frame_index"]].drop_duplicates().shape[0]
        ),
        "geometry_row_count": int(len(geometry)),
        "candidate_count": int(len(candidates)),
        "sampled_best_candidate": best.to_dict(),
        "sampled_best_volume_pearson": correlation(
            volume_rows["sampled_best_predicted_volume_ml"].to_numpy(),
            volume_rows["recorded_volume_ml"].to_numpy(),
            "pearson",
        ),
        "sampled_best_volume_spearman": correlation(
            volume_rows["sampled_best_predicted_volume_ml"].to_numpy(),
            volume_rows["recorded_volume_ml"].to_numpy(),
            "spearman",
        ),
        "sampled_best_weight_pearson": correlation(
            per_berry["sampled_best_predicted_weight_g"].to_numpy(),
            per_berry["recorded_weight_g"].to_numpy(),
            "pearson",
        ),
        "sampled_best_weight_spearman": correlation(
            per_berry["sampled_best_predicted_weight_g"].to_numpy(),
            per_berry["recorded_weight_g"].to_numpy(),
            "spearman",
        ),
        "best_unbounded_scale_structure": structures.iloc[0].to_dict(),
        "interpretation": (
            "No sampled candidate is suitable for pseudo-labeling. The sampled winner "
            "is near the alpha ceiling, remains strongly negatively biased, and its "
            "geometry coefficient is negatively correlated with measured size."
        ),
    }
    (results / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
