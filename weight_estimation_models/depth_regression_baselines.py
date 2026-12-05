"""Classical depth/weight regression baselines for comparison.

These models need labels. They are useful if you later collect reference
measurements such as known distance-to-row, known furrow width, or weighed
sample strawberries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR, SVR


DEFAULT_FEATURES = [
    "x1",
    "y1",
    "x2",
    "y2",
    "width_px",
    "height_px",
    "relative_area_px2",
    "relative_volume_index",
    "confidence",
]


def build_model(name: str) -> Pipeline:
    numeric_preprocess = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    models = {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "linear_svr": LinearSVR(C=1.0, max_iter=20_000),
        "svr_rbf": SVR(kernel="rbf", C=10.0),
    }
    if name not in models:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline(
        steps=[
            ("preprocess", ColumnTransformer([("numeric", numeric_preprocess, DEFAULT_FEATURES)])),
            ("model", models[name]),
        ]
    )


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate regression baselines for depth or weight.")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--target", required=True, help="Target column, such as depth_m or measured_weight_g.")
    parser.add_argument("--model", default="linear_svr", choices=["linear_regression", "ridge", "linear_svr", "svr_rbf"])
    parser.add_argument("--output-model", default="runs/weight_estimation/regression_baselines/model.joblib")
    parser.add_argument("--metrics-json", default="runs/weight_estimation/regression_baselines/metrics.json")
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)

    missing_features = [feature for feature in DEFAULT_FEATURES if feature not in train_df.columns]
    if missing_features:
        raise SystemExit(f"Training CSV is missing features: {missing_features}")
    if args.target not in train_df.columns or args.target not in test_df.columns:
        raise SystemExit(f"Target column {args.target!r} must exist in both train and test CSVs.")

    train_df = train_df.dropna(subset=[args.target])
    test_df = test_df.dropna(subset=[args.target])
    model = build_model(args.model)
    model.fit(train_df[DEFAULT_FEATURES], train_df[args.target])
    predictions = model.predict(test_df[DEFAULT_FEATURES])
    metrics = evaluate(test_df[args.target], predictions)

    output_model = Path(args.output_model)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_model)

    metrics_path = Path(args.metrics_json)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {output_model}")


if __name__ == "__main__":
    main()

