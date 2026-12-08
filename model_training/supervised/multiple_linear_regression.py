"""Multiple Linear Regression (All 10 Features on Diabetes) — Train, Export & Examples."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_training.datasets import load_diabetes_data
from model_training.model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "multiple_linear_regression"


def train_and_export(export_dir: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    data = load_diabetes_data(single_feature=False)
    model = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    model.fit(data["X_train"], data["y_train"])

    preds = model.predict(data["X_test"])
    metrics = {
        "r2": round(float(r2_score(data["y_test"], preds)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(data["y_test"], preds))), 4),
    }

    feats = data["feature_names"]
    low_i = int(np.argmin(data["y_test"]))
    high_i = int(np.argmax(data["y_test"]))
    examples = [
        {
            "name": "Example 1: Low-Risk Patient Profile",
            "note": "Test patient with lowest ground-truth progression.",
            "input": {"features": {k: round(float(v), 5) for k, v in zip(feats, data["X_test"][low_i])}},
        },
        {
            "name": "Example 2: High-Risk Patient Profile",
            "note": "Test patient with highest ground-truth progression.",
            "input": {"features": {k: round(float(v), 5) for k, v in zip(feats, data["X_test"][high_i])}},
        },
    ]

    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="Multiple Linear Regression (StandardScaler + OLS)",
        category="supervised",
        task_type="regression",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=feats,
        target_name=data["target_name"],
        examples=examples,
        metrics=metrics,
        export_root=export_dir,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
