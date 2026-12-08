"""Simple Linear Regression (Single BMI Feature on Diabetes) — Train, Export & Examples."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from model_training.datasets import load_diabetes_data
from model_training.model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "simple_linear_regression"


def train_and_export(export_dir: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    data = load_diabetes_data(single_feature=True)
    model = LinearRegression()
    model.fit(data["X_train"], data["y_train"])

    preds = model.predict(data["X_test"])
    metrics = {
        "r2": round(float(r2_score(data["y_test"], preds)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(data["y_test"], preds))), 4),
    }

    low_idx = int(np.argmin(data["X_test"][:, 0]))
    high_idx = int(np.argmax(data["X_test"][:, 0]))
    examples = [
        {
            "name": "Example 1: Low-BMI Patient",
            "note": "Lower normalized BMI predicts lower disease progression score.",
            "input": {"features": {"bmi": round(float(data["X_test"][low_idx, 0]), 5)}},
        },
        {
            "name": "Example 2: High-BMI Patient",
            "note": "Higher normalized BMI predicts elevated disease progression score.",
            "input": {"features": {"bmi": round(float(data["X_test"][high_idx, 0]), 5)}},
        },
    ]

    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="Simple Linear Regression (OLS)",
        category="supervised",
        task_type="regression",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=data["feature_names"],
        target_name=data["target_name"],
        examples=examples,
        metrics=metrics,
        export_root=export_dir,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
