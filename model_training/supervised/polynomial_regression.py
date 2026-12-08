"""Polynomial Regression (Degree-2 Features + Ridge/OLS on Diabetes) — Train, Export & Examples."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from model_training.datasets import load_diabetes_data
from model_training.model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "polynomial_regression"


def train_and_export(export_dir: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    data = load_diabetes_data(single_feature=False)
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("reg", Ridge(alpha=50.0)),
    ])
    model.fit(data["X_train"], data["y_train"])

    preds = model.predict(data["X_test"])
    metrics = {
        "r2": round(float(r2_score(data["y_test"], preds)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(data["y_test"], preds))), 4),
    }

    feats = data["feature_names"]
    examples = [
        {
            "name": "Example 1: Sample Test Patient A",
            "note": "Non-linear quadratic + interaction feature expansion.",
            "input": {"features": {k: round(float(v), 5) for k, v in zip(feats, data["X_test"][0])}},
        },
        {
            "name": "Example 2: Sample Test Patient B",
            "note": "Second Diabetes held-out sample.",
            "input": {"features": {k: round(float(v), 5) for k, v in zip(feats, data["X_test"][5])}},
        },
    ]

    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="Polynomial Regression (Degree=2 + Ridge)",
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
