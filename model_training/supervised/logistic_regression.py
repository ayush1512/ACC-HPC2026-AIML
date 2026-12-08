"""Logistic Regression (Binary Classifier on Breast Cancer) — Train, Export & Examples."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_training.datasets import load_breast_cancer_split
from model_training.model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "logistic_regression"


def train_and_export(export_dir: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    data = load_breast_cancer_split()
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    model.fit(data["X_train"], data["y_train"])

    preds = model.predict(data["X_test"])
    probs = model.predict_proba(data["X_test"])[:, 1]
    metrics = {
        "test_accuracy": round(float(accuracy_score(data["y_test"], preds)), 4),
        "roc_auc": round(float(roc_auc_score(data["y_test"], probs)), 4),
    }

    feats = data["feature_names"]
    benign_idx = int(np.where(data["y_test"] == 1)[0][0])
    malig_idx = int(np.where(data["y_test"] == 0)[0][0])
    examples = [
        {
            "name": "Example 1: Benign Sample",
            "note": "Real held-out benign tumor sample.",
            "input": {"features": {k: round(float(v), 5) for k, v in zip(feats, data["X_test"][benign_idx])}},
        },
        {
            "name": "Example 2: Malignant Sample",
            "note": "Real held-out malignant tumor sample.",
            "input": {"features": {k: round(float(v), 5) for k, v in zip(feats, data["X_test"][malig_idx])}},
        },
    ]

    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="Logistic Regression (StandardScaler + LBFGS)",
        category="supervised",
        task_type="classification",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=feats,
        class_names=data["class_names"],
        examples=examples,
        metrics=metrics,
        export_root=export_dir,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
