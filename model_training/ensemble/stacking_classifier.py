"""Stacking Classifier (Heterogeneous Meta-Learner Ensemble) training and standardized export."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..datasets import SEED, load_breast_cancer_split
from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "stacking_classifier"


def _row_to_features(row: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    return {name: round(float(val), 4) for name, val in zip(feature_names, row)}


def _build_examples(model, X_test, y_test, feature_names, class_names) -> list[dict]:
    mal_idx = int(np.where(y_test == 0)[0][0])
    ben_idx = int(np.where(y_test == 1)[0][0])
    alt_idx = int(np.where(y_test == 1)[0][2])
    examples = []
    for i, idx in enumerate([mal_idx, ben_idx, alt_idx], start=1):
        row = X_test[idx]
        probs = model.predict_proba(row.reshape(1, -1))[0]
        pred_idx = int(np.argmax(probs))
        examples.append({
            "name": f"Example {i}: Tumor sample (true={class_names[int(y_test[idx])]})",
            "note": "Combines out-of-fold probabilities from LogisticRegression, RandomForest, and DecisionTree.",
            "input": {"features": _row_to_features(row, feature_names)},
            "expected_output": {
                "prediction": pred_idx,
                "label": class_names[pred_idx],
                "confidence": round(float(probs[pred_idx]), 4),
            },
        })
    return examples


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train StackingClassifier (LR + RF + DT -> LogisticRegression meta-learner) and export."""
    data = load_breast_cancer_split()
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    base_estimators = [
        ("lr", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])),
        ("rf", RandomForestClassifier(n_estimators=60, max_depth=7, random_state=SEED, n_jobs=1)),
        ("dt", DecisionTreeClassifier(max_depth=5, random_state=SEED)),
    ]
    model = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
        cv=5,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds))

    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="Stacking Ensemble (LR + RF + DT -> LogisticRegression Meta-Learner)",
        category="ensemble",
        task_type="classification",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=data["feature_names"],
        class_names=data["class_names"],
        examples=_build_examples(model, X_test, y_test, data["feature_names"], data["class_names"]),
        metrics={"accuracy": round(acc, 4), "f1_score": round(f1, 4), "cv_folds": 5},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
