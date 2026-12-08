"""CatBoost Classifier (Native Categorical + Numeric Churn Features) with DataFrame Adapter."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score

from ..datasets import SEED, load_customer_churn_categorical
from ..model_template import (
    CatBoostDataFrameAdapter,
    DEFAULT_EXPORT_ROOT,
    export_model_bundle,
    run_standard_script_cli,
)

MODEL_ID = "catboost_categorical"


def _series_to_features(row: pd.Series, feature_names: list[str], cat_set: set[str]) -> dict:
    out = {}
    for col in feature_names:
        out[col] = str(row[col]) if col in cat_set else round(float(row[col]), 4)
    return out


def _build_examples(adapter, X_test: pd.DataFrame, y_test: np.ndarray, feature_names, cat_features, class_names) -> list[dict]:
    cat_set = set(cat_features)
    ret_idx = int(np.where(y_test == 0)[0][0])
    churn_idx = int(np.where(y_test == 1)[0][0])
    alt_idx = int(np.where(y_test == 0)[0][1])
    examples = []
    for i, idx in enumerate([churn_idx, ret_idx, alt_idx], start=1):
        feats = _series_to_features(X_test.iloc[idx], feature_names, cat_set)
        probs = adapter.predict_proba([feats])[0]
        pred_idx = int(np.argmax(probs))
        examples.append({
            "name": f"Example {i}: Customer profile (true={class_names[int(y_test[idx])]})",
            "note": "Passes raw categorical strings directly to CatBoost via CatBoostDataFrameAdapter (no manual one-hot encoding).",
            "input": {"features": feats},
            "expected_output": {
                "prediction": pred_idx,
                "label": class_names[pred_idx],
                "confidence": round(float(probs[pred_idx]), 4),
            },
        })
    return examples


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train CatBoostClassifier with ordered target statistics on native string categoricals and export."""
    data = load_customer_churn_categorical()
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    feature_names = data["feature_names"]
    cat_features = data["cat_features"]
    class_names = data["class_names"]

    cb_model = CatBoostClassifier(
        iterations=150,
        learning_rate=0.08,
        depth=4,
        cat_features=cat_features,
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=1,
    )
    cb_model.fit(X_train, y_train)
    preds = cb_model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds))

    adapter = CatBoostDataFrameAdapter(
        model=cb_model,
        feature_names=feature_names,
        cat_features=cat_features,
    )

    return export_model_bundle(
        model_id=MODEL_ID,
        model=adapter,
        algorithm="CatBoost Classifier (Native Ordered Target Statistics for Categoricals)",
        category="ensemble",
        task_type="classification",
        framework="catboost",
        input_kind="tabular",
        feature_names=feature_names,
        cat_features=cat_features,
        class_names=class_names,
        examples=_build_examples(adapter, X_test, y_test, feature_names, cat_features, class_names),
        metrics={"accuracy": round(acc, 4), "f1_score": round(f1, 4), "iterations": 150},
        export_root=export_root,
        extra_native_exports={"catboost_cbm": cb_model},
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
