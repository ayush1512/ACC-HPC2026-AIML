"""Gaussian Naive Bayes (Continuous Features on Wine) — Train, Export & Examples."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_training.datasets import load_wine_split
from model_training.model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "gaussian_nb"


def train_and_export(export_dir: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    data = load_wine_split()
    model = Pipeline([("scaler", StandardScaler()), ("gnb", GaussianNB())])
    model.fit(data["X_train"], data["y_train"])

    acc = accuracy_score(data["y_test"], model.predict(data["X_test"]))
    feats = data["feature_names"]
    examples = []
    for cls_idx, cls_name in enumerate(data["class_names"]):
        idx = int(np.where(data["y_test"] == cls_idx)[0][0])
        examples.append({
            "name": f"Example {cls_idx + 1}: Cultivar {cls_name}",
            "note": f"Chemical profile of held-out Wine '{cls_name}'.",
            "input": {"features": {k: round(float(v), 4) for k, v in zip(feats, data["X_test"][idx])}},
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="Gaussian Naive Bayes",
        category="supervised",
        task_type="classification",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=feats,
        class_names=data["class_names"],
        examples=examples,
        metrics={"test_accuracy": round(float(acc), 4)},
        export_root=export_dir,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
