"""Decision Tree Classifier (Shannon Entropy on Iris) — Train, Export & Examples."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from model_training.datasets import load_iris_split
from model_training.model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "decision_tree_entropy"


def train_and_export(export_dir: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    data = load_iris_split()
    model = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)
    model.fit(data["X_train"], data["y_train"])

    acc = accuracy_score(data["y_test"], model.predict(data["X_test"]))
    feats = data["feature_names"]
    examples = []
    for cls_idx, cls_name in enumerate(data["class_names"]):
        idx = int(np.where(data["y_test"] == cls_idx)[0][0])
        examples.append({
            "name": f"Example {cls_idx + 1}: Iris {cls_name.title()}",
            "note": f"Held-out test flower belonging to class '{cls_name}'.",
            "input": {"features": {k: round(float(v), 3) for k, v in zip(feats, data["X_test"][idx])}},
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="Decision Tree Classifier (Information Gain / Entropy)",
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
