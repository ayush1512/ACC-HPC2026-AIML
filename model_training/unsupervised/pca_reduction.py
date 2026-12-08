"""Principal Component Analysis (Unsupervised Dimensionality Reduction) training and export."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..datasets import SEED, load_iris_split
from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "pca_reduction"


def _row_to_features(row: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    return {name: round(float(val), 4) for name, val in zip(feature_names, row)}


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Fit StandardScaler + PCA(n_components=2) on Iris features and export bundle."""
    data = load_iris_split()
    X_train, X_test = data["X_train"], data["X_test"]
    feature_names = data["feature_names"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=2, random_state=SEED)),
    ])
    pipeline.fit(X_train)

    pca_step = pipeline.named_steps["pca"]
    explained = [round(float(r), 4) for r in pca_step.explained_variance_ratio_]

    examples = []
    for i in range(3):
        row = X_test[i]
        proj = pipeline.transform(row.reshape(1, -1))[0]
        examples.append({
            "name": f"Example {i + 1}: Iris 4D -> 2D PCA projection",
            "note": f"True species: {data['class_names'][int(data['y_test'][i])]}",
            "input": {"features": _row_to_features(row, feature_names)},
            "expected_output": {
                "n_components": 2,
                "embedding": [round(float(v), 5) for v in proj],
            },
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=pipeline,
        algorithm="Principal Component Analysis (PCA, 2 Components)",
        category="unsupervised",
        task_type="dimensionality_reduction",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=feature_names,
        examples=examples,
        metrics={
            "n_components": 2,
            "explained_variance_ratio": explained,
            "explained_variance_sum": round(float(sum(pca_step.explained_variance_ratio_)), 4),
        },
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
