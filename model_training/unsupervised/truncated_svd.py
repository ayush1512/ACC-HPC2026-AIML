"""Truncated SVD (Unsupervised Dimensionality Reduction on 64D Digits) training and export."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..datasets import SEED, load_digits_split
from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "truncated_svd"


def _row_to_features(row: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    return {name: round(float(val), 4) for name, val in zip(feature_names, row)}


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Fit StandardScaler + TruncatedSVD(8 components) on 64D handwritten digits and export."""
    data = load_digits_split()
    X_train, X_test = data["X_train"], data["X_test"]
    feature_names = data["feature_names"]

    n_components = 8
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svd", TruncatedSVD(n_components=n_components, random_state=SEED)),
    ])
    pipeline.fit(X_train)

    svd_step = pipeline.named_steps["svd"]
    var_sum = float(np.sum(svd_step.explained_variance_ratio_))

    examples = []
    for i in range(3):
        row = X_test[i]
        proj = pipeline.transform(row.reshape(1, -1))[0]
        examples.append({
            "name": f"Example {i + 1}: 64px digit '{data['class_names'][int(data['y_test'][i])]}' -> 8D SVD",
            "note": "Projects 64 pixel intensities onto 8 truncated singular vectors.",
            "input": {"features": _row_to_features(row, feature_names)},
            "expected_output": {
                "n_components": n_components,
                "embedding": [round(float(v), 5) for v in proj],
            },
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=pipeline,
        algorithm="Truncated Singular Value Decomposition (TruncatedSVD, 8 Components)",
        category="unsupervised",
        task_type="dimensionality_reduction",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=feature_names,
        examples=examples,
        metrics={
            "n_components": n_components,
            "explained_variance_sum": round(var_sum, 4),
            "input_dim": len(feature_names),
        },
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
