"""K-Means Clustering (Unsupervised) training, evaluation, and standardized export."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..datasets import SEED, load_iris_split
from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "kmeans_clustering"


def _row_to_features(row: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    return {name: round(float(val), 4) for name, val in zip(feature_names, row)}


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train StandardScaler + KMeans (k=3) on Iris measurements and export deployment bundle."""
    data = load_iris_split()
    X_all = data["X_all"]
    feature_names = data["feature_names"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=3, n_init=10, random_state=SEED)),
    ])
    labels = pipeline.fit_predict(X_all)

    X_scaled = pipeline.named_steps["scaler"].transform(X_all)
    sil = float(silhouette_score(X_scaled, labels))
    inertia = float(pipeline.named_steps["kmeans"].inertia_)

    sample_indices = [0, 50, 100]
    examples = []
    for i, idx in enumerate(sample_indices, start=1):
        row = X_all[idx]
        cid = int(pipeline.predict(row.reshape(1, -1))[0])
        examples.append({
            "name": f"Example {i}: Iris cluster prototype ({data['class_names'][int(data['y_all'][idx])]})",
            "note": "K-Means assigns cluster ID by nearest scaled Euclidean centroid.",
            "input": {"features": _row_to_features(row, feature_names)},
            "expected_output": {"cluster_id": cid, "is_noise": False},
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=pipeline,
        algorithm="K-Means Clustering (k=3, Ward initialization)",
        category="unsupervised",
        task_type="clustering",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=feature_names,
        examples=examples,
        metrics={"silhouette_score": round(sil, 4), "inertia": round(inertia, 4), "n_clusters": 3},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
