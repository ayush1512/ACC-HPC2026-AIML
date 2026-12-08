"""Agglomerative Hierarchical Clustering (Unsupervised) with NearestCentroid out-of-sample adapter."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ..datasets import load_iris_split
from ..model_template import (
    DEFAULT_EXPORT_ROOT,
    NearestCentroidAdapter,
    export_model_bundle,
    run_standard_script_cli,
)

MODEL_ID = "hierarchical_clustering"


def _row_to_features(row: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    return {name: round(float(val), 4) for name, val in zip(feature_names, row)}


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Cluster Iris via Ward AgglomerativeClustering, wrap cluster centroids for reuse, and export."""
    data = load_iris_split()
    X_all = data["X_all"]
    feature_names = data["feature_names"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    agg = AgglomerativeClustering(n_clusters=3, linkage="ward")
    labels = agg.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels))

    centroids = np.vstack([X_scaled[labels == c].mean(axis=0) for c in sorted(set(labels))])
    adapter = NearestCentroidAdapter(scaler=scaler, centroids=centroids)

    examples = []
    for i, idx in enumerate([0, 52, 105], start=1):
        row = X_all[idx]
        cid = int(adapter.predict(row.reshape(1, -1))[0])
        examples.append({
            "name": f"Example {i}: Ward hierarchy centroid match ({data['class_names'][int(data['y_all'][idx])]})",
            "note": "Uses NearestCentroidAdapter derived from Ward agglomerative clusters for out-of-sample scoring.",
            "input": {"features": _row_to_features(row, feature_names)},
            "expected_output": {"cluster_id": cid, "is_noise": False},
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=adapter,
        algorithm="Agglomerative Hierarchical Clustering (Ward Linkage + NearestCentroidAdapter)",
        category="unsupervised",
        task_type="clustering",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=feature_names,
        examples=examples,
        metrics={"silhouette_score": round(sil, 4), "n_clusters": 3, "linkage": "ward"},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
