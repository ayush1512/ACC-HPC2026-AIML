"""DBSCAN Density-Based Clustering (Unsupervised) with epsilon-radius core-sample adapter."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ..datasets import load_moons_data
from ..model_template import (
    DBSCANRadiusAdapter,
    DEFAULT_EXPORT_ROOT,
    export_model_bundle,
    run_standard_script_cli,
)

MODEL_ID = "dbscan_clustering"


def _row_to_features(row: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    return {name: round(float(val), 4) for name, val in zip(feature_names, row)}


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Fit DBSCAN on make_moons, retain core samples inside DBSCANRadiusAdapter, and export."""
    data = load_moons_data()
    X = data["X"]
    y_true = data["y"]
    feature_names = data["feature_names"]

    eps = 0.3
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    dbscan = DBSCAN(eps=eps, min_samples=5)
    labels = dbscan.fit_predict(X_scaled)

    core_idx = dbscan.core_sample_indices_
    core_samples = X_scaled[core_idx]
    core_labels = labels[core_idx]
    adapter = DBSCANRadiusAdapter(scaler=scaler, core_samples=core_samples, core_labels=core_labels, eps=eps)

    non_noise = labels != -1
    unique_clusters = len(set(labels[non_noise]))
    sil = float(silhouette_score(X_scaled[non_noise], labels[non_noise])) if unique_clusters > 1 else 0.0

    moon0_idx = int(np.where(y_true == 0)[0][0])
    moon1_idx = int(np.where(y_true == 1)[0][0])
    probe_rows = [
        ("Example 1: Upper moon core region point", X[moon0_idx]),
        ("Example 2: Lower moon core region point", X[moon1_idx]),
        ("Example 3: Far sparse coordinate (expected noise)", np.array([9.0, 9.0])),
    ]
    examples = []
    for name, row in probe_rows:
        cid = int(adapter.predict(row.reshape(1, -1))[0])
        examples.append({
            "name": name,
            "note": "Points beyond eps=0.3 from any core sample are flagged with cluster_id=-1 (is_noise=true).",
            "input": {"features": _row_to_features(row, feature_names)},
            "expected_output": {"cluster_id": cid, "is_noise": bool(cid == -1)},
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=adapter,
        algorithm="DBSCAN Density Clustering (eps=0.3, min_samples=5 + Core Radius Adapter)",
        category="unsupervised",
        task_type="clustering",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=feature_names,
        examples=examples,
        metrics={
            "silhouette_score": round(sil, 4),
            "n_clusters": int(unique_clusters),
            "n_core_samples": int(len(core_idx)),
            "noise_points": int(np.sum(labels == -1)),
        },
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
