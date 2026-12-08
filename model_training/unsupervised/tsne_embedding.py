"""t-SNE Manifold Embedding with Out-of-Sample KNN Proxy Adapter (Unsupervised)."""

from __future__ import annotations

import numpy as np
from sklearn.manifold import TSNE
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from ..datasets import SEED, load_digits_split
from ..model_template import (
    DEFAULT_EXPORT_ROOT,
    KNNEmbeddingAdapter,
    export_model_bundle,
    run_standard_script_cli,
)

MODEL_ID = "tsne_embedding"


def _row_to_features(row: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    return {name: round(float(val), 4) for name, val in zip(feature_names, row)}


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Compute 2D t-SNE coordinates on 64D Digits and wrap a KNeighborsRegressor proxy for reuse."""
    data = load_digits_split()
    X_sub = data["X_train"][:400]
    X_test = data["X_test"]
    feature_names = data["feature_names"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sub)

    tsne = TSNE(
        n_components=2,
        perplexity=30.0,
        init="pca",
        learning_rate="auto",
        random_state=SEED,
    )
    coords_2d = tsne.fit_transform(X_scaled)

    knn = KNeighborsRegressor(n_neighbors=5, weights="distance")
    knn.fit(X_scaled, coords_2d)
    adapter = KNNEmbeddingAdapter(scaler=scaler, regressor=knn)

    examples = []
    for i in range(3):
        row = X_test[i]
        proj = adapter.transform(row.reshape(1, -1))[0]
        examples.append({
            "name": f"Example {i + 1}: 64px digit '{data['class_names'][int(data['y_test'][i])]}' -> 2D t-SNE proxy",
            "note": "Uses KNNEmbeddingAdapter(k=5) so unseen inputs project smoothly onto the fitted 2D t-SNE manifold.",
            "input": {"features": _row_to_features(row, feature_names)},
            "expected_output": {
                "n_components": 2,
                "embedding": [round(float(v), 5) for v in proj],
            },
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=adapter,
        algorithm="t-SNE (2D Manifold) + Distance-Weighted KNN Projection Proxy",
        category="unsupervised",
        task_type="dimensionality_reduction",
        framework="scikit-learn",
        input_kind="tabular",
        feature_names=feature_names,
        examples=examples,
        metrics={
            "n_components": 2,
            "kl_divergence": round(float(tsne.kl_divergence_), 4),
            "manifold_samples": int(len(X_sub)),
        },
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
