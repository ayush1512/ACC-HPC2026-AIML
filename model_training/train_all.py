"""Batch trainer & packager for all 34 per-algorithm ML/DL scripts across 5 categories."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import time
from typing import Any

from .model_template import DEFAULT_EXPORT_ROOT

ALGORITHM_REGISTRY: list[tuple[str, str]] = [
    # 1. Supervised Learning (9 algorithms)
    ("supervised", "model_training.supervised.simple_linear_regression"),
    ("supervised", "model_training.supervised.multiple_linear_regression"),
    ("supervised", "model_training.supervised.polynomial_regression"),
    ("supervised", "model_training.supervised.logistic_regression"),
    ("supervised", "model_training.supervised.decision_tree_gini"),
    ("supervised", "model_training.supervised.decision_tree_entropy"),
    ("supervised", "model_training.supervised.gaussian_nb"),
    ("supervised", "model_training.supervised.multinomial_nb"),
    ("supervised", "model_training.supervised.bernoulli_nb"),
    # 2. Unsupervised Learning (7 algorithms)
    ("unsupervised", "model_training.unsupervised.kmeans_clustering"),
    ("unsupervised", "model_training.unsupervised.hierarchical_clustering"),
    ("unsupervised", "model_training.unsupervised.dbscan_clustering"),
    ("unsupervised", "model_training.unsupervised.apriori_association_rules"),
    ("unsupervised", "model_training.unsupervised.pca_reduction"),
    ("unsupervised", "model_training.unsupervised.truncated_svd"),
    ("unsupervised", "model_training.unsupervised.tsne_embedding"),
    # 3. Ensemble Learning (8 algorithms)
    ("ensemble", "model_training.ensemble.bagging_classifier"),
    ("ensemble", "model_training.ensemble.adaboost_classifier"),
    ("ensemble", "model_training.ensemble.stacking_classifier"),
    ("ensemble", "model_training.ensemble.random_forest_classifier"),
    ("ensemble", "model_training.ensemble.gradient_boosting_classifier"),
    ("ensemble", "model_training.ensemble.xgboost_classifier"),
    ("ensemble", "model_training.ensemble.catboost_numeric"),
    ("ensemble", "model_training.ensemble.catboost_categorical"),
    # 4. PyTorch Deep Learning (6 algorithms)
    ("pytorch_dl", "model_training.pytorch_dl.tabular_mlp"),
    ("pytorch_dl", "model_training.pytorch_dl.mnist_perceptron"),
    ("pytorch_dl", "model_training.pytorch_dl.mnist_deep_mlp"),
    ("pytorch_dl", "model_training.pytorch_dl.mnist_cnn"),
    ("pytorch_dl", "model_training.pytorch_dl.sentiment_rnn"),
    ("pytorch_dl", "model_training.pytorch_dl.sentiment_bilstm"),
    # 5. TensorFlow / Keras Deep Learning (4 algorithms)
    ("tensorflow_dl", "model_training.tensorflow_dl.keras_tabular_mlp"),
    ("tensorflow_dl", "model_training.tensorflow_dl.keras_mnist_mlp"),
    ("tensorflow_dl", "model_training.tensorflow_dl.keras_mnist_cnn"),
    ("tensorflow_dl", "model_training.tensorflow_dl.keras_sentiment_lstm"),
]


def run_batch(
    *,
    export_root: str = DEFAULT_EXPORT_ROOT,
    category: str = "all",
    only: list[str] | None = None,
    create_zip: bool = True,
) -> list[dict[str, Any]]:
    """Train, export, checksum, and optionally bundle matching algorithm scripts."""
    only_set = set(only or [])
    selected = [
        (cat, mod_name)
        for cat, mod_name in ALGORITHM_REGISTRY
        if (category == "all" or cat == category)
        and (not only_set or mod_name.rsplit(".", 1)[-1] in only_set)
    ]
    if not selected:
        raise ValueError(f"No algorithms matched filter category={category!r}, only={only!r}.")

    os.makedirs(export_root, exist_ok=True)
    results: list[dict[str, Any]] = []
    t0_all = time.perf_counter()

    for idx, (cat, mod_name) in enumerate(selected, start=1):
        mod = importlib.import_module(mod_name)
        t0 = time.perf_counter()
        res = mod.train_and_export(export_root, create_zip=create_zip)
        elapsed = time.perf_counter() - t0

        meta = res["metadata"]
        artifacts_list = sorted(meta["artifacts"].keys())
        primary_metric = next(iter(meta["metrics"].items()), ("done", True))
        print(
            f"[{idx:02d}/{len(selected):02d}] {meta['model_id']:<28s} | {cat:<13s} | "
            f"{primary_metric[0]}={primary_metric[1]} | formats={','.join(artifacts_list)} | {elapsed:.2f}s"
        )
        results.append({
            "model_id": meta["model_id"],
            "algorithm": meta["algorithm"],
            "category": meta["category"],
            "task_type": meta["task_type"],
            "framework": meta["framework"],
            "input_kind": meta["input_kind"],
            "metrics": meta["metrics"],
            "artifacts": meta["artifacts"],
            "bundle_zip": res.get("zip_path"),
            "train_seconds": round(elapsed, 2),
        })

    catalog_path = os.path.join(export_root, "catalog.json")
    # Preserve existing entries when running filtered subsets cleanly
    existing_by_id: dict[str, dict[str, Any]] = {}
    if os.path.exists(catalog_path):
        try:
            with open(catalog_path, "r", encoding="utf-8") as fh:
                prev = json.load(fh)
            for item in prev.get("models", []):
                existing_by_id[item["model_id"]] = item
        except Exception:
            pass
    for item in results:
        existing_by_id[item["model_id"]] = item

    ordered_ids = [mod_name.rsplit(".", 1)[-1] for _, mod_name in ALGORITHM_REGISTRY]
    merged = [existing_by_id[mid] for mid in ordered_ids if mid in existing_by_id]
    catalog = {
        "model_count": len(merged),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": merged,
    }
    with open(catalog_path, "w", encoding="utf-8") as fh:
        json.dump(catalog, fh, indent=2)

    total_s = time.perf_counter() - t0_all
    print(f"\nTrained & exported {len(results)} model(s) into '{export_root}' in {total_s:.2f}s.")
    print(f"Catalog manifest written to '{catalog_path}' (total indexed: {len(merged)}).")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export all 34 ML/DL algorithm bundles.")
    parser.add_argument("--export-root", default=DEFAULT_EXPORT_ROOT, help="Directory for exported models.")
    parser.add_argument(
        "--category",
        default="all",
        choices=["all", "supervised", "unsupervised", "ensemble", "pytorch_dl", "tensorflow_dl"],
        help="Train only one category or all 34 models.",
    )
    parser.add_argument("--only", nargs="*", help="Specific model_id script names to run.")
    parser.add_argument("--no-zip", action="store_true", help="Skip creating portable `_bundle.zip` archives.")
    args = parser.parse_args()

    run_batch(
        export_root=args.export_root,
        category=args.category,
        only=args.only,
        create_zip=not args.no_zip,
    )


if __name__ == "__main__":
    main()
