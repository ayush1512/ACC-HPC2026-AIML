"""Standardized Model Template: Conversion, Serialization, Integrity, Sharing & Reuse.

Every per-algorithm training script in `model_training/` uses `export_model_bundle()`
to convert trained ML/DL artifacts into standardized deployment files + `metadata.json` +
optional portable `.zip` share bundles, and `load_model_bundle()` reloads any bundle
uniformly for testing and production serving.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import warnings
import zipfile
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from PIL import Image


DEFAULT_EXPORT_ROOT = "exported_models"


# ---------------------------------------------------------------------------
# Deployable Adapters for Non-Parametric / Mixed-Type Models
# ---------------------------------------------------------------------------
class NearestCentroidAdapter:
    """Out-of-sample cluster assignment adapter for AgglomerativeClustering."""

    def __init__(self, scaler: Any, centroids: np.ndarray, cluster_labels: list[str] | None = None) -> None:
        self.scaler = scaler
        self.centroids = np.asarray(centroids, dtype=np.float64)
        self.cluster_labels = cluster_labels or [f"cluster_{i}" for i in range(len(self.centroids))]

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_scaled = self.scaler.transform(x)
        dists = np.linalg.norm(x_scaled[:, None, :] - self.centroids[None, :, :], axis=2)
        return np.argmin(dists, axis=1)

    def predict_with_distances(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_scaled = self.scaler.transform(x)
        dists = np.linalg.norm(x_scaled[:, None, :] - self.centroids[None, :, :], axis=2)
        return np.argmin(dists, axis=1), dists


class DBSCANRadiusAdapter:
    """Out-of-sample DBSCAN predictor using core samples and epsilon neighborhood radius."""

    def __init__(self, scaler: Any, core_samples: np.ndarray, core_labels: np.ndarray, eps: float) -> None:
        self.scaler = scaler
        self.core_samples = np.asarray(core_samples, dtype=np.float64)
        self.core_labels = np.asarray(core_labels, dtype=np.int64)
        self.eps = float(eps)

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_scaled = self.scaler.transform(x)
        preds = np.full(len(x_scaled), -1, dtype=np.int64)
        if len(self.core_samples) == 0:
            return preds
        dists = np.linalg.norm(x_scaled[:, None, :] - self.core_samples[None, :, :], axis=2)
        nearest_idx = np.argmin(dists, axis=1)
        nearest_dist = dists[np.arange(len(x_scaled)), nearest_idx]
        in_radius = nearest_dist <= self.eps
        preds[in_radius] = self.core_labels[nearest_idx[in_radius]]
        return preds


class KNNEmbeddingAdapter:
    """Parametric nearest-neighbor projection proxy for non-parametric t-SNE embeddings."""

    def __init__(self, scaler: Any, regressor: Any) -> None:
        self.scaler = scaler
        self.regressor = regressor

    def transform(self, x: np.ndarray) -> np.ndarray:
        x_scaled = self.scaler.transform(x)
        return self.regressor.predict(x_scaled)


class AprioriRecommenderAdapter:
    """Association-rule lookup engine predicting consequent basket items from mined rules."""

    def __init__(self, rules_records: list[dict[str, Any]], known_items: list[str]) -> None:
        self.rules = sorted(
            rules_records,
            key=lambda r: (r["lift"], r["confidence"], r["support"]),
            reverse=True,
        )
        self.known_items = sorted(known_items)

    def recommend(self, cart_items: list[str], top_k: int = 5) -> list[dict[str, Any]]:
        cart_set = {str(item).strip().lower() for item in cart_items}
        recs: dict[str, dict[str, Any]] = {}
        for rule in self.rules:
            ants = {a.lower() for a in rule["antecedents"]}
            if ants and ants.issubset(cart_set):
                for cons in rule["consequents"]:
                    if cons.lower() in cart_set:
                        continue
                    prev = recs.get(cons)
                    if prev is None or rule["lift"] > prev["lift"]:
                        recs[cons] = {
                            "item": cons,
                            "confidence": round(float(rule["confidence"]), 4),
                            "lift": round(float(rule["lift"]), 4),
                            "support": round(float(rule["support"]), 4),
                            "matched_antecedents": rule["antecedents"],
                        }
        ranked = sorted(recs.values(), key=lambda r: (r["lift"], r["confidence"]), reverse=True)
        return ranked[:top_k]


class CatBoostDataFrameAdapter:
    """Column-ordered DataFrame wrapper for CatBoost mixed numeric/categorical models."""

    def __init__(self, model: Any, feature_names: list[str], cat_features: list[str]) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        self.cat_features = set(cat_features)

    def _to_df(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        rows = []
        for rec in records:
            row = {}
            for col in self.feature_names:
                val = rec[col]
                row[col] = str(val) if col in self.cat_features else float(val)
            rows.append(row)
        return pd.DataFrame(rows, columns=self.feature_names)

    def predict_proba(self, records: list[dict[str, Any]]) -> np.ndarray:
        return self.model.predict_proba(self._to_df(records))

    def predict(self, records: list[dict[str, Any]]) -> np.ndarray:
        return self.model.predict(self._to_df(records))


# ---------------------------------------------------------------------------
# File Hashing, Packaging & Path Helpers
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file cleanly."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def package_share_zip(bundle_dir: str | Path, zip_path: str | Path) -> str:
    """Package all files in a model bundle directory into a single portable .zip archive."""
    bundle_dir = Path(bundle_dir)
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(bundle_dir):
            for fn in sorted(files):
                abs_p = Path(root) / fn
                rel_p = abs_p.relative_to(bundle_dir)
                zf.write(abs_p, arcname=str(rel_p))
    return str(zip_path)


def unpack_share_zip(zip_path: str | Path, dest_dir: str | Path | None = None) -> str:
    """Unpack a shared `_bundle.zip` archive safely into a directory and return its path."""
    zip_path = Path(zip_path)
    if dest_dir is None:
        dest_dir = Path(tempfile.mkdtemp(prefix=f"unpacked_{zip_path.stem}_"))
    else:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

    resolved_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (resolved_root / member.filename).resolve()
            if not str(target).startswith(str(resolved_root)):
                raise ValueError(f"Unsafe zip path traversal detected: {member.filename}")
        zf.extractall(resolved_root)
    return str(resolved_root)


# ---------------------------------------------------------------------------
# Unified Runtime ModelBundle Loader & Predictor
# ---------------------------------------------------------------------------
def _decode_vision_input(payload: dict[str, Any]) -> np.ndarray:
    """Convert `pixels` 28x28 list or `image_b64` string into float32 (1, 1, 28, 28) [0..1]."""
    if "pixels" in payload:
        arr = np.asarray(payload["pixels"], dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, None, :, :]
        elif arr.ndim == 3:
            arr = arr[None, :, :, :]
        if arr.shape != (1, 1, 28, 28):
            raise ValueError(f"Expected 28x28 image pixels, got shape {arr.shape}.")
        if arr.max() > 1.0:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    if "image_b64" in payload:
        raw = base64.b64decode(payload["image_b64"])
        img = Image.open(io.BytesIO(raw)).convert("L").resize((28, 28), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return arr[None, None, :, :].astype(np.float32)

    raise ValueError("Vision payload must provide 'pixels' (28x28 array) or 'image_b64'.")


class ModelBundle:
    """Loaded, checksum-verified, deployment-ready model bundle supporting uniform `.predict()`."""

    def __init__(self, bundle_dir: str, metadata: dict[str, Any], runtime_obj: Any, extra: dict[str, Any] | None = None) -> None:
        self.bundle_dir = bundle_dir
        self.metadata = metadata
        self.model_id = metadata["model_id"]
        self.runtime_obj = runtime_obj
        self.extra = extra or {}

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run uniform validated inference on a single JSON payload matching `input_kind`."""
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a JSON object.")

        kind = self.metadata["input_kind"]
        task = self.metadata["task_type"]
        framework = self.metadata["framework"]

        if kind == "basket":
            items = payload.get("items")
            if not isinstance(items, list) or not items:
                raise ValueError("Basket payload must include non-empty 'items' list.")
            recs = self.runtime_obj.recommend([str(x) for x in items], top_k=int(payload.get("top_k", 5)))
            return {
                "model_id": self.model_id,
                "task_type": task,
                "input_items": items,
                "recommendations": recs,
            }

        if kind == "text":
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Text payload must include non-empty string 'text'.")
            return self._predict_text(text)

        if kind == "vision_28x28":
            x_nchw = _decode_vision_input(payload)
            return self._predict_vision(x_nchw)

        if kind == "tabular":
            feats = payload.get("features")
            if not isinstance(feats, dict):
                raise ValueError("Tabular payload must include 'features' dict.")
            return self._predict_tabular(feats)

        raise ValueError(f"Unsupported input_kind: {kind} (framework={framework})")

    def _validate_tabular_row(self, feats: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
        feat_names = self.metadata["feature_names"]
        cat_set = set(self.metadata.get("cat_features", []))
        missing = [k for k in feat_names if k not in feats]
        if missing:
            raise ValueError(f"Missing {len(missing)} required feature(s), e.g. '{missing[0]}'.")
        extra = set(feats.keys()) - set(feat_names)
        if extra:
            raise ValueError(f"Unexpected unknown feature(s): {sorted(extra)[:3]}.")

        ordered: list[Any] = []
        clean_dict: dict[str, Any] = {}
        for k in feat_names:
            val = feats[k]
            if k in cat_set:
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"Categorical feature '{k}' must be a non-empty string.")
                ordered.append(val)
                clean_dict[k] = val
            else:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"Feature '{k}' must be int/float (got {type(val).__name__}).")
                fv = float(val)
                if not math.isfinite(fv):
                    raise ValueError(f"Feature '{k}' must be finite (no NaN/Inf).")
                ordered.append(fv)
                clean_dict[k] = fv
        return ordered, clean_dict

    def _predict_tabular(self, feats: dict[str, Any]) -> dict[str, Any]:
        ordered, clean_dict = self._validate_tabular_row(feats)
        task = self.metadata["task_type"]
        framework = self.metadata["framework"]
        classes = self.metadata.get("class_names")

        if isinstance(self.runtime_obj, CatBoostDataFrameAdapter):
            probs = self.runtime_obj.predict_proba([clean_dict])[0]
            pred_idx = int(np.argmax(probs))
            return {
                "model_id": self.model_id,
                "task_type": task,
                "prediction": pred_idx,
                "label": classes[pred_idx] if classes else str(pred_idx),
                "confidence": round(float(probs[pred_idx]), 4),
                "probabilities": {c: round(float(p), 4) for c, p in zip(classes or [], probs)},
            }

        x_np = np.array([ordered], dtype=np.float64)

        if framework == "pytorch":
            import torch
            xt = torch.from_numpy(x_np.astype(np.float32))
            if "scaler" in self.extra:
                xt = torch.from_numpy(self.extra["scaler"].transform(x_np).astype(np.float32))
            with torch.inference_mode():
                logits = self.runtime_obj(xt)
                probs = torch.softmax(logits, dim=1)[0].numpy()
            pred_idx = int(np.argmax(probs))
            return {
                "model_id": self.model_id,
                "task_type": task,
                "prediction": pred_idx,
                "label": classes[pred_idx] if classes else str(pred_idx),
                "confidence": round(float(probs[pred_idx]), 4),
            }

        if framework == "tensorflow":
            x_in = self.extra["scaler"].transform(x_np).astype(np.float32) if "scaler" in self.extra else x_np.astype(np.float32)
            probs = np.asarray(self.runtime_obj(x_in, training=False))[0]
            pred_idx = int(np.argmax(probs))
            return {
                "model_id": self.model_id,
                "task_type": task,
                "prediction": pred_idx,
                "label": classes[pred_idx] if classes else str(pred_idx),
                "confidence": round(float(probs[pred_idx]), 4),
            }

        if task == "regression":
            val = float(self.runtime_obj.predict(x_np)[0])
            return {
                "model_id": self.model_id,
                "task_type": task,
                "predicted_value": round(val, 4),
                "target_name": self.metadata.get("target_name", "target"),
            }

        if task == "clustering":
            cid = int(self.runtime_obj.predict(x_np)[0])
            return {
                "model_id": self.model_id,
                "task_type": task,
                "cluster_id": cid,
                "is_noise": bool(cid == -1),
            }

        if task == "dimensionality_reduction":
            proj = self.runtime_obj.transform(x_np)[0]
            return {
                "model_id": self.model_id,
                "task_type": task,
                "n_components": int(len(proj)),
                "embedding": [round(float(v), 5) for v in proj],
            }

        # Standard classification (sklearn / xgboost / catboost numeric)
        if hasattr(self.runtime_obj, "predict_proba"):
            probs = self.runtime_obj.predict_proba(x_np)[0]
            pred_idx = int(np.argmax(probs))
            return {
                "model_id": self.model_id,
                "task_type": task,
                "prediction": pred_idx,
                "label": classes[pred_idx] if classes else str(pred_idx),
                "confidence": round(float(probs[pred_idx]), 4),
                "probabilities": {c: round(float(p), 4) for c, p in zip(classes or [], probs)},
            }

        pred_idx = int(self.runtime_obj.predict(x_np)[0])
        return {
            "model_id": self.model_id,
            "task_type": task,
            "prediction": pred_idx,
            "label": classes[pred_idx] if classes else str(pred_idx),
        }

    def _predict_text(self, text: str) -> dict[str, Any]:
        framework = self.metadata["framework"]
        classes = self.metadata["class_names"]

        if framework == "scikit-learn":
            probs = self.runtime_obj.predict_proba([text])[0]
            pred_idx = int(np.argmax(probs))
            return {
                "model_id": self.model_id,
                "task_type": self.metadata["task_type"],
                "prediction": pred_idx,
                "label": classes[pred_idx],
                "confidence": round(float(probs[pred_idx]), 4),
            }

        vocab: dict[str, int] = self.extra["vocab"]
        max_len: int = int(self.extra["max_len"])
        tokens = [vocab.get(w, 1) for w in text.lower().split()[:max_len]]
        tokens = tokens + [0] * (max_len - len(tokens))

        if framework == "pytorch":
            import torch
            xt = torch.tensor([tokens], dtype=torch.long)
            with torch.inference_mode():
                probs = torch.softmax(self.runtime_obj(xt), dim=1)[0].numpy()
        else:
            x_np = np.array([tokens], dtype=np.int32)
            probs = np.asarray(self.runtime_obj(x_np, training=False))[0]

        pred_idx = int(np.argmax(probs))
        return {
            "model_id": self.model_id,
            "task_type": self.metadata["task_type"],
            "prediction": pred_idx,
            "label": classes[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
        }

    def _predict_vision(self, x_nchw: np.ndarray) -> dict[str, Any]:
        framework = self.metadata["framework"]
        classes = self.metadata["class_names"]
        flat = bool(self.metadata.get("flatten_input", False))

        if framework == "pytorch":
            import torch
            xt = torch.from_numpy(x_nchw.reshape(1, -1) if flat else x_nchw)
            with torch.inference_mode():
                probs = torch.softmax(self.runtime_obj(xt), dim=1)[0].numpy()
        elif framework == "tensorflow":
            if flat:
                x_tf = x_nchw.reshape(1, -1)
            else:
                # Keras CNN expects NHWC (1, 28, 28, 1)
                x_tf = np.transpose(x_nchw, (0, 2, 3, 1))
            probs = np.asarray(self.runtime_obj(x_tf, training=False))[0]
        else:
            raise ValueError(f"Unsupported vision framework: {framework}")

        top_idx = np.argsort(probs)[::-1][:3]
        return {
            "model_id": self.model_id,
            "task_type": self.metadata["task_type"],
            "predicted_class": classes[int(top_idx[0])],
            "confidence": round(float(probs[top_idx[0]]), 4),
            "top_3": [{"class": classes[int(i)], "confidence": round(float(probs[i]), 4)} for i in top_idx],
        }

    def run_examples(self) -> list[dict[str, Any]]:
        """Execute every saved example through this loaded bundle and report results."""
        results = []
        for ex in self.metadata.get("examples", []):
            pred = self.predict(ex["input"])
            results.append({
                "name": ex["name"],
                "note": ex.get("note", ""),
                "prediction": pred,
                "expected_output": ex.get("expected_output"),
            })
        return results


# ---------------------------------------------------------------------------
# Export & Load API
# ---------------------------------------------------------------------------
def export_model_bundle(
    *,
    model_id: str,
    model: Any,
    algorithm: str,
    category: str,
    task_type: str,
    framework: str,
    input_kind: str,
    examples: list[dict[str, Any]],
    metrics: dict[str, Any],
    export_root: str = DEFAULT_EXPORT_ROOT,
    feature_names: list[str] | None = None,
    cat_features: list[str] | None = None,
    class_names: list[str] | None = None,
    target_name: str | None = None,
    input_shape: list[int] | None = None,
    flatten_input: bool = False,
    scaler: Any | None = None,
    vocab: dict[str, int] | None = None,
    max_len: int | None = None,
    torch_example_input: Any | None = None,
    extra_native_exports: dict[str, Any] | None = None,
    create_zip: bool = True,
) -> dict[str, Any]:
    """Convert and export a trained ML/DL model into a standardized, shareable deployment bundle."""
    bundle_dir = os.path.join(export_root, model_id)
    os.makedirs(bundle_dir, exist_ok=True)
    artifacts: dict[str, str] = {}

    if framework in ("scikit-learn", "xgboost", "catboost") and input_kind != "basket":
        primary_rel = "model.joblib"
        joblib.dump(model, os.path.join(bundle_dir, primary_rel), compress=3)
        artifacts["primary"] = primary_rel

    elif input_kind == "basket":
        primary_rel = "apriori_rules.json"
        with open(os.path.join(bundle_dir, primary_rel), "w", encoding="utf-8") as fh:
            json.dump({"rules": model.rules, "known_items": model.known_items}, fh, indent=2)
        artifacts["primary"] = primary_rel

    elif framework == "pytorch":
        import torch
        model = model.cpu().eval()
        scripted = torch.jit.script(model)
        primary_rel = "model_scripted.pt"
        torch.jit.save(scripted, os.path.join(bundle_dir, primary_rel))
        artifacts["primary"] = primary_rel

        state_rel = "model_state_dict.pt"
        torch.save(model.state_dict(), os.path.join(bundle_dir, state_rel))
        artifacts["state_dict"] = state_rel

        if scaler is not None:
            scaler_rel = "scaler.joblib"
            joblib.dump(scaler, os.path.join(bundle_dir, scaler_rel), compress=3)
            artifacts["scaler"] = scaler_rel

        if vocab is not None:
            vocab_rel = "vocab.json"
            with open(os.path.join(bundle_dir, vocab_rel), "w", encoding="utf-8") as fh:
                json.dump({"vocab": vocab, "max_len": max_len}, fh, indent=2)
            artifacts["vocab"] = vocab_rel

        if torch_example_input is not None:
            onnx_rel = "model.onnx"
            onnx_abs = os.path.join(bundle_dir, onnx_rel)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                torch.onnx.export(
                    model,
                    torch_example_input,
                    onnx_abs,
                    input_names=["input"],
                    output_names=["logits"],
                    dynamo=False,
                )
            artifacts["onnx"] = onnx_rel

            # Convert to OpenVINO IR (.xml + .bin) for Intel heterogeneous deployment reuse
            try:
                import openvino as ov
                ov_dir = os.path.join(bundle_dir, "openvino_ir")
                os.makedirs(ov_dir, exist_ok=True)
                ov_xml_rel = "openvino_ir/model.xml"
                ov_bin_rel = "openvino_ir/model.bin"
                static_shape = list(torch_example_input.shape)
                ov_model = ov.convert_model(model, example_input=torch_example_input, input=static_shape)
                ov.save_model(ov_model, os.path.join(bundle_dir, ov_xml_rel), compress_to_fp16=False)
                artifacts["openvino_xml"] = ov_xml_rel
                artifacts["openvino_bin"] = ov_bin_rel
            except Exception:
                pass

    elif framework == "tensorflow":
        primary_rel = "model.keras"
        model.save(os.path.join(bundle_dir, primary_rel))
        artifacts["primary"] = primary_rel

        if scaler is not None:
            scaler_rel = "scaler.joblib"
            joblib.dump(scaler, os.path.join(bundle_dir, scaler_rel), compress=3)
            artifacts["scaler"] = scaler_rel

        if vocab is not None:
            vocab_rel = "vocab.json"
            with open(os.path.join(bundle_dir, vocab_rel), "w", encoding="utf-8") as fh:
                json.dump({"vocab": vocab, "max_len": max_len}, fh, indent=2)
            artifacts["vocab"] = vocab_rel

        # Export OpenVINO IR from TF SavedModel if supported cleanly
        try:
            import openvino as ov
            saved_tmp = tempfile.mkdtemp(prefix=f"tf_sm_{model_id}_")
            try:
                model.export(saved_tmp)
                ov_dir = os.path.join(bundle_dir, "openvino_ir")
                os.makedirs(ov_dir, exist_ok=True)
                ov_model = ov.convert_model(saved_tmp)
                ov.save_model(ov_model, os.path.join(bundle_dir, "openvino_ir/model.xml"), compress_to_fp16=False)
                artifacts["openvino_xml"] = "openvino_ir/model.xml"
                artifacts["openvino_bin"] = "openvino_ir/model.bin"
            finally:
                shutil.rmtree(saved_tmp, ignore_errors=True)
        except Exception:
            pass

    else:
        raise ValueError(f"Unsupported framework for export: {framework}")

    if extra_native_exports:
        if "xgboost_json" in extra_native_exports:
            rel = "model_native.json"
            extra_native_exports["xgboost_json"].save_model(os.path.join(bundle_dir, rel))
            artifacts["xgboost_json"] = rel
        if "catboost_cbm" in extra_native_exports:
            rel = "model_native.cbm"
            extra_native_exports["catboost_cbm"].save_model(os.path.join(bundle_dir, rel))
            artifacts["catboost_cbm"] = rel

    checksums = {
        key: sha256_file(os.path.join(bundle_dir, rel))
        for key, rel in artifacts.items()
    }

    metadata: dict[str, Any] = {
        "model_id": model_id,
        "algorithm": algorithm,
        "category": category,
        "task_type": task_type,
        "framework": framework,
        "model_version": "1.0.0",
        "input_kind": input_kind,
        "feature_names": feature_names,
        "cat_features": cat_features or [],
        "class_names": class_names,
        "target_name": target_name,
        "input_shape": input_shape,
        "flatten_input": flatten_input,
        "metrics": metrics,
        "artifacts": artifacts,
        "sha256": checksums,
        "examples": examples,
    }

    meta_path = os.path.join(bundle_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    # Dogfood the deployment loader to record verified `expected_output` for every example
    loaded = load_model_bundle(bundle_dir, verify_sha256=True)
    enriched_examples = []
    for ex in examples:
        pred_out = loaded.predict(ex["input"])
        enriched_examples.append({**ex, "expected_output": pred_out})
    metadata["examples"] = enriched_examples

    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    with open(os.path.join(bundle_dir, "examples.json"), "w", encoding="utf-8") as fh:
        json.dump(enriched_examples, fh, indent=2)

    zip_path = None
    if create_zip:
        zip_path = package_share_zip(bundle_dir, os.path.join(export_root, "bundles", f"{model_id}_bundle.zip"))

    return {
        "model_id": model_id,
        "bundle_dir": bundle_dir,
        "metadata_path": meta_path,
        "zip_path": zip_path,
        "metadata": metadata,
    }


def load_model_bundle(source: str | Path, verify_sha256: bool = True) -> ModelBundle:
    """Load an exported model bundle from its directory, metadata.json, or `_bundle.zip`."""
    src = Path(source)
    if src.is_file() and src.suffix.lower() == ".zip":
        bundle_dir = unpack_share_zip(src)
    elif src.is_file() and src.name == "metadata.json":
        bundle_dir = str(src.parent)
    elif src.is_dir():
        bundle_dir = str(src)
    else:
        raise FileNotFoundError(f"Model bundle not found at: {source}")

    meta_path = os.path.join(bundle_dir, "metadata.json")
    with open(meta_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    artifacts = metadata["artifacts"]
    checksums = metadata.get("sha256", {})
    if verify_sha256:
        for key, rel in artifacts.items():
            file_p = os.path.join(bundle_dir, rel)
            expected = checksums.get(key)
            if expected and sha256_file(file_p) != expected:
                raise ValueError(f"Checksum mismatch for {metadata['model_id']}:{key}")

    framework = metadata["framework"]
    input_kind = metadata["input_kind"]
    primary_abs = os.path.join(bundle_dir, artifacts["primary"])
    extra: dict[str, Any] = {}

    if input_kind == "basket":
        with open(primary_abs, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        runtime_obj = AprioriRecommenderAdapter(raw["rules"], raw["known_items"])
    elif framework in ("scikit-learn", "xgboost", "catboost"):
        runtime_obj = joblib.load(primary_abs)
    elif framework == "pytorch":
        import torch
        runtime_obj = torch.jit.load(primary_abs, map_location="cpu").eval()
        if "scaler" in artifacts:
            extra["scaler"] = joblib.load(os.path.join(bundle_dir, artifacts["scaler"]))
        if "vocab" in artifacts:
            with open(os.path.join(bundle_dir, artifacts["vocab"]), "r", encoding="utf-8") as fh:
                vdata = json.load(fh)
            extra["vocab"] = vdata["vocab"]
            extra["max_len"] = vdata["max_len"]
    elif framework == "tensorflow":
        import tensorflow as tf
        runtime_obj = tf.keras.models.load_model(primary_abs)
        if "scaler" in artifacts:
            extra["scaler"] = joblib.load(os.path.join(bundle_dir, artifacts["scaler"]))
        if "vocab" in artifacts:
            with open(os.path.join(bundle_dir, artifacts["vocab"]), "r", encoding="utf-8") as fh:
                vdata = json.load(fh)
            extra["vocab"] = vdata["vocab"]
            extra["max_len"] = vdata["max_len"]
    else:
        raise ValueError(f"Unsupported framework: {framework}")

    return ModelBundle(bundle_dir=bundle_dir, metadata=metadata, runtime_obj=runtime_obj, extra=extra)


def list_exported_models(export_root: str | Path = DEFAULT_EXPORT_ROOT) -> list[dict[str, Any]]:
    """Discover all exported model bundles inside `export_root` sorted by category & model_id."""
    root = Path(export_root)
    if not root.exists():
        return []
    items = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name == "bundles":
            continue
        meta_file = entry / "metadata.json"
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            items.append(meta)
    items.sort(key=lambda m: (m.get("category", ""), m.get("model_id", "")))
    return items


def run_standard_script_cli(train_fn: Callable[[str, bool], dict[str, Any]]) -> None:
    """Standard CLI runner shared by every per-algorithm training script."""
    parser = argparse.ArgumentParser(description="Train, export, and run examples for an ML/DL model.")
    parser.add_argument("--export-dir", default=DEFAULT_EXPORT_ROOT, help="Destination root for exported model files.")
    parser.add_argument("--no-zip", action="store_true", help="Skip creating shareable `_bundle.zip` archive.")
    args = parser.parse_args()

    res = train_fn(args.export_dir, create_zip=not args.no_zip)
    meta = res["metadata"]
    print("=" * 78)
    print(f"✅ Trained & Exported: {meta['algorithm']} ({meta['model_id']})")
    print("=" * 78)
    print(f"Category / Task : {meta['category']} | {meta['task_type']} ({meta['framework']})")
    print(f"Metrics         : {meta['metrics']}")
    print(f"Bundle Dir      : {res['bundle_dir']}")
    print(f"Artifacts       : {list(meta['artifacts'].values())}")
    if res.get("zip_path"):
        print(f"Share Zip File  : {res['zip_path']}")

    # Reload directly from exported file / zip and execute live examples
    load_target = res["zip_path"] if res.get("zip_path") else res["bundle_dir"]
    reloaded = load_model_bundle(load_target, verify_sha256=True)
    print("\n🔍 Live Reloaded Example Predictions:")
    for ex_res in reloaded.run_examples():
        print(f"   • {ex_res['name']}: {ex_res['prediction']}")
    print("=" * 78)
