"""Production-ready Flask ML & Deep Learning inference application template.

Implements the complete 12-module architecture from
`Flask_ML_DL_Deployment_Learning_and_MCQ_Preparation.ipynb`:
  - Reproducible artifact export & SHA-256 integrity verification (sklearn Pipeline + PyTorch TorchScript)
  - Application Factory (`create_app`) with typed configurations & modular Blueprints
  - Startup singleton `ModelRegistry` with warmup & thread-safe `torch.inference_mode()`
  - Health (`/healthz`, `/readyz`), metadata (`/v1/model/info`), tabular JSON, batch, drift,
    vision multipart/PNG annotation, `202 Accepted` async jobs, and Prometheus `/metrics`
  - Built-in CLI modes to export models, run the full `test_client()` suite, or serve via Waitress/Flask

Quick Usage:
  python app.py --mode test                # Export models (if needed) & run automated test suite
  python app.py --mode export              # Train & export reference ML/DL artifacts only
  python app.py --mode serve               # Serve API via production Waitress WSGI (default 127.0.0.1:8000)
  waitress-serve --call app:create_app     # Waitress CLI entrypoint
  gunicorn -w 2 --preload "app:create_app()"  # Linux/Docker Gunicorn entrypoint
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import os
import sys
import tempfile
import threading
import time
import uuid
import warnings
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Safeguard compiler cache env vars before importing PyTorch/TorchVision on restricted environments.
def _ensure_writable_env_dir(env_key: str, fallback_name: str) -> str:
    target = os.environ.get(env_key)
    if target:
        try:
            os.makedirs(target, exist_ok=True)
            probe = os.path.join(target, ".write_probe")
            with open(probe, "w", encoding="utf-8") as fh:
                fh.write("ok")
            os.remove(probe)
            return target
        except OSError:
            pass
    fallback = os.path.join(tempfile.gettempdir(), fallback_name)
    os.makedirs(fallback, exist_ok=True)
    os.environ[env_key] = fallback
    return fallback


_ensure_writable_env_dir("TORCHINDUCTOR_CACHE_DIR", "torch_inductor_cache")
_ensure_writable_env_dir("TRITON_CACHE_DIR", "triton_cache")
_ensure_writable_env_dir("KERAS_HOME", "keras_home")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CI", "true")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import numpy as np
import torch
import torch.nn as nn
import torchvision
from flask import Blueprint, Flask, current_app, g, jsonify, render_template_string, request, send_file
from PIL import Image, ImageDraw, UnidentifiedImageError
from scipy import ndimage, stats
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import transforms
from werkzeug.exceptions import HTTPException


SEED = 42
DEFAULT_ARTIFACT_ROOT = os.path.join(tempfile.gettempdir(), "flask_ml_dl_course")
DEFAULT_EXPORT_DIR = os.path.join(DEFAULT_ARTIFACT_ROOT, "exported_models")
MAX_IMAGE_PIXELS = 4096 * 4096
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


# ---------------------------------------------------------------------------
# Configuration Hierarchy
# ---------------------------------------------------------------------------
class BaseConfig:
    """Shared base configuration for the Flask ML/DL inference service."""

    TESTING = False
    DEBUG = False
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "change-me-in-production")
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH", 5 * 1024 * 1024))
    MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", 128))
    MODEL_DIR = os.environ.get("MODEL_DIR", DEFAULT_EXPORT_DIR)
    SHARED_MODEL_DIR = os.environ.get("SHARED_MODEL_DIR", "exported_models")
    MNIST_DATA_ROOT = os.environ.get("MNIST_DATA_ROOT", "./data")
    VERIFY_SHA256 = os.environ.get("VERIFY_SHA256", "1") == "1"
    CACHE_MAX_ITEMS = int(os.environ.get("CACHE_MAX_ITEMS", 512))
    ASYNC_WORKERS = int(os.environ.get("ASYNC_WORKERS", 2))
    LOG_STRUCTURED = os.environ.get("LOG_STRUCTURED", "0") == "1"


class TestingConfig(BaseConfig):
    """Strict isolated configuration for automated `test_client()` suites."""

    TESTING = True
    MAX_CONTENT_LENGTH = 512 * 1024  # 512 KB cap to verify 413 protection easily


class DevelopmentConfig(BaseConfig):
    """Local development configuration (use `--no-reload` when loading heavy models)."""

    DEBUG = False


class ProductionConfig(BaseConfig):
    """Hardened production configuration."""

    DEBUG = False
    TESTING = False


CONFIG_MAP = {
    "testing": TestingConfig,
    "development": DevelopmentConfig,
    "production": ProductionConfig,
}


# ---------------------------------------------------------------------------
# Reference Model Definitions & Export Utilities
# ---------------------------------------------------------------------------
class MNISTFlaskCNN(nn.Module):
    """4-conv BatchNorm CNN for high-accuracy (99.4%+) MNIST and hand-drawn digit classification."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.15),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.20),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file using fixed-size streaming chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_offline_mnist(data_root: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Load local MNIST dataset, falling back to deterministic synthetic digits if absent."""
    try:
        tr = torchvision.datasets.MNIST(root=data_root, train=True, download=False)
        te = torchvision.datasets.MNIST(root=data_root, train=False, download=False)
        return (
            tr.data.numpy(),
            tr.targets.numpy(),
            te.data.numpy(),
            te.targets.numpy(),
            f"Offline MNIST ({data_root})",
        )
    except Exception:
        rng = np.random.default_rng(SEED)

        def _synth(n: int) -> tuple[np.ndarray, np.ndarray]:
            arr = np.zeros((n, 28, 28), dtype=np.uint8)
            ys = rng.integers(0, 10, size=n)
            for idx, lbl in enumerate(ys):
                r0, c0 = 4 + (lbl % 3) * 5, 4 + (lbl // 3) * 5
                arr[idx, r0 : r0 + 8, c0 : c0 + 8] = 220
            return arr, ys

        x_tr, y_tr = _synth(4000)
        x_te, y_te = _synth(1000)
        return x_tr, y_tr, x_te, y_te, "Synthetic MNIST fallback"


def _build_tabular_presets(x_te_tab: np.ndarray, y_te_tab: np.ndarray, feature_names: list[str]) -> dict[str, dict[str, float]]:
    """Extract one benign and one malignant sample dict for interactive UI testing."""
    presets: dict[str, dict[str, float]] = {}
    for target_idx, label in [(1, "benign"), (0, "malignant")]:
        matches = np.where(y_te_tab == target_idx)[0]
        row_idx = int(matches[0]) if len(matches) else 0
        presets[label] = {k: round(float(v), 5) for k, v in zip(feature_names, x_te_tab[row_idx])}
    return presets


def ensure_exported_artifacts(export_dir: str, data_root: str = "./data", force: bool = False) -> dict[str, str]:
    """Ensure tabular Pipeline (.joblib), TorchScript CNN (.pt), and metadata JSONs exist."""
    os.makedirs(export_dir, exist_ok=True)
    paths = {
        "tabular_model": os.path.join(export_dir, "breast_cancer_pipeline_v1.joblib"),
        "tabular_meta": os.path.join(export_dir, "tabular_metadata.json"),
        "vision_model": os.path.join(export_dir, "mnist_cnn_scripted_v2.pt"),
        "vision_meta": os.path.join(export_dir, "vision_metadata.json"),
    }

    bc = load_breast_cancer()
    feature_names = [name.replace(" ", "_") for name in bc.feature_names]
    class_names = list(bc.target_names)
    x_tr_tab, x_te_tab, y_tr_tab, y_te_tab = train_test_split(
        bc.data, bc.target, test_size=0.25, stratify=bc.target, random_state=SEED
    )

    if force or not (os.path.exists(paths["tabular_model"]) and os.path.exists(paths["tabular_meta"])):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=80, max_depth=8, random_state=SEED)),
        ])
        pipe.fit(x_tr_tab, y_tr_tab)
        tab_acc = accuracy_score(y_te_tab, pipe.predict(x_te_tab))
        joblib.dump(pipe, paths["tabular_model"], compress=3)

        meta_tab = {
            "model_name": "breast_cancer_rf_pipeline",
            "model_version": "1.0.0",
            "framework": "scikit-learn",
            "feature_names": feature_names,
            "class_names": class_names,
            "test_accuracy": round(float(tab_acc), 4),
            "baseline_feature0_sample": [round(float(v), 5) for v in x_tr_tab[:, 0]],
            "sample_presets": _build_tabular_presets(x_te_tab, y_te_tab, feature_names),
            "sha256": sha256_file(paths["tabular_model"]),
        }
        with open(paths["tabular_meta"], "w", encoding="utf-8") as fh:
            json.dump(meta_tab, fh, indent=2)
    else:
        with open(paths["tabular_meta"], "r", encoding="utf-8") as fh:
            existing_meta = json.load(fh)
        changed = False
        if "baseline_feature0_sample" not in existing_meta:
            existing_meta["baseline_feature0_sample"] = [round(float(v), 5) for v in x_tr_tab[:, 0]]
            changed = True
        if "sample_presets" not in existing_meta:
            existing_meta["sample_presets"] = _build_tabular_presets(x_te_tab, y_te_tab, feature_names)
            changed = True
        if changed:
            with open(paths["tabular_meta"], "w", encoding="utf-8") as fh:
                json.dump(existing_meta, fh, indent=2)

    vision_needs_build = force or not (os.path.exists(paths["vision_model"]) and os.path.exists(paths["vision_meta"]))
    if not vision_needs_build:
        with open(paths["vision_meta"], "r", encoding="utf-8") as fh:
            if json.load(fh).get("model_version") != "2.0.0":
                vision_needs_build = True

    if vision_needs_build:
        vis_tr_u8, vis_tr_y, vis_te_u8, vis_te_y, _ = _load_offline_mnist(data_root)
        torch.manual_seed(SEED)
        cnn = MNISTFlaskCNN()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cnn = cnn.to(dev)
        x_tr_all = torch.from_numpy(vis_tr_u8[:, None, :, :]).float().to(dev) / 255.0
        y_tr_all = torch.from_numpy(vis_tr_y).long().to(dev)
        affine_aug = transforms.RandomAffine(
            degrees=15, translate=(0.14, 0.14), scale=(0.80, 1.20), shear=8
        )

        epochs = 6
        batch_size = 256
        opt = torch.optim.AdamW(cnn.parameters(), lr=1.8e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.CrossEntropyLoss()
        n_samples = len(x_tr_all)
        cnn.train()
        for _ in range(epochs):
            perm = torch.randperm(n_samples, device=dev)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                xb = affine_aug(x_tr_all[idx])
                yb = y_tr_all[idx]
                opt.zero_grad()
                loss_fn(cnn(xb), yb).backward()
                opt.step()
            sched.step()

        cnn = cnn.cpu().eval()
        scripted = torch.jit.script(cnn)
        torch.jit.save(scripted, paths["vision_model"])

        x_te_t = torch.from_numpy(vis_te_u8[:, None, :, :]).float() / 255.0
        with torch.inference_mode():
            vis_acc = accuracy_score(vis_te_y, scripted(x_te_t).argmax(dim=1).numpy())

        meta_vis = {
            "model_name": "mnist_flask_cnn",
            "model_version": "2.0.0",
            "framework": "pytorch-torchscript",
            "input_shape": [1, 1, 28, 28],
            "pixel_scale": 255.0,
            "augmentation": "RandomAffine(deg=15, translate=0.14, scale=0.80-1.20, shear=8)",
            "class_names": [str(i) for i in range(10)],
            "test_accuracy": round(float(vis_acc), 4),
            "sha256": sha256_file(paths["vision_model"]),
        }
        with open(paths["vision_meta"], "w", encoding="utf-8") as fh:
            json.dump(meta_vis, fh, indent=2)

    return paths


# ---------------------------------------------------------------------------
# Startup Singleton Registry, Observability Store & Validation Helpers
# ---------------------------------------------------------------------------
class ModelRegistry:
    """Thread-safe container holding loaded ML/DL artifacts, metadata, and warmup status."""

    def __init__(self) -> None:
        self.tabular_model: Any = None
        self.tabular_meta: dict[str, Any] = {}
        self.vision_model: Any = None
        self.vision_meta: dict[str, Any] = {}
        self.ready: bool = False
        self.startup_ms: float = 0.0

    def load_and_warmup(
        self, paths: dict[str, str], verify_sha256: bool = True, warmup_iters: int = 3
    ) -> None:
        """Load metadata + models once, validate integrity hashes, and run warmup passes."""
        t0 = time.perf_counter()
        with open(paths["tabular_meta"], "r", encoding="utf-8") as fh:
            self.tabular_meta = json.load(fh)
        with open(paths["vision_meta"], "r", encoding="utf-8") as fh:
            self.vision_meta = json.load(fh)

        if verify_sha256:
            if sha256_file(paths["tabular_model"]) != self.tabular_meta.get("sha256"):
                raise ValueError("Tabular model SHA-256 checksum mismatch.")
            if sha256_file(paths["vision_model"]) != self.vision_meta.get("sha256"):
                raise ValueError("Vision model SHA-256 checksum mismatch.")

        self.tabular_model = joblib.load(paths["tabular_model"])
        self.vision_model = torch.jit.load(paths["vision_model"], map_location="cpu").eval()

        n_feats = len(self.tabular_meta["feature_names"])
        dummy_tab = np.zeros((1, n_feats), dtype=np.float64)
        dummy_vis = torch.zeros(self.vision_meta["input_shape"], dtype=torch.float32)
        for _ in range(warmup_iters):
            _ = self.tabular_model.predict_proba(dummy_tab)
            with torch.inference_mode():
                _ = self.vision_model(dummy_vis)

        self.startup_ms = (time.perf_counter() - t0) * 1000.0
        self.ready = True


class ServiceState:
    """Thread-safe shared state for Prometheus metrics, LRU cache, and async jobs."""

    def __init__(self, cache_max_items: int = 512, async_workers: int = 2) -> None:
        self.lock = threading.Lock()
        self.req_counts: Counter[tuple[str, int]] = Counter()
        self.buckets = [1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0]
        self.bucket_counts: Counter[float | str] = Counter()
        self.latencies_ms: list[float] = []
        self.logs: list[str] = []
        self.cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.cache_max_items = cache_max_items
        self.jobs: dict[str, dict[str, Any]] = {}
        self.executor = ThreadPoolExecutor(max_workers=async_workers)

    def record_request(self, route: str, status: int, dur_ms: float, log_line: str) -> None:
        with self.lock:
            self.req_counts[(route, status)] += 1
            self.latencies_ms.append(dur_ms)
            for b in self.buckets:
                if dur_ms <= b:
                    self.bucket_counts[b] += 1
            self.bucket_counts["+Inf"] += 1
            self.logs.append(log_line)
            if len(self.logs) > 500:
                self.logs = self.logs[-500:]

    def cache_get(self, key: str) -> dict[str, Any] | None:
        with self.lock:
            val = self.cache.get(key)
            if val is not None:
                self.cache.move_to_end(key)
                return dict(val)
            return None

    def cache_put(self, key: str, value: dict[str, Any]) -> None:
        with self.lock:
            self.cache[key] = dict(value)
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_max_items:
                self.cache.popitem(last=False)


def validate_tabular_record(rec: Any, feature_names: list[str]) -> tuple[list[float] | None, str | None]:
    """Validate and order a single JSON record against canonical feature_names."""
    if not isinstance(rec, dict):
        return None, "Each record must be a JSON object mapping feature names to numeric values."
    missing = [k for k in feature_names if k not in rec]
    if missing:
        return None, f"Missing {len(missing)} required feature(s), e.g. '{missing[0]}'."
    extra = set(rec.keys()) - set(feature_names)
    if extra:
        return None, f"Unexpected unknown feature(s): {sorted(extra)[:3]}."

    ordered_row: list[float] = []
    for k in feature_names:
        v = rec[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None, f"Feature '{k}' must be an int or float (got {type(v).__name__})."
        fv = float(v)
        if not math.isfinite(fv):
            return None, f"Feature '{k}' must be finite (NaN/Inf rejected)."
        ordered_row.append(fv)
    return ordered_row, None


def decode_and_preprocess_image(raw_bytes: bytes) -> tuple[Image.Image, torch.Tensor]:
    """Decode uploaded image bytes and apply MNIST normalization (auto-invert, crop, 20x20 scale, CoM center)."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
    except UnidentifiedImageError as err:
        raise ValueError("Uploaded bytes are not a valid image.") from err
    except Image.DecompressionBombError as err:
        raise OverflowError("Image exceeds safe maximum pixel dimensions.") from err

    if img.width * img.height > MAX_IMAGE_PIXELS:
        raise OverflowError("Image pixel dimensions exceed safe ceiling.")

    gray = img.convert("L")
    arr = np.asarray(gray, dtype=np.float32)

    # Auto-invert bright backgrounds (e.g., black digit on white paper) to MNIST white-on-black.
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    inverted = np.median(border) > 127.0
    if inverted:
        arr = 255.0 - arr

    # Preserve exact 28x28 native dark-background MNIST tensors; normalize larger canvases/photos.
    if img.size == (28, 28) and not inverted:
        canvas28 = arr / 255.0
        return img, torch.from_numpy(canvas28[None, None, :, :].astype(np.float32))

    mx = float(arr.max())
    if mx > 0.0:
        arr = (arr / mx) * 255.0
    arr[arr < 20.0] = 0.0

    coords = np.argwhere(arr > 0.0)
    if len(coords) == 0:
        return img, torch.zeros((1, 1, 28, 28), dtype=torch.float32)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    crop = arr[y0:y1, x0:x1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = np.asarray(
        Image.fromarray(crop.astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )

    canvas28 = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    canvas28[top : top + nh, left : left + nw] = resized
    cy, cx = ndimage.center_of_mass(canvas28)
    if np.isfinite(cy) and np.isfinite(cx):
        canvas28 = ndimage.shift(canvas28, shift=(14.0 - cy, 14.0 - cx), mode="constant", cval=0.0)

    canvas28 = np.clip(canvas28, 0.0, 255.0) / 255.0
    norm_preview = Image.fromarray((canvas28 * 255.0).astype(np.uint8), mode="L")
    return norm_preview, torch.from_numpy(canvas28[None, None, :, :].astype(np.float32))


def compute_psi(expected_arr: np.ndarray, actual_arr: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) across baseline quantile buckets."""
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.percentile(expected_arr, quantiles)
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    edges = np.unique(edges)
    exp_counts, _ = np.histogram(expected_arr, bins=edges)
    act_counts, _ = np.histogram(actual_arr, bins=edges)
    exp_pct = np.clip(exp_counts / max(len(expected_arr), 1), 1e-4, None)
    act_pct = np.clip(act_counts / max(len(actual_arr), 1), 1e-4, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def _error_json(status: int, code_name: str, message: str):
    return jsonify({
        "error": {"type": code_name, "message": message, "status": status},
        "request_id": getattr(g, "request_id", None),
    }), status


def _require_ready_registry() -> ModelRegistry | None:
    reg: ModelRegistry = current_app.extensions["registry"]
    return reg if reg.ready else None


def _parse_validated_batch_rows(reg: ModelRegistry) -> tuple[list[list[float]] | None, Any]:
    """Validate JSON batch envelope (`instances`) and return ordered feature rows or an error response."""
    if not request.is_json:
        return None, _error_json(415, "UnsupportedMediaType", "Expected Content-Type: application/json.")
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "instances" not in payload:
        return None, _error_json(400, "BadRequest", "JSON body must contain 'instances' list.")
    max_batch = current_app.config["MAX_BATCH_SIZE"]
    instances = payload["instances"]
    if not isinstance(instances, list) or not (1 <= len(instances) <= max_batch):
        return None, _error_json(422, "ValidationError", f"'instances' must be a list of length 1..{max_batch}.")

    feat_names = reg.tabular_meta["feature_names"]
    rows: list[list[float]] = []
    for idx, rec in enumerate(instances):
        vec, err = validate_tabular_record(rec, feat_names)
        if err:
            return None, _error_json(422, "ValidationError", f"Row {idx}: {err}")
        rows.append(vec)  # type: ignore[arg-type]
    g.input_digest = hashlib.sha256(request.get_data() or b"").hexdigest()[:12]
    return rows, None


def _extract_uploaded_vision_input(reg: ModelRegistry) -> tuple[Image.Image | None, np.ndarray | None, Any]:
    """Read, validate, and run TorchScript inference on an uploaded multipart `'image'` file."""
    if "image" not in request.files:
        return None, None, _error_json(400, "BadRequest", "Missing multipart form field 'image'.")
    raw_bytes = request.files["image"].read()
    g.input_digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    try:
        orig_img, tensor = decode_and_preprocess_image(raw_bytes)
    except ValueError as ve:
        return None, None, _error_json(400, "BadRequest", str(ve))
    except OverflowError as oe:
        return None, None, _error_json(413, "PayloadTooLarge", str(oe))
    with torch.inference_mode():
        probs = torch.softmax(reg.vision_model(tensor), dim=1)[0].numpy()
    return orig_img, probs, None


# ---------------------------------------------------------------------------
# Modular Domain Blueprints
# ---------------------------------------------------------------------------
ops_bp = Blueprint("ops", __name__)
tabular_bp = Blueprint("tabular", __name__, url_prefix="/v1/tabular")
vision_bp = Blueprint("vision", __name__, url_prefix="/v1/vision")
jobs_bp = Blueprint("jobs", __name__, url_prefix="/v1/jobs")
catalog_bp = Blueprint("catalog", __name__, url_prefix="/v1/models")


class SharedBundleManager:
    """Lazy, thread-safe discovery and serving manager for shared `exported_models/` bundles."""

    def __init__(self, shared_root: str, verify_sha256: bool = True) -> None:
        self.shared_root = shared_root
        self.verify_sha256 = verify_sha256
        self._lock = threading.RLock()
        self._cache: dict[str, Any] = {}

    def list_models(self) -> list[dict[str, Any]]:
        from model_training.model_template import list_exported_models

        return list_exported_models(self.shared_root)

    def get_metadata(self, model_id: str) -> dict[str, Any] | None:
        for meta in self.list_models():
            if meta.get("model_id") == model_id:
                return meta
        return None

    def get_bundle(self, model_id: str) -> Any:
        from model_training.model_template import load_model_bundle

        with self._lock:
            cached = self._cache.get(model_id)
            if cached is not None:
                return cached
            meta = self.get_metadata(model_id)
            if meta is None:
                return None
            bundle_dir = os.path.join(self.shared_root, model_id)
            bundle = load_model_bundle(bundle_dir, verify_sha256=self.verify_sha256)
            self._cache[model_id] = bundle
            return bundle


ROUTE_DESCRIPTIONS = {
    "ops.index": "Content-negotiated API catalog (JSON) or Embedded HTML UI (Browser)",
    "ops.ui_playground": "Interactive HTML routes explorer & ML/DL inference tester",
    "ops.healthz": "Fast liveness probe (< 1 ms)",
    "ops.readyz": "Model readiness probe (200 ready / 503 unready)",
    "ops.model_info": "Loaded model versions, schemas, accuracies & SHA-256 digests",
    "ops.prometheus_metrics": "Prometheus text-format request counters & latency buckets",
    "tabular.tabular_schema": "Ordered tabular feature names and target classes",
    "tabular.tabular_predict": "Single-row tabular JSON inference with validation & caching",
    "tabular.tabular_predict_batch": "Vectorized tabular JSON batch inference",
    "tabular.tabular_drift": "Live PSI + Kolmogorov-Smirnov data drift check",
    "vision.vision_schema": "Vision CNN input tensor contract & digit classes",
    "vision.vision_predict": "Multipart image upload inference returning top-3 probabilities",
    "vision.vision_annotate": "Multipart image upload returning annotated binary PNG",
    "jobs.enqueue_batch_job": "Async batch inference job queue (202 Accepted)",
    "jobs.poll_job": "Poll queued/completed async batch job result",
    "catalog.list_models": "Discover all exported reusable ML/DL model bundles in catalog",
    "catalog.get_model": "Inspect schema, metrics, artifacts, and saved examples for a model",
    "catalog.predict_model": "Run uniform JSON inference against any exported model bundle",
}

PLAYGROUND_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Flask ML &amp; DL Model Deployment — Routes &amp; Interactive Tester</title>
  <style>
    :root {
      --bg: #f4f7fb; --card: #ffffff; --ink: #172334; --muted: #5a6b80;
      --accent: #0d6efd; --ok: #198754; --warn: #d97706; --err: #dc3545; --border: #dce4ef;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.45; }
    header { background: linear-gradient(120deg, #0b3b75, #0d6efd); color: #fff; padding: 20px 28px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); }
    header h1 { margin: 0 0 6px 0; font-size: 1.45rem; }
    header p { margin: 0; opacity: 0.92; font-size: 0.94rem; }
    .container { max-width: 1220px; margin: 22px auto; padding: 0 18px 40px; display: grid; gap: 18px; }
    .status-strip { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
    .pill { background: var(--card); border: 1px solid var(--border); border-radius: 999px; padding: 6px 14px; font-size: 0.85rem; font-weight: 600; }
    .pill.ok { border-color: #a3cfbb; background: #e8f7ef; color: #0f5132; }
    .pill.bad { border-color: #f1aeb5; background: #fbe9eb; color: #842029; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px 20px; box-shadow: 0 1px 4px rgba(16, 30, 54, 0.04); }
    .card h2 { margin: 0 0 10px 0; font-size: 1.12rem; border-bottom: 1px solid var(--border); padding-bottom: 8px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: middle; }
    th { background: #f8fafd; color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 5px; font-weight: 700; font-size: 0.75rem; font-family: ui-monospace, Consolas, monospace; }
    .GET { background: #e7f1ff; color: #084298; }
    .POST { background: #e8f7ef; color: #0f5132; }
    code { font-family: ui-monospace, Consolas, monospace; background: #eef3f9; padding: 2px 6px; border-radius: 4px; font-size: 0.84rem; }
    .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0; }
    button { cursor: pointer; border: 1px solid var(--border); background: #fff; color: var(--ink); padding: 7px 12px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; }
    button:hover { background: #f1f5fb; }
    button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    button.primary:hover { background: #0b5ed7; }
    button.mini { padding: 4px 9px; font-size: 0.78rem; }
    textarea { width: 100%; min-height: 175px; font-family: ui-monospace, Consolas, monospace; font-size: 0.8rem; padding: 10px; border: 1px solid var(--border); border-radius: 6px; background: #fafcff; }
    pre { background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 7px; overflow-x: auto; font-size: 0.8rem; max-height: 260px; margin: 10px 0 0; }
    .vision-flex { display: flex; flex-wrap: wrap; gap: 18px; align-items: flex-start; }
    canvas { border: 2px solid #334155; border-radius: 8px; background: #000; cursor: crosshair; touch-action: none; }
    .pred-box { padding: 10px 12px; border-radius: 7px; background: #f8fafd; border: 1px solid var(--border); margin-top: 10px; }
    .bar-wrap { background: #e5edf6; height: 9px; border-radius: 99px; overflow: hidden; margin-top: 3px; }
    .bar-fill { height: 100%; background: var(--accent); }
    .ann-img { border: 2px solid var(--border); border-radius: 8px; width: 140px; height: 140px; image-rendering: pixelated; background: #000; }
    .muted { color: var(--muted); font-size: 0.84rem; }
  </style>
</head>
<body>
  <header>
    <h1>Flask ML &amp; Deep Learning Model Deployment Console</h1>
    <p>Embedded Route Explorer &amp; Live Input/Output Model Testing Interface (Tabular sklearn Pipeline + TorchScript MNIST CNN)</p>
  </header>

  <div class="container">
    <div class="status-strip">
      <span class="pill {{ 'ok' if ready else 'bad' }}">Service Status: {{ 'READY' if ready else 'UNREADY (503)' }}</span>
      {% if tabular_meta %}
      <span class="pill">Tabular: {{ tabular_meta.model_name }} v{{ tabular_meta.model_version }} (Acc {{ '%.1f'|format(tabular_meta.test_accuracy * 100) }}%)</span>
      {% endif %}
      {% if vision_meta %}
      <span class="pill">Vision: {{ vision_meta.model_name }} v{{ vision_meta.model_version }} (Acc {{ '%.1f'|format(vision_meta.test_accuracy * 100) }}%)</span>
      {% endif %}
      <span class="pill">Shared Catalog: {{ shared_count }} Model Bundles</span>
      <span class="pill">Startup Warmup: {{ '%.1f'|format(startup_ms) }} ms</span>
    </div>

    <div class="card">
      <h2>1. Registered Flask API Routes (Live from <code>app.url_map</code>)</h2>
      <table>
        <thead>
          <tr><th>Method</th><th>Route Path</th><th>Endpoint</th><th>Purpose</th><th>Quick Probe</th></tr>
        </thead>
        <tbody>
          {% for r in routes %}
          <tr>
            <td>{% for m in r.methods %}<span class="badge {{ m }}">{{ m }}</span> {% endfor %}</td>
            <td><code>{{ r.rule }}</code></td>
            <td><code>{{ r.endpoint }}</code></td>
            <td>{{ r.description }}</td>
            <td>
              {% if 'GET' in r.methods and '<' not in r.rule and r.rule not in ('/', '/ui') %}
              <button class="mini" onclick="probeGet('{{ r.rule }}')">Try GET</button>
              {% else %}
              <span class="muted">Use tester below</span>
              {% endif %}
            </td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
      <pre id="getProbeOut">Click any "Try GET" button above to inspect live endpoint output...</pre>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>2. Tabular ML Tester (<code>POST /v1/tabular/predict</code>)</h2>
        <p class="muted">Breast Cancer Wisconsin 30-feature Pipeline. Load a real preset or edit JSON values directly.</p>
        <div class="btn-row">
          <button onclick="loadPreset('benign')">Load Benign Sample</button>
          <button onclick="loadPreset('malignant')">Load Malignant Sample</button>
          <button onclick="injectNaN()">Inject NaN (Test 422)</button>
          <button class="primary" onclick="runTabularPredict()">Run Tabular Prediction</button>
        </div>
        <textarea id="tabInput"></textarea>
        <div id="tabSummary" class="pred-box" style="display:none;"></div>
        <pre id="tabRawOut">Awaiting tabular prediction...</pre>
      </div>

      <div class="card">
        <h2>3. Deep Learning Vision Tester (<code>POST /v1/vision/predict</code> &amp; <code>/annotate</code>)</h2>
        <p class="muted">Draw a digit (0–9) on the black canvas or upload any PNG/JPG image file.</p>
        <div class="vision-flex">
          <div>
            <canvas id="digitCanvas" width="196" height="196"></canvas>
            <div class="btn-row">
              <button onclick="clearCanvas()">Clear</button>
              <button onclick="drawSampleSeven()">Draw Sample '7'</button>
              <button class="primary" onclick="runVisionPredict()">Predict &amp; Annotate</button>
            </div>
            <input type="file" id="visFileInput" accept="image/*" />
          </div>
          <div>
            <div class="muted" style="margin-bottom:4px;">Flask <code>/v1/vision/annotate</code> PNG Output:</div>
            <img id="annotatedPreview" class="ann-img" alt="Annotated PNG output preview" />
            <div id="visSummary" class="pred-box" style="display:none; min-width:210px;"></div>
          </div>
        </div>
        <pre id="visRawOut">Draw or upload an image and click "Predict &amp; Annotate"...</pre>
      </div>
    </div>

    <div class="card">
      <h2>4. Async Jobs (<code>202 Accepted</code>), Drift Monitor (<code>PSI</code>) &amp; Prometheus <code>/metrics</code></h2>
      <div class="btn-row">
        <button onclick="runAsyncJobDemo()">Enqueue Async Batch Job (202) &amp; Poll</button>
        <button onclick="runDriftDemo(false)">Check Healthy Drift (PSI)</button>
        <button onclick="runDriftDemo(true)">Simulate Shifted Drift (PSI Alert)</button>
        <button onclick="probeGet('/metrics', 'opsOut')">Scrape /metrics</button>
      </div>
      <pre id="opsOut">Click an operational check above to view live server telemetry...</pre>
    </div>

    <div class="card">
      <h2>5. Shared Model Catalog Tester (<code>/v1/models</code> &mdash; {{ shared_count }} Exported Algorithms)</h2>
      <p class="muted">Browse every converted model in <code>exported_models/</code>, inspect its exported formats (Joblib / TorchScript / Keras / ONNX / OpenVINO IR / Zip), load its built-in examples, and execute live predictions.</p>
      <div class="btn-row" style="align-items:center;">
        <label for="catCategorySelect"><b>Category:</b></label>
        <select id="catCategorySelect" onchange="filterCatalogByCategory()" style="padding:6px 10px; border:1px solid var(--border); border-radius:6px;">
          <option value="all">All Categories</option>
          <option value="supervised">Supervised</option>
          <option value="unsupervised">Unsupervised</option>
          <option value="ensemble">Ensemble</option>
          <option value="pytorch_dl">PyTorch DL</option>
          <option value="tensorflow_dl">TensorFlow / Keras DL</option>
        </select>
        <label for="catModelSelect"><b>Model:</b></label>
        <select id="catModelSelect" onchange="onCatalogModelChange()" style="padding:6px 10px; border:1px solid var(--border); border-radius:6px; min-width:300px;"></select>
        <button onclick="loadCatalogModels()">Refresh Catalog</button>
      </div>
      <div id="catMetaBox" class="pred-box muted">Loading shared catalog metadata...</div>
      <div id="catExampleBtns" class="btn-row"></div>
      <textarea id="catInput" placeholder="Select a model and click a built-in example button above..."></textarea>
      <div class="btn-row">
        <button class="primary" onclick="runCatalogPredict()">Run Catalog Prediction (POST /v1/models/&lt;id&gt;/predict)</button>
      </div>
      <pre id="catOut">Select any exported algorithm bundle above and click Run Catalog Prediction...</pre>
    </div>
  </div>

  <script>
    const PRESETS = {{ presets_json | safe }};

    function loadPreset(kind) {
      const data = PRESETS[kind] || {};
      document.getElementById("tabInput").value = JSON.stringify({ features: data }, null, 2);
    }

    function injectNaN() {
      const obj = JSON.parse(document.getElementById("tabInput").value || "{}");
      if (obj.features) { obj.features.mean_radius = "NaN_invalid"; }
      document.getElementById("tabInput").value = JSON.stringify(obj, null, 2);
    }

    async function probeGet(url, targetId = "getProbeOut") {
      const out = document.getElementById(targetId);
      out.textContent = "Requesting GET " + url + " ...";
      const resp = await fetch(url);
      const text = await resp.text();
      try {
        out.textContent = `HTTP ${resp.status} (X-Request-ID: ${resp.headers.get("X-Request-ID")})\n` +
                          JSON.stringify(JSON.parse(text), null, 2);
      } catch {
        out.textContent = `HTTP ${resp.status}\n` + text;
      }
    }

    async function runTabularPredict() {
      const rawText = document.getElementById("tabInput").value;
      const resp = await fetch("/v1/tabular/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: rawText
      });
      const data = await resp.json();
      document.getElementById("tabRawOut").textContent = `HTTP ${resp.status}\n` + JSON.stringify(data, null, 2);
      const box = document.getElementById("tabSummary");
      box.style.display = "block";
      if (resp.ok) {
        const pct = (data.confidence * 100).toFixed(2);
        box.innerHTML = `<b>Prediction:</b> <code>${data.label}</code> (${pct}% confidence) | ` +
                        `<b>Cache Hit:</b> ${data.cache_hit} | <b>Request ID:</b> <code>${data.request_id}</code>` +
                        `<div class="bar-wrap"><div class="bar-fill" style="width:${pct}%"></div></div>`;
      } else {
        box.innerHTML = `<b style="color:#dc3545;">HTTP ${resp.status} Validation/Error:</b> ${data.error ? data.error.message : JSON.stringify(data)}`;
      }
    }

    // Canvas drawing logic for 28x28 MNIST digit tester
    const canvas = document.getElementById("digitCanvas");
    const ctx = canvas.getContext("2d");
    let drawing = false;
    function clearCanvas() {
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      document.getElementById("visFileInput").value = "";
    }
    function drawSampleSeven() {
      clearCanvas();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 18;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      ctx.moveTo(45, 42);
      ctx.lineTo(150, 42);
      ctx.lineTo(82, 160);
      ctx.stroke();
    }
    function getPos(evt) {
      const rect = canvas.getBoundingClientRect();
      const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
      const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
      return { x: (clientX - rect.left) * (canvas.width / rect.width), y: (clientY - rect.top) * (canvas.height / rect.height) };
    }
    function startDraw(e) { drawing = true; const p = getPos(e); ctx.beginPath(); ctx.moveTo(p.x, p.y); }
    function moveDraw(e) {
      if (!drawing) return;
      e.preventDefault();
      const p = getPos(e);
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 18; ctx.lineCap = "round";
      ctx.lineTo(p.x, p.y); ctx.stroke();
    }
    function endDraw() { drawing = false; }
    canvas.addEventListener("mousedown", startDraw);
    canvas.addEventListener("mousemove", moveDraw);
    window.addEventListener("mouseup", endDraw);
    canvas.addEventListener("touchstart", startDraw, { passive: false });
    canvas.addEventListener("touchmove", moveDraw, { passive: false });
    window.addEventListener("touchend", endDraw);

    async function runVisionPredict() {
      const fileEl = document.getElementById("visFileInput");
      let blob;
      if (fileEl.files && fileEl.files.length > 0) {
        blob = fileEl.files[0];
      } else {
        blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
      }
      const fd1 = new FormData(); fd1.append("image", blob, "input.png");
      const fd2 = new FormData(); fd2.append("image", blob, "input.png");

      const [predResp, annResp] = await Promise.all([
        fetch("/v1/vision/predict", { method: "POST", body: fd1 }),
        fetch("/v1/vision/annotate", { method: "POST", body: fd2 })
      ]);
      const predData = await predResp.json();
      document.getElementById("visRawOut").textContent = `HTTP ${predResp.status}\n` + JSON.stringify(predData, null, 2);
      const box = document.getElementById("visSummary");
      box.style.display = "block";
      if (predResp.ok) {
        const bars = predData.top_3.map(t =>
          `<div><b>Digit ${t.class}</b> (${(t.confidence*100).toFixed(1)}%)` +
          `<div class="bar-wrap"><div class="bar-fill" style="width:${(t.confidence*100).toFixed(1)}%"></div></div></div>`
        ).join("");
        box.innerHTML = bars;
      } else {
        box.innerHTML = `<b style="color:#dc3545;">Error:</b> ${JSON.stringify(predData)}`;
      }
      if (annResp.ok) {
        const annBlob = await annResp.blob();
        document.getElementById("annotatedPreview").src = URL.createObjectURL(annBlob);
      }
    }

    async function runAsyncJobDemo() {
      const out = document.getElementById("opsOut");
      const payload = { instances: [PRESETS.benign, PRESETS.malignant, PRESETS.benign] };
      const r202 = await fetch("/v1/jobs", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload) });
      const j = await r202.json();
      out.textContent = `Step 1 -> HTTP ${r202.status}\n` + JSON.stringify(j, null, 2);
      for (let i = 0; i < 20; i++) {
        await new Promise(r => setTimeout(r, 60));
        const pollResp = await fetch(j.status_url);
        const pollData = await pollResp.json();
        if (pollData.status === "completed") {
          out.textContent += `\n\nStep 2 -> Polled ${j.status_url} (HTTP ${pollResp.status}):\n` + JSON.stringify(pollData, null, 2);
          break;
        }
      }
    }

    async function runDriftDemo(shifted) {
      const base = PRESETS.benign.mean_radius || 12.5;
      const vals = Array.from({length: 25}, (_, i) => {
        const v = base + ((i % 5) - 2) * 0.7;
        return shifted ? (v * 1.45 + 4.0) : v;
      });
      const resp = await fetch("/v1/tabular/drift", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ mean_radius_values: vals })
      });
      const data = await resp.json();
      document.getElementById("opsOut").textContent = `Drift Check (${shifted ? 'Shifted' : 'Normal'}) -> HTTP ${resp.status}\n` + JSON.stringify(data, null, 2);
    }

    loadPreset("benign");
    drawSampleSeven();

    let catalogItems = [];
    let activeCatalogMeta = null;

    async function loadCatalogModels() {
      const resp = await fetch("/v1/models");
      const data = await resp.json();
      catalogItems = data.models || [];
      filterCatalogByCategory();
    }

    function filterCatalogByCategory() {
      const cat = document.getElementById("catCategorySelect").value;
      const filtered = cat === "all" ? catalogItems : catalogItems.filter(m => m.category === cat);
      const sel = document.getElementById("catModelSelect");
      sel.innerHTML = "";
      if (filtered.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "(No exported bundles — run: python -m model_training.train_all)";
        sel.appendChild(opt);
        document.getElementById("catMetaBox").textContent = "No shared bundles found in exported_models/.";
        document.getElementById("catExampleBtns").innerHTML = "";
        document.getElementById("catInput").value = "";
        return;
      }
      for (const m of filtered) {
        const opt = document.createElement("option");
        opt.value = m.model_id;
        opt.textContent = `${m.model_id} — ${m.algorithm} (${m.framework})`;
        sel.appendChild(opt);
      }
      onCatalogModelChange();
    }

    async function onCatalogModelChange() {
      const modelId = document.getElementById("catModelSelect").value;
      if (!modelId) return;
      const resp = await fetch(`/v1/models/${encodeURIComponent(modelId)}`);
      activeCatalogMeta = await resp.json();
      const artifacts = Object.values(activeCatalogMeta.artifacts || {}).join(", ");
      const metrics = JSON.stringify(activeCatalogMeta.metrics || {});
      document.getElementById("catMetaBox").innerHTML =
        `<b>Algorithm:</b> ${activeCatalogMeta.algorithm} | <b>Task:</b> <code>${activeCatalogMeta.task_type}</code> | ` +
        `<b>Input Kind:</b> <code>${activeCatalogMeta.input_kind}</code><br/>` +
        `<b>Metrics:</b> <code>${metrics}</code> | <b>Exported Files:</b> <code>${artifacts}</code>`;
      const btnRow = document.getElementById("catExampleBtns");
      btnRow.innerHTML = "";
      (activeCatalogMeta.examples || []).forEach((ex, idx) => {
        const b = document.createElement("button");
        b.textContent = ex.name || `Example ${idx + 1}`;
        b.onclick = () => loadCatalogExample(idx);
        btnRow.appendChild(b);
      });
      if ((activeCatalogMeta.examples || []).length > 0) {
        loadCatalogExample(0);
      }
    }

    function loadCatalogExample(idx) {
      if (!activeCatalogMeta || !activeCatalogMeta.examples || !activeCatalogMeta.examples[idx]) return;
      const ex = activeCatalogMeta.examples[idx];
      document.getElementById("catInput").value = JSON.stringify(ex.input, null, 2);
      document.getElementById("catOut").textContent =
        `Loaded ${ex.name}\nNote: ${ex.note || ""}\nSaved reference output:\n` +
        JSON.stringify(ex.expected_output || {}, null, 2);
    }

    async function runCatalogPredict() {
      const modelId = document.getElementById("catModelSelect").value;
      if (!modelId) return;
      const rawBody = document.getElementById("catInput").value;
      const resp = await fetch(`/v1/models/${encodeURIComponent(modelId)}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: rawBody,
      });
      const data = await resp.json();
      document.getElementById("catOut").textContent =
        `POST /v1/models/${modelId}/predict -> HTTP ${resp.status}\n` + JSON.stringify(data, null, 2);
    }

    loadCatalogModels();
  </script>
</body>
</html>
"""


def _render_playground_page() -> str:
    reg: ModelRegistry = current_app.extensions["registry"]
    catalog_mgr: SharedBundleManager = current_app.extensions["shared_catalog"]
    shared_count = len(catalog_mgr.list_models())
    routes_list = []
    for rule in sorted(current_app.url_map.iter_rules(), key=lambda r: r.rule):
        if rule.endpoint == "static":
            continue
        methods = sorted(m for m in rule.methods if m not in ("HEAD", "OPTIONS"))
        routes_list.append({
            "rule": rule.rule,
            "endpoint": rule.endpoint,
            "methods": methods,
            "description": ROUTE_DESCRIPTIONS.get(rule.endpoint, "Flask API endpoint"),
        })

    tab_meta_clean = {k: v for k, v in reg.tabular_meta.items() if k not in ("baseline_feature0_sample", "sample_presets")} if reg.ready else None
    vis_meta_clean = reg.vision_meta if reg.ready else None
    presets = reg.tabular_meta.get("sample_presets", {}) if reg.ready else {}

    return render_template_string(
        PLAYGROUND_HTML,
        ready=reg.ready,
        startup_ms=reg.startup_ms,
        tabular_meta=tab_meta_clean,
        vision_meta=vis_meta_clean,
        routes=routes_list,
        presets_json=json.dumps(presets),
        shared_count=shared_count,
    )


@ops_bp.get("/")
def index():
    accept = request.headers.get("Accept", "")
    if "text/html" in accept and request.args.get("format") != "json":
        return _render_playground_page(), 200, {"Content-Type": "text/html; charset=utf-8"}

    reg: ModelRegistry = current_app.extensions["registry"]
    return jsonify({
        "service": "Flask ML & Deep Learning Inference Template",
        "ready": reg.ready,
        "ui_url": "/ui",
        "endpoints": {
            "ui_dashboard": "GET /ui (or GET / in browser)",
            "health": "GET /healthz",
            "readiness": "GET /readyz",
            "model_info": "GET /v1/model/info",
            "tabular_schema": "GET /v1/tabular/schema",
            "tabular_predict": "POST /v1/tabular/predict",
            "tabular_batch": "POST /v1/tabular/predict/batch",
            "tabular_drift": "POST /v1/tabular/drift",
            "vision_schema": "GET /v1/vision/schema",
            "vision_predict": "POST /v1/vision/predict",
            "vision_annotate": "POST /v1/vision/annotate",
            "async_jobs": "POST /v1/jobs -> GET /v1/jobs/<job_id>",
            "shared_catalog_list": "GET /v1/models",
            "shared_catalog_detail": "GET /v1/models/<model_id>",
            "shared_catalog_predict": "POST /v1/models/<model_id>/predict",
            "metrics": "GET /metrics",
        },
        "request_id": g.request_id,
    }), 200


@ops_bp.get("/ui")
def ui_playground():
    return _render_playground_page(), 200, {"Content-Type": "text/html; charset=utf-8"}


@ops_bp.get("/healthz")
def healthz():
    return jsonify({"status": "alive", "request_id": g.request_id}), 200


@ops_bp.get("/readyz")
def readyz():
    reg = _require_ready_registry()
    if reg is None:
        return jsonify({"status": "not_ready", "reason": "models_unloaded", "request_id": g.request_id}), 503
    return jsonify({
        "status": "ready",
        "models": ["tabular", "vision"],
        "startup_ms": round(reg.startup_ms, 2),
        "request_id": g.request_id,
    }), 200


@ops_bp.get("/v1/model/info")
def model_info():
    reg = _require_ready_registry()
    if reg is None:
        return _error_json(503, "ServiceUnavailable", "Model registry is not initialized.")
    tab_summary = {k: v for k, v in reg.tabular_meta.items() if k not in ("baseline_feature0_sample", "sample_presets")}
    return jsonify({
        "tabular": tab_summary,
        "vision": reg.vision_meta,
        "request_id": g.request_id,
    }), 200


@ops_bp.get("/metrics")
def prometheus_metrics():
    state: ServiceState = current_app.extensions["state"]
    with state.lock:
        req_items = sorted(state.req_counts.items())
        buckets = list(state.buckets)
        b_counts = dict(state.bucket_counts)

    lines = [
        "# HELP http_requests_total Total HTTP inference requests by route and status",
        "# TYPE http_requests_total counter",
    ]
    for (rt, st), cnt in req_items:
        lines.append(f'http_requests_total{{route="{rt}",status="{st}"}} {cnt}')
    lines.extend([
        "# HELP inference_latency_ms_bucket Request latency histogram in ms",
        "# TYPE inference_latency_ms_bucket histogram",
    ])
    for b in buckets:
        lines.append(f'inference_latency_ms_bucket{{le="{b}"}} {b_counts.get(b, 0)}')
    lines.append(f'inference_latency_ms_bucket{{le="+Inf"}} {b_counts.get("+Inf", 0)}')
    return "\n".join(lines) + "\n", 200, {"Content-Type": "text/plain; version=0.0.4"}


@tabular_bp.get("/schema")
def tabular_schema():
    reg = _require_ready_registry()
    if reg is None:
        return _error_json(503, "ServiceUnavailable", "Model registry is not initialized.")
    return jsonify({
        "feature_names": reg.tabular_meta["feature_names"],
        "class_names": reg.tabular_meta["class_names"],
        "model_version": reg.tabular_meta["model_version"],
    }), 200


@tabular_bp.post("/predict")
def tabular_predict():
    reg = _require_ready_registry()
    if reg is None:
        return _error_json(503, "ServiceUnavailable", "Model registry is not initialized.")
    if not request.is_json:
        return _error_json(415, "UnsupportedMediaType", "Expected Content-Type: application/json.")
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "features" not in payload:
        return _error_json(400, "BadRequest", "JSON body must be an object containing 'features'.")

    feat_names = reg.tabular_meta["feature_names"]
    vec, err = validate_tabular_record(payload["features"], feat_names)
    if err:
        return _error_json(422, "ValidationError", err)

    g.input_digest = hashlib.sha256(request.get_data() or b"").hexdigest()[:12]
    state: ServiceState = current_app.extensions["state"]
    ver = reg.tabular_meta["model_version"]
    canonical = json.dumps({k: round(v, 8) for k, v in zip(feat_names, vec)}, sort_keys=True)
    cache_key = f"{ver}:{hashlib.sha256(canonical.encode()).hexdigest()}"

    cached = state.cache_get(cache_key)
    if cached is not None:
        cached["cache_hit"] = True
        cached["request_id"] = g.request_id
        g.pred_conf = cached["confidence"]
        return jsonify(cached), 200

    probs = reg.tabular_model.predict_proba(np.array([vec], dtype=np.float64))[0]
    pred_idx = int(np.argmax(probs))
    conf = round(float(probs[pred_idx]), 4)
    g.pred_conf = conf
    classes = reg.tabular_meta["class_names"]
    response_body = {
        "prediction": pred_idx,
        "label": classes[pred_idx],
        "confidence": conf,
        "probabilities": {lbl: round(float(pv), 4) for lbl, pv in zip(classes, probs)},
        "model_version": ver,
        "cache_hit": False,
        "request_id": g.request_id,
    }
    state.cache_put(cache_key, response_body)
    return jsonify(response_body), 200


@tabular_bp.post("/predict/batch")
def tabular_predict_batch():
    reg = _require_ready_registry()
    if reg is None:
        return _error_json(503, "ServiceUnavailable", "Model registry is not initialized.")
    rows, err_resp = _parse_validated_batch_rows(reg)
    if err_resp is not None:
        return err_resp

    probs = reg.tabular_model.predict_proba(np.array(rows, dtype=np.float64))
    classes = reg.tabular_meta["class_names"]
    preds = []
    for p_row in probs:
        c_idx = int(np.argmax(p_row))
        preds.append({
            "prediction": c_idx,
            "label": classes[c_idx],
            "confidence": round(float(p_row[c_idx]), 4),
            "probabilities": {lbl: round(float(pv), 4) for lbl, pv in zip(classes, p_row)},
        })
    g.pred_conf = round(float(np.mean([p["confidence"] for p in preds])), 4)
    return jsonify({
        "count": len(preds),
        "model_version": reg.tabular_meta["model_version"],
        "predictions": preds,
        "request_id": g.request_id,
    }), 200


@tabular_bp.post("/drift")
def tabular_drift():
    reg = _require_ready_registry()
    if reg is None:
        return _error_json(503, "ServiceUnavailable", "Model registry is not initialized.")
    if not request.is_json:
        return _error_json(415, "UnsupportedMediaType", "Expected Content-Type: application/json.")
    payload = request.get_json(silent=True) or {}
    values = payload.get("mean_radius_values")
    if not isinstance(values, list) or len(values) < 10:
        return _error_json(422, "ValidationError", "'mean_radius_values' must be a list of >= 10 numeric samples.")
    try:
        live_arr = np.array([float(v) for v in values], dtype=np.float64)
    except (TypeError, ValueError):
        return _error_json(422, "ValidationError", "All values in 'mean_radius_values' must be numeric.")
    if not np.all(np.isfinite(live_arr)):
        return _error_json(422, "ValidationError", "Non-finite values rejected.")

    base_arr = np.array(reg.tabular_meta["baseline_feature0_sample"], dtype=np.float64)
    psi_val = compute_psi(base_arr, live_arr)
    ks_stat, ks_p = stats.ks_2samp(base_arr, live_arr)
    drift_level = "critical" if psi_val >= 0.25 else ("moderate" if psi_val >= 0.10 else "stable")
    return jsonify({
        "feature": reg.tabular_meta["feature_names"][0],
        "psi": round(psi_val, 4),
        "ks_statistic": round(float(ks_stat), 4),
        "ks_p_value": float(ks_p),
        "status": drift_level,
        "request_id": g.request_id,
    }), 200


@vision_bp.get("/schema")
def vision_schema():
    reg = _require_ready_registry()
    if reg is None:
        return _error_json(503, "ServiceUnavailable", "Model registry is not initialized.")
    return jsonify(reg.vision_meta), 200


@vision_bp.post("/predict")
def vision_predict():
    reg = _require_ready_registry()
    if reg is None:
        return _error_json(503, "ServiceUnavailable", "Model registry is not initialized.")
    _, probs, err_resp = _extract_uploaded_vision_input(reg)
    if err_resp is not None or probs is None:
        return err_resp

    classes = reg.vision_meta["class_names"]
    top_idx = np.argsort(probs)[::-1][:3]
    top_3 = [{"class": classes[int(i)], "confidence": round(float(probs[i]), 4)} for i in top_idx]
    g.pred_conf = top_3[0]["confidence"]
    return jsonify({
        "predicted_class": top_3[0]["class"],
        "confidence": top_3[0]["confidence"],
        "top_3": top_3,
        "model_version": reg.vision_meta["model_version"],
        "request_id": g.request_id,
    }), 200


@vision_bp.post("/annotate")
def vision_annotate():
    reg = _require_ready_registry()
    if reg is None:
        return _error_json(503, "ServiceUnavailable", "Model registry is not initialized.")
    orig_img, probs, err_resp = _extract_uploaded_vision_input(reg)
    if err_resp is not None or orig_img is None or probs is None:
        return err_resp

    pred = int(np.argmax(probs))
    conf = float(probs[pred]) * 100.0
    g.pred_conf = round(float(probs[pred]), 4)

    canvas = orig_img.convert("RGB").resize((140, 140), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, 139, 22], fill=(13, 110, 253))
    draw.text((6, 5), f"Pred:{pred} ({conf:.1f}%)", fill=(255, 255, 255))

    out_buf = io.BytesIO()
    canvas.save(out_buf, format="PNG")
    out_buf.seek(0)
    return send_file(out_buf, mimetype="image/png")


@jobs_bp.post("")
def enqueue_batch_job():
    reg = _require_ready_registry()
    if reg is None:
        return _error_json(503, "ServiceUnavailable", "Model registry is not initialized.")
    rows, err_resp = _parse_validated_batch_rows(reg)
    if err_resp is not None or rows is None:
        return err_resp

    state: ServiceState = current_app.extensions["state"]
    job_id = uuid.uuid4().hex[:12]
    with state.lock:
        state.jobs[job_id] = {"job_id": job_id, "status": "queued", "count": len(rows), "predictions": None}

    def _run_job(jid: str, data_rows: list[list[float]]) -> None:
        with state.lock:
            state.jobs[jid]["status"] = "processing"
        probs = reg.tabular_model.predict_proba(np.array(data_rows, dtype=np.float64))
        classes = reg.tabular_meta["class_names"]
        results = [
            {
                "prediction": int(np.argmax(pr)),
                "label": classes[int(np.argmax(pr))],
                "confidence": round(float(np.max(pr)), 4),
            }
            for pr in probs
        ]
        with state.lock:
            state.jobs[jid] = {
                "job_id": jid,
                "status": "completed",
                "count": len(results),
                "predictions": results,
            }

    state.executor.submit(_run_job, job_id, rows)
    return jsonify({
        "job_id": job_id,
        "status": "accepted",
        "status_url": f"/v1/jobs/{job_id}",
        "request_id": g.request_id,
    }), 202


@jobs_bp.get("/<job_id>")
def poll_job(job_id: str):
    state: ServiceState = current_app.extensions["state"]
    with state.lock:
        job = state.jobs.get(job_id)
        snapshot = dict(job) if job is not None else None
    if snapshot is None:
        return _error_json(404, "NotFound", f"Job '{job_id}' not found.")
    return jsonify(snapshot), 200


@catalog_bp.get("")
def list_models():
    mgr: SharedBundleManager = current_app.extensions["shared_catalog"]
    models = mgr.list_models()
    summaries = [
        {
            "model_id": m["model_id"],
            "algorithm": m["algorithm"],
            "category": m["category"],
            "task_type": m["task_type"],
            "framework": m["framework"],
            "input_kind": m["input_kind"],
            "metrics": m["metrics"],
            "artifacts": m["artifacts"],
        }
        for m in models
    ]
    return jsonify({
        "count": len(summaries),
        "shared_model_dir": mgr.shared_root,
        "models": summaries,
        "request_id": g.request_id,
    }), 200


@catalog_bp.get("/<model_id>")
def get_model(model_id: str):
    mgr: SharedBundleManager = current_app.extensions["shared_catalog"]
    meta = mgr.get_metadata(model_id)
    if meta is None:
        return _error_json(404, "NotFound", f"Exported model '{model_id}' not found in '{mgr.shared_root}'.")
    return jsonify({**meta, "request_id": g.request_id}), 200


@catalog_bp.post("/<model_id>/predict")
def predict_model(model_id: str):
    mgr: SharedBundleManager = current_app.extensions["shared_catalog"]
    if not request.is_json:
        return _error_json(415, "UnsupportedMediaType", "Expected Content-Type: application/json.")
    payload = request.get_json(silent=True)
    if payload is None or not isinstance(payload, dict):
        return _error_json(400, "BadRequest", "Malformed JSON body or non-object payload.")
    bundle = mgr.get_bundle(model_id)
    if bundle is None:
        return _error_json(404, "NotFound", f"Exported model '{model_id}' not found in '{mgr.shared_root}'.")
    g.input_digest = hashlib.sha256(request.get_data() or b"").hexdigest()[:12]
    try:
        result = bundle.predict(payload)
    except ValueError as exc:
        return _error_json(422, "ValidationError", str(exc))
    if isinstance(result.get("confidence"), (int, float)):
        g.pred_conf = float(result["confidence"])
    return jsonify({**result, "request_id": g.request_id}), 200


# ---------------------------------------------------------------------------
# Application Factory
# ---------------------------------------------------------------------------
def create_app(
    config_name: str | None = None,
    auto_export: bool = True,
    load_models: bool = True,
) -> Flask:
    """Create and configure the Flask ML/DL inference application."""
    env_name = (config_name or os.environ.get("APP_ENV", "production")).lower()
    cfg_cls = CONFIG_MAP.get(env_name, ProductionConfig)

    app = Flask(__name__)
    app.config.from_object(cfg_cls)

    reg = ModelRegistry()
    state = ServiceState(
        cache_max_items=app.config["CACHE_MAX_ITEMS"],
        async_workers=app.config["ASYNC_WORKERS"],
    )
    app.extensions["registry"] = reg
    app.extensions["state"] = state
    app.extensions["shared_catalog"] = SharedBundleManager(
        app.config["SHARED_MODEL_DIR"],
        verify_sha256=app.config["VERIFY_SHA256"],
    )

    if load_models:
        paths = (
            ensure_exported_artifacts(app.config["MODEL_DIR"], app.config["MNIST_DATA_ROOT"])
            if auto_export
            else {
                "tabular_model": os.path.join(app.config["MODEL_DIR"], "breast_cancer_pipeline_v1.joblib"),
                "tabular_meta": os.path.join(app.config["MODEL_DIR"], "tabular_metadata.json"),
                "vision_model": os.path.join(app.config["MODEL_DIR"], "mnist_cnn_scripted_v2.pt"),
                "vision_meta": os.path.join(app.config["MODEL_DIR"], "vision_metadata.json"),
            }
        )
        reg.load_and_warmup(paths, verify_sha256=app.config["VERIFY_SHA256"])

    @app.before_request
    def _before_req() -> None:
        g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        g.t0 = time.perf_counter()
        g.pred_conf = None
        g.input_digest = None

    @app.after_request
    def _after_req(resp):
        dur_ms = (time.perf_counter() - getattr(g, "t0", time.perf_counter())) * 1000.0
        req_id = getattr(g, "request_id", "-")
        resp.headers["X-Request-ID"] = req_id
        if request.path not in ("/metrics", "/healthz"):
            model_ver = reg.tabular_meta.get("model_version") if reg.ready else None
            log_obj = {
                "ts": round(time.time(), 3),
                "request_id": req_id,
                "route": request.path,
                "method": request.method,
                "status": resp.status_code,
                "latency_ms": round(dur_ms, 3),
                "input_sha256_prefix": getattr(g, "input_digest", None),
                "model_version": model_ver,
                "confidence": getattr(g, "pred_conf", None),
            }
            log_line = json.dumps(log_obj)
            state.record_request(request.path, resp.status_code, dur_ms, log_line)
            if app.config["LOG_STRUCTURED"]:
                logging.getLogger("flask_ml_api").info(log_line)
        return resp

    @app.errorhandler(HTTPException)
    def _handle_http_exc(err: HTTPException):
        return _error_json(err.code or 500, err.name, err.description or "HTTP error.")

    @app.errorhandler(Exception)
    def _handle_unexpected(_err: Exception):
        return _error_json(500, "InternalServerError", "An unexpected internal inference error occurred.")

    app.register_blueprint(ops_bp)
    app.register_blueprint(tabular_bp)
    app.register_blueprint(vision_bp)
    app.register_blueprint(jobs_bp)
    app.register_blueprint(catalog_bp)
    return app


# ---------------------------------------------------------------------------
# Built-In Automated Model & API Test Suite
# ---------------------------------------------------------------------------
def run_self_tests() -> None:
    """Run an end-to-end integration, model-parity, validation, and observability suite."""
    print("🧪 Bootstrapping Flask TestingConfig & Unready Probe Apps...")
    test_app = create_app("testing", auto_export=True, load_models=True)
    unready_app = create_app("testing", auto_export=False, load_models=False)

    client = test_app.test_client()
    unready_client = unready_app.test_client()
    reg: ModelRegistry = test_app.extensions["registry"]

    # Prepare deterministic reference samples
    bc = load_breast_cancer()
    feat_names = reg.tabular_meta["feature_names"]
    _, x_tab_test, _, _ = train_test_split(
        bc.data, bc.target, test_size=0.25, stratify=bc.target, random_state=SEED
    )
    sample_ordered = {k: float(v) for k, v in zip(feat_names, x_tab_test[0])}
    sample_reversed = {k: sample_ordered[k] for k in reversed(feat_names)}

    _, _, vis_te_u8, vis_te_y, vis_src = _load_offline_mnist(test_app.config["MNIST_DATA_ROOT"])
    png_buf = io.BytesIO()
    Image.fromarray(vis_te_u8[0]).convert("RGBA").save(png_buf, format="PNG")
    valid_png = png_buf.getvalue()

    checks: list[tuple[str, bool, str]] = []

    # 1. Operational probes, embedded HTML UI & metadata
    r_idx = client.get("/")
    r_idx_html = client.get("/", headers={"Accept": "text/html"})
    r_ui = client.get("/ui")
    r_hlth = client.get("/healthz", headers={"X-Request-ID": "trace-abc-123"})
    r_rdy = client.get("/readyz")
    r_unrdy = unready_client.get("/readyz")
    r_info = client.get("/v1/model/info")
    checks.append(("GET / index (JSON API)", r_idx.status_code == 200 and "endpoints" in r_idx.get_json(), f"status={r_idx.status_code}"))
    checks.append(("GET / & /ui Embedded HTML Playground", r_idx_html.status_code == 200 and r_ui.status_code == 200 and "text/html" in r_ui.content_type and b"/v1/vision/predict" in r_ui.data and b"digitCanvas" in r_ui.data, f"bytes={len(r_ui.data)}"))
    checks.append(("GET /healthz + X-Request-ID", r_hlth.status_code == 200 and r_hlth.headers["X-Request-ID"] == "trace-abc-123", f"id={r_hlth.headers.get('X-Request-ID')}"))
    checks.append(("GET /readyz (ready)", r_rdy.status_code == 200 and r_rdy.get_json()["status"] == "ready", f"startup={r_rdy.get_json().get('startup_ms')}ms"))
    checks.append(("GET /readyz (unready -> 503)", r_unrdy.status_code == 503, f"status={r_unrdy.status_code}"))
    checks.append(("GET /v1/model/info", r_info.status_code == 200 and "tabular" in r_info.get_json(), f"ver={r_info.get_json()['tabular']['model_version']}"))

    # 2. Tabular JSON prediction, key-order invariance, cache hit & error handling
    r_tab1 = client.post("/v1/tabular/predict", json={"features": sample_ordered})
    r_tab2 = client.post("/v1/tabular/predict", json={"features": sample_reversed})
    d1, d2 = r_tab1.get_json(), r_tab2.get_json()
    checks.append((
        "POST /v1/tabular/predict + key invariance + cache",
        r_tab1.status_code == 200 and d1["label"] == d2["label"] and d1["confidence"] == d2["confidence"] and d1["cache_hit"] is False and d2["cache_hit"] is True,
        f"label={d1['label']} conf={d1['confidence']} hit2={d2['cache_hit']}",
    ))
    r_415 = client.post("/v1/tabular/predict", data="bad", content_type="text/plain")
    r_400 = client.post("/v1/tabular/predict", data="{corrupt", content_type="application/json")
    bad_bool = dict(sample_ordered); bad_bool[feat_names[0]] = True
    r_bool = client.post("/v1/tabular/predict", json={"features": bad_bool})
    bad_nan = dict(sample_ordered); bad_nan[feat_names[0]] = float("nan")
    r_nan = client.post("/v1/tabular/predict", data=json.dumps({"features": bad_nan}), content_type="application/json")
    checks.append(("Tabular 415/400/422(bool,NaN)", r_415.status_code == 415 and r_400.status_code == 400 and r_bool.status_code == 422 and r_nan.status_code == 422, "415,400,422,422"))

    # 3. Vectorized batch prediction
    batch_rows = [{k: float(v) for k, v in zip(feat_names, x_tab_test[i])} for i in range(8)]
    r_bat = client.post("/v1/tabular/predict/batch", json={"instances": batch_rows})
    r_bat_empty = client.post("/v1/tabular/predict/batch", json={"instances": []})
    checks.append(("POST /v1/tabular/predict/batch", r_bat.status_code == 200 and r_bat.get_json()["count"] == 8 and r_bat_empty.status_code == 422, f"count={r_bat.get_json()['count']}"))

    # 4. Vision multipart upload, RGBA->L, canvas centering, inverted scan, error guards & binary PNG output
    c7 = Image.new("L", (196, 196), 0)
    ImageDraw.Draw(c7).line([(45, 42), (150, 42), (82, 160)], fill=255, width=18)
    b_c7 = io.BytesIO(); c7.save(b_c7, format="PNG")
    c0_inv = Image.new("L", (196, 196), 255)
    ImageDraw.Draw(c0_inv).ellipse([45, 35, 150, 160], outline=0, width=16)
    b_c0 = io.BytesIO(); c0_inv.save(b_c0, format="PNG")

    r_vis = client.post("/v1/vision/predict", data={"image": (io.BytesIO(valid_png), "digit.png")}, content_type="multipart/form-data")
    r_c7 = client.post("/v1/vision/predict", data={"image": (io.BytesIO(b_c7.getvalue()), "c7.png")}, content_type="multipart/form-data")
    r_c0 = client.post("/v1/vision/predict", data={"image": (io.BytesIO(b_c0.getvalue()), "c0.png")}, content_type="multipart/form-data")
    r_vis_bad = client.post("/v1/vision/predict", data={"image": (io.BytesIO(b"not-png"), "fake.png")}, content_type="multipart/form-data")
    r_vis_413 = client.post("/v1/vision/predict", data={"image": (io.BytesIO(b"0" * (600 * 1024)), "huge.png")}, content_type="multipart/form-data")
    r_ann = client.post("/v1/vision/annotate", data={"image": (io.BytesIO(valid_png), "digit.png")}, content_type="multipart/form-data")
    ann_img = Image.open(io.BytesIO(r_ann.data)) if r_ann.status_code == 200 else None
    vis_acc_val = reg.vision_meta["test_accuracy"]
    checks.append((
        "POST /v1/vision/predict (MNIST+Canvas+Inv)",
        r_vis.status_code == 200 and r_c7.get_json()["predicted_class"] == "7" and r_c0.get_json()["predicted_class"] == "0" and vis_acc_val >= 0.99 and r_vis_bad.status_code == 400 and r_vis_413.status_code == 413,
        f"acc={vis_acc_val*100:.2f}% mnist={r_vis.get_json()['predicted_class']}(true {vis_te_y[0]}) c7={r_c7.get_json()['predicted_class']} c0_inv={r_c0.get_json()['predicted_class']}",
    ))
    checks.append((
        "POST /v1/vision/annotate PNG stream",
        r_ann.status_code == 200 and r_ann.mimetype == "image/png" and ann_img is not None and ann_img.size == (140, 140),
        f"size={ann_img.size if ann_img else None}",
    ))

    # 5. Async 202 Accepted job queue
    r_202 = client.post("/v1/jobs", json={"instances": batch_rows[:4]})
    job_info = r_202.get_json()
    job_done = None
    for _ in range(30):
        poll = client.get(job_info["status_url"]).get_json()
        if poll["status"] == "completed":
            job_done = poll
            break
        time.sleep(0.01)
    checks.append((
        "POST /v1/jobs (202) + poll completed",
        r_202.status_code == 202 and job_done is not None and job_done["count"] == 4,
        f"job_id={job_info['job_id']}",
    ))

    # 6. Drift monitoring & Prometheus /metrics
    r_dr_ok = client.post("/v1/tabular/drift", json={"mean_radius_values": x_tab_test[:, 0].tolist()})
    r_dr_bad = client.post("/v1/tabular/drift", json={"mean_radius_values": (x_tab_test[:, 0] * 1.3 + 3.0).tolist()})
    r_met = client.get("/metrics")
    met_txt = r_met.data.decode("utf-8")
    checks.append((
        "POST /v1/tabular/drift (PSI + KS)",
        r_dr_ok.status_code == 200 and r_dr_ok.get_json()["status"] == "stable" and r_dr_bad.get_json()["status"] == "critical",
        f"healthy_psi={r_dr_ok.get_json()['psi']} drifted_psi={r_dr_bad.get_json()['psi']}",
    ))
    checks.append((
        "GET /metrics Prometheus scrape",
        r_met.status_code == 200 and "http_requests_total" in met_txt and "inference_latency_ms_bucket" in met_txt,
        f"bytes={len(met_txt)}",
    ))

    # 7. Shared Exported Model Catalog (/v1/models)
    r_cat = client.get("/v1/models")
    cat_json = r_cat.get_json()
    cat_ok = r_cat.status_code == 200 and isinstance(cat_json.get("models"), list)
    cat_detail = f"count={cat_json.get('count', 0)}"
    if cat_json.get("count", 0) > 0:
        sample_id = cat_json["models"][0]["model_id"]
        r_det = client.get(f"/v1/models/{sample_id}")
        det_json = r_det.get_json()
        ex_in = det_json["examples"][0]["input"]
        r_cpred = client.post(f"/v1/models/{sample_id}/predict", json=ex_in)
        r_c404 = client.get("/v1/models/nonexistent_model_xyz")
        cat_ok = cat_ok and r_det.status_code == 200 and r_cpred.status_code == 200 and r_c404.status_code == 404
        cat_detail = f"count={cat_json['count']} sample={sample_id}->200 404=ok"
    checks.append(("Shared Catalog /v1/models explorer & predict", cat_ok, cat_detail))

    print("\n" + "=" * 86)
    print(f"{'Flask ML/DL Template Self-Test Case':<44} | {'Result':<8} | {'Details'}")
    print("-" * 86)
    passed = 0
    for label, ok, detail in checks:
        passed += int(ok)
        print(f"{label:<44} | {'✅ PASS' if ok else '❌ FAIL':<8} | {detail}")
    print("=" * 86)
    print(f"Summary: {passed}/{len(checks)} integration checks passed.")
    test_app.extensions["state"].executor.shutdown(wait=True)
    unready_app.extensions["state"].executor.shutdown(wait=True)
    if passed != len(checks):
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Flask ML & DL Deployment Template Runner")
    parser.add_argument("--mode", choices=["serve", "test", "export"], default="serve",
                        help="Run mode: 'test' runs integration suite, 'export' builds artifacts, 'serve' starts HTTP server.")
    parser.add_argument("--server", choices=["waitress", "flask"], default="waitress",
                        help="WSGI server to use in 'serve' mode (default: waitress).")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (use 0.0.0.0 inside containers).")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000).")
    parser.add_argument("--threads", type=int, default=4, help="Waitress worker thread pool size.")
    parser.add_argument("--env", choices=["production", "development", "testing"], default="production",
                        help="Config environment profile.")
    parser.add_argument("--force-export", action="store_true", help="Force re-training and re-exporting artifacts.")
    args = parser.parse_args()

    if args.mode == "export":
        cfg_cls = CONFIG_MAP[args.env]
        paths = ensure_exported_artifacts(cfg_cls.MODEL_DIR, cfg_cls.MNIST_DATA_ROOT, force=True if args.force_export else False)
        print("📦 Exported artifacts ready:")
        for k, v in paths.items():
            print(f"   • {k:<15}: {v}")
        return

    if args.mode == "test":
        run_self_tests()
        return

    app = create_app(args.env, auto_export=True, load_models=True)
    if args.server == "waitress":
        import waitress
        print(f"🚀 Serving Flask ML/DL API via Waitress WSGI on http://{args.host}:{args.port} (threads={args.threads})")
        waitress.serve(app, host=args.host, port=args.port, threads=args.threads)
    else:
        print(f"🔧 Serving Flask ML/DL API via Flask dev server (--no-reload) on http://{args.host}:{args.port}")
        app.run(host=args.host, port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
