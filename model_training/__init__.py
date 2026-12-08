"""Unified model training scripts, conversion template, and reusable deployment bundles."""

import os
import tempfile
import warnings


def _ensure_writable_dir(env_key: str, fallback_name: str) -> None:
    target = os.environ.get(env_key)
    if target:
        try:
            os.makedirs(target, exist_ok=True)
            probe = os.path.join(target, ".write_probe")
            with open(probe, "w", encoding="utf-8") as fh:
                fh.write("ok")
            os.remove(probe)
            return
        except OSError:
            pass
    fallback = os.path.join(tempfile.gettempdir(), fallback_name)
    os.makedirs(fallback, exist_ok=True)
    os.environ[env_key] = fallback


_ensure_writable_dir("TORCHINDUCTOR_CACHE_DIR", "torch_inductor_cache")
_ensure_writable_dir("TRITON_CACHE_DIR", "triton_cache")
_ensure_writable_dir("KERAS_HOME", "keras_home")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CI", "true")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from model_training.model_template import (  # noqa: E402
    AprioriRecommenderAdapter,
    CatBoostDataFrameAdapter,
    DBSCANRadiusAdapter,
    KNNEmbeddingAdapter,
    ModelBundle,
    NearestCentroidAdapter,
    export_model_bundle,
    list_exported_models,
    load_model_bundle,
    package_share_zip,
    run_standard_script_cli,
    sha256_file,
    unpack_share_zip,
)

__all__ = [
    "AprioriRecommenderAdapter",
    "CatBoostDataFrameAdapter",
    "DBSCANRadiusAdapter",
    "KNNEmbeddingAdapter",
    "ModelBundle",
    "NearestCentroidAdapter",
    "export_model_bundle",
    "list_exported_models",
    "load_model_bundle",
    "package_share_zip",
    "run_standard_script_cli",
    "sha256_file",
    "unpack_share_zip",
]
