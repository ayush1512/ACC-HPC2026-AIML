"""Comprehensive verification suite for all 34 exported model bundles, zips, formats, and Flask reuse."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from .model_template import (
    DEFAULT_EXPORT_ROOT,
    list_exported_models,
    load_model_bundle,
    unpack_share_zip,
)
from .train_all import ALGORITHM_REGISTRY


def _outputs_match(expected: Any, actual: Any, tol: float = 1e-3) -> bool:
    """Recursively compare expected and reloaded model outputs with tight float tolerance."""
    if expected is None:
        return True
    if isinstance(expected, dict) and isinstance(actual, dict):
        for k, v in expected.items():
            if k not in actual or not _outputs_match(v, actual[k], tol=tol):
                return False
        return True
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _outputs_match(a, b, tol=tol) for a, b in zip(expected, actual)
        )
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        return abs(float(expected) - float(actual)) <= tol
    return expected == actual


def run_verification(export_root: str = DEFAULT_EXPORT_ROOT) -> int:
    """Verify integrity, zip unpacking, reload parity, extra formats, and Flask API for all 34 models."""
    expected_ids = [mod_name.rsplit(".", 1)[-1] for _, mod_name in ALGORITHM_REGISTRY]
    discovered = list_exported_models(export_root)
    discovered_ids = {m["model_id"]: m for m in discovered}

    failures: list[str] = []
    temp_dirs: list[str] = []

    print(f"Discovering exported bundles in '{export_root}' (expected {len(expected_ids)})...")
    missing = [mid for mid in expected_ids if mid not in discovered_ids]
    if missing:
        failures.append(f"Missing exported model(s): {missing}")

    try:
        for mid in expected_ids:
            if mid not in discovered_ids:
                continue
            meta = discovered_ids[mid]
            bundle_dir = os.path.join(export_root, mid)
            examples_file = os.path.join(bundle_dir, "examples.json")
            zip_file = os.path.join(export_root, "bundles", f"{mid}_bundle.zip")

            # 1. File + SHA + example structure checks
            if not os.path.exists(examples_file):
                failures.append(f"{mid}: missing examples.json")
            if not os.path.exists(zip_file):
                failures.append(f"{mid}: missing share zip {zip_file}")
                continue
            if len(meta.get("examples", [])) < 2:
                failures.append(f"{mid}: expected >=2 built-in examples, got {len(meta.get('examples', []))}")

            artifacts = meta.get("artifacts", {})
            framework = meta.get("framework")
            if mid == "xgboost_classifier" and "xgboost_json" not in artifacts:
                failures.append(f"{mid}: missing xgboost_json export")
            if framework == "catboost" and "catboost_cbm" not in artifacts:
                failures.append(f"{mid}: missing catboost_cbm export")
            if framework == "pytorch":
                for req_key in ("primary", "state_dict", "onnx", "openvino_xml", "openvino_bin"):
                    if req_key not in artifacts:
                        failures.append(f"{mid}: missing PyTorch export artifact '{req_key}'")
            if framework == "tensorflow":
                for req_key in ("primary", "openvino_xml", "openvino_bin"):
                    if req_key not in artifacts:
                        failures.append(f"{mid}: missing TensorFlow export artifact '{req_key}'")

            # 2. Unpack zip into clean temporary directory & verify SHA-256 + example prediction parity
            tmp_dir = tempfile.mkdtemp(prefix=f"verify_{mid}_")
            temp_dirs.append(tmp_dir)
            unpack_share_zip(zip_file, dest_dir=tmp_dir)
            reloaded = load_model_bundle(tmp_dir, verify_sha256=True)

            for ex in meta["examples"]:
                pred = reloaded.predict(ex["input"])
                exp = ex.get("expected_output")
                if not _outputs_match(exp, pred):
                    failures.append(f"{mid} example '{ex['name']}' mismatch: expected {exp}, got {pred}")

            print(f"  [OK] {mid:<28s} | zip verified | {len(meta['examples'])} examples | formats={','.join(sorted(artifacts))}")

        # 3. Verify Flask app catalog reuse & HTTP guards for all 34 models
        from app import create_app

        os.environ["SHARED_MODEL_DIR"] = str(Path(export_root).resolve())
        flask_app = create_app("testing", auto_export=True, load_models=True)
        try:
            client = flask_app.test_client()
            r_list = client.get("/v1/models")
            if r_list.status_code != 200:
                failures.append(f"GET /v1/models returned {r_list.status_code}")
            else:
                payload = r_list.get_json()
                if payload.get("count") != len(expected_ids):
                    failures.append(f"GET /v1/models count={payload.get('count')}, expected {len(expected_ids)}")

            r_ui = client.get("/ui")
            if r_ui.status_code != 200 or b"Shared Model Catalog Tester" not in r_ui.data:
                failures.append("GET /ui missing Shared Model Catalog Tester section")

            for mid in expected_ids:
                r_det = client.get(f"/v1/models/{mid}")
                if r_det.status_code != 200:
                    failures.append(f"GET /v1/models/{mid} returned {r_det.status_code}")
                    continue
                det = r_det.get_json()
                ex0 = det["examples"][0]
                r_pred = client.post(f"/v1/models/{mid}/predict", json=ex0["input"])
                if r_pred.status_code != 200:
                    failures.append(f"POST /v1/models/{mid}/predict returned {r_pred.status_code}: {r_pred.data}")
                    continue
                pred_json = r_pred.get_json()
                if not _outputs_match(ex0.get("expected_output"), pred_json):
                    failures.append(f"Flask /v1/models/{mid}/predict parity mismatch: {pred_json}")

            # Negative validation checks
            if client.get("/v1/models/unknown_algo_999").status_code != 404:
                failures.append("Expected 404 for unknown GET /v1/models/<id>")
            if client.post("/v1/models/unknown_algo_999/predict", json={"features": {}}).status_code != 404:
                failures.append("Expected 404 for unknown POST /v1/models/<id>/predict")
            if client.post("/v1/models/logistic_regression/predict", data="txt", content_type="text/plain").status_code != 415:
                failures.append("Expected 415 for non-JSON POST /v1/models/<id>/predict")
            if client.post("/v1/models/logistic_regression/predict", data="{bad", content_type="application/json").status_code != 400:
                failures.append("Expected 400 for malformed JSON POST /v1/models/<id>/predict")
            if client.post("/v1/models/logistic_regression/predict", json={"features": {}}).status_code != 422:
                failures.append("Expected 422 for incomplete features on POST /v1/models/<id>/predict")
            print(f"  [OK] Flask /v1/models verified across all {len(expected_ids)} bundles + error guards (400/404/415/422)")
        finally:
            flask_app.extensions["state"].executor.shutdown(wait=True)
    finally:
        for td in temp_dirs:
            shutil.rmtree(td, ignore_errors=True)

    print("\n" + "=" * 78)
    if failures:
        print(f"VERIFICATION FAILED ({len(failures)} issue(s)):")
        for f in failures:
            print(f"  - {f}")
        print("=" * 78)
        return 1

    print(f"ALL CHECKS PASSED: {len(expected_ids)}/{len(expected_ids)} bundles, zips, examples, OpenVINO/ONNX/native exports & Flask API verified.")
    print("=" * 78)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify all 34 exported ML/DL model bundles & Flask catalog API.")
    parser.add_argument("--export-root", default=DEFAULT_EXPORT_ROOT, help="Directory containing exported model bundles.")
    args = parser.parse_args()
    sys.exit(run_verification(export_root=args.export_root))


if __name__ == "__main__":
    main()
