"""PyTorch Tabular MLP Classifier (Iris 4->32->16->3) with TorchScript + ONNX + OpenVINO IR export."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ..datasets import SEED, load_iris_split
from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "tabular_mlp"


class TabularMLP(nn.Module):
    """3-layer Multi-Layer Perceptron returning 3-class logits."""

    def __init__(self, in_dim: int = 4, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _row_to_features(row: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    return {name: round(float(val), 4) for name, val in zip(feature_names, row)}


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train PyTorch TabularMLP on Iris and export TorchScript + state_dict + ONNX + OpenVINO IR."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    data = load_iris_split()
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_s), torch.from_numpy(y_train.astype(np.int64))),
        batch_size=16,
        shuffle=True,
    )

    model = TabularMLP(in_dim=X_train.shape[1], num_classes=len(data["class_names"]))
    opt = torch.optim.Adam(model.parameters(), lr=0.015)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(80):
        for xb, yb in loader:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(X_test_s))
        preds = logits.argmax(dim=1).numpy()
        probs_all = torch.softmax(logits, dim=1).numpy()
    acc = float(accuracy_score(y_test, preds))

    examples = []
    for cls_idx in range(3):
        idx = int(np.where(y_test == cls_idx)[0][0])
        pred_idx = int(preds[idx])
        examples.append({
            "name": f"Example {cls_idx + 1}: Iris specimen (true={data['class_names'][cls_idx]})",
            "note": "Exports TorchScript, state_dict, StandardScaler, ONNX, and static OpenVINO IR.",
            "input": {"features": _row_to_features(X_test[idx], data["feature_names"])},
            "expected_output": {
                "prediction": pred_idx,
                "label": data["class_names"][pred_idx],
                "confidence": round(float(probs_all[idx][pred_idx]), 4),
            },
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="PyTorch Tabular MLP (4 -> 32 -> 16 -> 3)",
        category="pytorch_dl",
        task_type="classification",
        framework="pytorch",
        input_kind="tabular",
        feature_names=data["feature_names"],
        class_names=data["class_names"],
        input_shape=[1, int(X_train.shape[1])],
        scaler=scaler,
        torch_example_input=torch.randn(1, int(X_train.shape[1]), dtype=torch.float32),
        examples=examples,
        metrics={"accuracy": round(acc, 4), "epochs": 80},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
