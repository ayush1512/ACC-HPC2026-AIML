"""Shared PyTorch training and example builders for vision & sequence algorithm scripts."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

from ..datasets import SEED, load_mnist_arrays


def pick_device() -> torch.device:
    """Select CUDA GPU if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_torch_mnist(
    model: nn.Module,
    *,
    flatten_input: bool,
    epochs: int = 4,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> tuple[nn.Module, dict[str, np.ndarray], float, np.ndarray]:
    """Train a PyTorch MNIST classifier on normalized [0..1] digits and return test predictions."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = pick_device()
    data = load_mnist_arrays()

    X_train = data["X_train_u8"].astype(np.float32) / 255.0
    X_test = data["X_test_u8"].astype(np.float32) / 255.0
    if flatten_input:
        X_train_t = torch.from_numpy(X_train.reshape(-1, 784))
        X_test_t = torch.from_numpy(X_test.reshape(-1, 784))
    else:
        X_train_t = torch.from_numpy(X_train[:, None, :, :])
        X_test_t = torch.from_numpy(X_test[:, None, :, :])

    y_train_t = torch.from_numpy(data["y_train"].astype(np.int64))
    loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model = model.cpu().eval()
    with torch.inference_mode():
        logits = model(X_test_t)
        probs = torch.softmax(logits, dim=1).numpy()
    acc = float(accuracy_score(data["y_test"], np.argmax(probs, axis=1)))
    return model, data, acc, probs


def build_mnist_examples(data: dict, probs: np.ndarray, note: str, digits: tuple[int, ...] = (7, 2, 0)) -> list[dict]:
    """Pick representative MNIST test samples (digits 7, 2, 0) as JSON-serializable 28x28 grids."""
    y_test = data["y_test"]
    examples = []
    for i, target_digit in enumerate(digits, start=1):
        idx = int(np.where(y_test == target_digit)[0][0])
        pred_digit = int(np.argmax(probs[idx]))
        examples.append({
            "name": f"Example {i}: Handwritten MNIST digit '{target_digit}'",
            "note": note,
            "input": {"pixels": data["X_test_u8"][idx].astype(int).tolist()},
            "expected_output": {
                "predicted_class": str(pred_digit),
                "confidence": round(float(probs[idx][pred_digit]), 4),
            },
        })
    return examples


def train_torch_sequence(
    model: nn.Module,
    data: dict,
    *,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 4e-3,
) -> tuple[nn.Module, float, np.ndarray]:
    """Train a PyTorch sequence sentiment classifier and return test probabilities."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    X_train_t = torch.from_numpy(data["X_train"].astype(np.int64))
    y_train_t = torch.from_numpy(data["y_train"].astype(np.int64))
    X_test_t = torch.from_numpy(data["X_test"].astype(np.int64))

    loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        probs = torch.softmax(model(X_test_t), dim=1).numpy()
    acc = float(accuracy_score(data["y_test"], np.argmax(probs, axis=1)))
    return model, acc, probs


def build_sentiment_examples(data: dict, probs: np.ndarray, note: str) -> list[dict]:
    """Pick positive and negative review examples from `load_sentiment_sequences`."""
    y_test = data["y_test"]
    pos_idx = int(np.where(y_test == 1)[0][0])
    neg_idx = int(np.where(y_test == 0)[0][0])
    pos2_idx = int(np.where(y_test == 1)[0][1])
    examples = []
    for i, idx in enumerate([pos_idx, neg_idx, pos2_idx], start=1):
        pred_idx = int(np.argmax(probs[idx]))
        text = data["texts_test"][idx]
        examples.append({
            "name": f"Example {i}: Review sentiment (true={data['class_names'][int(y_test[idx])]})",
            "note": note,
            "input": {"text": text},
            "expected_output": {
                "prediction": pred_idx,
                "label": data["class_names"][pred_idx],
                "confidence": round(float(probs[idx][pred_idx]), 4),
            },
        })
    return examples
