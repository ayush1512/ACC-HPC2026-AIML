"""PyTorch Spatial MNIST CNN (Conv2d + BatchNorm + MaxPool) training and ONNX/OpenVINO export."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli
from ._helpers import build_mnist_examples, train_torch_mnist

MODEL_ID = "mnist_cnn"


class MNISTCNN(nn.Module):
    """Compact spatial convolutional network for 28x28 grayscale digits."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train PyTorch MNISTCNN and export TorchScript, state_dict, ONNX, and OpenVINO IR."""
    model = MNISTCNN()
    model, data, acc, probs = train_torch_mnist(
        model, flatten_input=False, epochs=4, batch_size=256, lr=1.5e-3
    )

    examples = build_mnist_examples(
        data,
        probs,
        note="Preserves 2D spatial neighborhood (1x28x28 NCHW) for translation-robust digit classification.",
    )
    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="PyTorch Convolutional Neural Network (2x Conv2d + BN + MaxPool)",
        category="pytorch_dl",
        task_type="vision_classification",
        framework="pytorch",
        input_kind="vision_28x28",
        class_names=data["class_names"],
        input_shape=[1, 1, 28, 28],
        flatten_input=False,
        torch_example_input=torch.randn(1, 1, 28, 28, dtype=torch.float32),
        examples=examples,
        metrics={"accuracy": round(acc, 4), "epochs": 4, "dataset_source": data["source"]},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
