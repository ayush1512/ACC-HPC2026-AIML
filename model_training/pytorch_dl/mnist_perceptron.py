"""PyTorch Single-Layer MNIST Perceptron (784 -> 10 Linear) training and ONNX/OpenVINO export."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli
from ._helpers import build_mnist_examples, train_torch_mnist

MODEL_ID = "mnist_perceptron"


class MNISTPerceptron(nn.Module):
    """Single linear projection mapping 784 pixels directly to 10 digit logits."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(784, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train PyTorch MNISTPerceptron and export TorchScript, state_dict, ONNX, and OpenVINO IR."""
    model = MNISTPerceptron()
    model, data, acc, probs = train_torch_mnist(
        model, flatten_input=True, epochs=5, batch_size=256, lr=3e-3
    )

    examples = build_mnist_examples(
        data,
        probs,
        note="Linear baseline on flattened 28x28 pixels; exported to TorchScript, ONNX, and OpenVINO IR.",
    )
    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="PyTorch Single-Layer Perceptron (784 -> 10)",
        category="pytorch_dl",
        task_type="vision_classification",
        framework="pytorch",
        input_kind="vision_28x28",
        class_names=data["class_names"],
        input_shape=[1, 784],
        flatten_input=True,
        torch_example_input=torch.randn(1, 784, dtype=torch.float32),
        examples=examples,
        metrics={"accuracy": round(acc, 4), "epochs": 5, "dataset_source": data["source"]},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
