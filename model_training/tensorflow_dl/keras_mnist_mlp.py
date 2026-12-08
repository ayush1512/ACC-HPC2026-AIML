"""TensorFlow Keras Flattened MNIST MLP (784 -> 256 -> 128 -> 10) training and export."""

from __future__ import annotations

from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli
from ..pytorch_dl._helpers import build_mnist_examples
from ._helpers import train_keras_mnist

MODEL_ID = "keras_mnist_mlp"


def _build_mlp():
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(10, activation="softmax"),
    ])


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train Keras Dense MNIST MLP and export `.keras` + OpenVINO IR bundle."""
    model, data, acc, probs = train_keras_mnist(_build_mlp, flatten_input=True, epochs=5, batch_size=256)
    examples = build_mnist_examples(
        data,
        probs,
        note="Flattened 784-pixel Keras MLP saved as `model.keras` with OpenVINO IR export.",
    )
    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="TensorFlow / Keras Deep MLP (784 -> 256 -> 128 -> 10)",
        category="tensorflow_dl",
        task_type="vision_classification",
        framework="tensorflow",
        input_kind="vision_28x28",
        class_names=data["class_names"],
        input_shape=[1, 784],
        flatten_input=True,
        examples=examples,
        metrics={"accuracy": round(acc, 4), "epochs": 5, "dataset_source": data["source"]},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
