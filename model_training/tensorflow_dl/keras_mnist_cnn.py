"""TensorFlow Keras Spatial MNIST CNN (Conv2D + MaxPooling2D, NHWC) training and export."""

from __future__ import annotations

from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli
from ..pytorch_dl._helpers import build_mnist_examples
from ._helpers import train_keras_mnist

MODEL_ID = "keras_mnist_cnn"


def _build_cnn():
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(16, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(10, activation="softmax"),
    ])


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train Keras NHWC Conv2D MNIST classifier and export `.keras` + OpenVINO IR."""
    model, data, acc, probs = train_keras_mnist(_build_cnn, flatten_input=False, epochs=4, batch_size=256)
    examples = build_mnist_examples(
        data,
        probs,
        note="Keras NHWC (28, 28, 1) CNN; unified loader transposes NCHW test grids automatically.",
    )
    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="TensorFlow / Keras Spatial CNN (2x Conv2D + MaxPooling2D)",
        category="tensorflow_dl",
        task_type="vision_classification",
        framework="tensorflow",
        input_kind="vision_28x28",
        class_names=data["class_names"],
        input_shape=[1, 28, 28, 1],
        flatten_input=False,
        examples=examples,
        metrics={"accuracy": round(acc, 4), "epochs": 4, "dataset_source": data["source"]},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
