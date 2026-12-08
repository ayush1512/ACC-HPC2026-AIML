"""Shared Keras vision training helper with deterministic seeding."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score

from ..datasets import SEED, load_mnist_arrays


def train_keras_mnist(
    build_model_fn,
    *,
    flatten_input: bool,
    epochs: int = 4,
    batch_size: int = 256,
):
    """Compile and fit a Keras MNIST classifier on [0..1] pixels and evaluate accuracy."""
    import tensorflow as tf  # Imported after package __init__ configures TF/KERAS env vars

    tf.keras.utils.set_random_seed(SEED)
    data = load_mnist_arrays()

    X_train = data["X_train_u8"].astype(np.float32) / 255.0
    X_test = data["X_test_u8"].astype(np.float32) / 255.0
    if flatten_input:
        X_train_in = X_train.reshape(-1, 784)
        X_test_in = X_test.reshape(-1, 784)
    else:
        X_train_in = X_train[:, :, :, None]
        X_test_in = X_test[:, :, :, None]

    y_train = data["y_train"].astype(np.int32)
    y_test = data["y_test"].astype(np.int32)

    model = build_model_fn()
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(X_train_in, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
    probs = model.predict(X_test_in, batch_size=batch_size, verbose=0)
    acc = float(accuracy_score(y_test, np.argmax(probs, axis=1)))
    return model, data, acc, probs
