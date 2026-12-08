"""TensorFlow Keras Sentiment LSTM (Embedding + LSTM) training and standardized export."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score

from ..datasets import SEED, load_sentiment_sequences
from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli
from ..pytorch_dl._helpers import build_sentiment_examples

MODEL_ID = "keras_sentiment_lstm"


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train a Keras Embedding + LSTM sentiment classifier and export `.keras` + vocab bundle."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(SEED)
    data = load_sentiment_sequences(max_len=10)
    vocab = data["vocab"]
    max_len = int(data["max_len"])

    X_train = data["X_train"].astype(np.int32)
    X_test = data["X_test"].astype(np.int32)
    y_train = data["y_train"].astype(np.int32)
    y_test = data["y_test"].astype(np.int32)

    model = keras.Sequential([
        layers.Input(shape=(max_len,), dtype="int32"),
        layers.Embedding(input_dim=len(vocab), output_dim=32),
        layers.LSTM(32),
        layers.Dense(2, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.006),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(X_train, y_train, epochs=25, batch_size=32, verbose=0)

    probs = model.predict(X_test, verbose=0)
    acc = float(accuracy_score(y_test, np.argmax(probs, axis=1)))

    examples = build_sentiment_examples(
        data,
        probs,
        note="Keras Embedding + LSTM tokenized via saved `vocab.json` (max_len=10).",
    )
    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="TensorFlow / Keras Sequence Classifier (Embedding + LSTM)",
        category="tensorflow_dl",
        task_type="sequence_classification",
        framework="tensorflow",
        input_kind="text",
        class_names=data["class_names"],
        input_shape=[1, max_len],
        vocab=vocab,
        max_len=max_len,
        examples=examples,
        metrics={"accuracy": round(acc, 4), "vocab_size": len(vocab), "max_len": max_len},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
