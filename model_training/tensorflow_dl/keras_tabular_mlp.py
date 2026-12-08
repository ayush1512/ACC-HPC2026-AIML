"""TensorFlow Keras Tabular MLP (Iris 4->32->16->3) training and .keras + OpenVINO IR export."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from ..datasets import SEED, load_iris_split
from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "keras_tabular_mlp"


def _row_to_features(row: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    return {name: round(float(val), 4) for name, val in zip(feature_names, row)}


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train a Keras Sequential MLP on Iris measurements and export `.keras` + OpenVINO IR."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(SEED)
    data = load_iris_split()
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)

    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(len(data["class_names"]), activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.015),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(X_train_s, y_train, epochs=60, batch_size=16, verbose=0)

    probs = model.predict(X_test_s, verbose=0)
    acc = float(accuracy_score(y_test, np.argmax(probs, axis=1)))

    examples = []
    for cls_idx in range(3):
        idx = int(np.where(y_test == cls_idx)[0][0])
        pred_idx = int(np.argmax(probs[idx]))
        examples.append({
            "name": f"Example {cls_idx + 1}: Iris specimen (true={data['class_names'][cls_idx]})",
            "note": "Exports Keras 3 `.keras` archive + StandardScaler + OpenVINO IR.",
            "input": {"features": _row_to_features(X_test[idx], data["feature_names"])},
            "expected_output": {
                "prediction": pred_idx,
                "label": data["class_names"][pred_idx],
                "confidence": round(float(probs[idx][pred_idx]), 4),
            },
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="TensorFlow / Keras Tabular MLP (4 -> 32 -> 16 -> 3)",
        category="tensorflow_dl",
        task_type="classification",
        framework="tensorflow",
        input_kind="tabular",
        feature_names=data["feature_names"],
        class_names=data["class_names"],
        input_shape=[1, int(X_train.shape[1])],
        scaler=scaler,
        examples=examples,
        metrics={"accuracy": round(acc, 4), "epochs": 60},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
