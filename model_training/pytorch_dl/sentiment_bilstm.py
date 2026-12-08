"""PyTorch Bidirectional Sentiment LSTM (Embedding + BiLSTM) training and standardized export."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..datasets import load_sentiment_sequences
from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli
from ._helpers import build_sentiment_examples, train_torch_sequence

MODEL_ID = "sentiment_bilstm"


class SentimentBiLSTM(nn.Module):
    """Bidirectional LSTM sequence classifier with mean-pooled bidirectional states."""

    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 32, num_classes: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(self.emb(x))
        pooled = out.mean(dim=1)
        return self.fc(pooled)


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train SentimentBiLSTM on tokenized reviews and export TorchScript + vocab + ONNX/OpenVINO."""
    data = load_sentiment_sequences(max_len=10)
    vocab = data["vocab"]
    max_len = int(data["max_len"])

    model = SentimentBiLSTM(vocab_size=len(vocab), embed_dim=32, hidden_dim=32, num_classes=2)
    model, acc, probs = train_torch_sequence(model, data, epochs=25, batch_size=32, lr=4e-3)

    examples = build_sentiment_examples(
        data,
        probs,
        note="Reads review forward and backward via BiLSTM; saved with `vocab.json`, ONNX, and OpenVINO IR.",
    )
    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="PyTorch Sequence Classifier (Embedding + Bidirectional LSTM)",
        category="pytorch_dl",
        task_type="sequence_classification",
        framework="pytorch",
        input_kind="text",
        class_names=data["class_names"],
        input_shape=[1, max_len],
        vocab=vocab,
        max_len=max_len,
        torch_example_input=torch.zeros((1, max_len), dtype=torch.long),
        examples=examples,
        metrics={"accuracy": round(acc, 4), "vocab_size": len(vocab), "max_len": max_len},
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
