"""PyTorch Vanilla Sentiment RNN (Embedding + Elman RNN) training and standardized export."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..datasets import load_sentiment_sequences
from ..model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli
from ._helpers import build_sentiment_examples, train_torch_sequence

MODEL_ID = "sentiment_rnn"


class SentimentRNN(nn.Module):
    """Token embedding + Vanilla Elman RNN sequence classifier."""

    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 32, num_classes: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(self.emb(x))
        pooled = out.mean(dim=1)
        return self.fc(pooled)


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Train SentimentRNN on tokenized reviews and export TorchScript + vocab + ONNX/OpenVINO."""
    data = load_sentiment_sequences(max_len=10)
    vocab = data["vocab"]
    max_len = int(data["max_len"])

    model = SentimentRNN(vocab_size=len(vocab), embed_dim=32, hidden_dim=32, num_classes=2)
    model, acc, probs = train_torch_sequence(model, data, epochs=25, batch_size=32, lr=4e-3)

    examples = build_sentiment_examples(
        data,
        probs,
        note="Tokenizes input string using saved `vocab.json` padded/truncated to max_len=10.",
    )
    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="PyTorch Sequence Classifier (Embedding + Vanilla RNN)",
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
