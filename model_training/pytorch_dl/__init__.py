"""PyTorch deep learning model training scripts (MLP, MNIST Perceptron/DeepMLP/CNN, RNN/BiLSTM)."""

from .mnist_cnn import MODEL_ID as PYTORCH_MNIST_CNN_MODEL_ID
from .mnist_cnn import train_and_export as train_mnist_cnn
from .mnist_deep_mlp import MODEL_ID as PYTORCH_MNIST_DEEP_MLP_MODEL_ID
from .mnist_deep_mlp import train_and_export as train_mnist_deep_mlp
from .mnist_perceptron import MODEL_ID as PYTORCH_MNIST_PERCEPTRON_MODEL_ID
from .mnist_perceptron import train_and_export as train_mnist_perceptron
from .sentiment_bilstm import MODEL_ID as PYTORCH_BILSTM_MODEL_ID
from .sentiment_bilstm import train_and_export as train_sentiment_bilstm
from .sentiment_rnn import MODEL_ID as PYTORCH_RNN_MODEL_ID
from .sentiment_rnn import train_and_export as train_sentiment_rnn
from .tabular_mlp import MODEL_ID as PYTORCH_TABULAR_MLP_MODEL_ID
from .tabular_mlp import train_and_export as train_tabular_mlp

__all__ = [
    "PYTORCH_BILSTM_MODEL_ID",
    "PYTORCH_MNIST_CNN_MODEL_ID",
    "PYTORCH_MNIST_DEEP_MLP_MODEL_ID",
    "PYTORCH_MNIST_PERCEPTRON_MODEL_ID",
    "PYTORCH_RNN_MODEL_ID",
    "PYTORCH_TABULAR_MLP_MODEL_ID",
    "train_mnist_cnn",
    "train_mnist_deep_mlp",
    "train_mnist_perceptron",
    "train_sentiment_bilstm",
    "train_sentiment_rnn",
    "train_tabular_mlp",
]
