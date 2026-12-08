"""Shared offline dataset loaders for all 34 per-algorithm training scripts."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import torchvision
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    load_wine,
    make_moons,
)
from sklearn.model_selection import train_test_split

SEED = 42


def load_diabetes_data(single_feature: bool = False) -> dict[str, Any]:
    """Load Diabetes regression dataset (single BMI feature or all 10 features)."""
    ds = load_diabetes(as_frame=True)
    df = ds.frame
    feature_names = ["bmi"] if single_feature else list(ds.feature_names)
    x = df[feature_names].to_numpy(dtype=np.float64)
    y = df["target"].to_numpy(dtype=np.float64)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.25, random_state=SEED)
    return {
        "X_train": x_tr,
        "X_test": x_te,
        "y_train": y_tr,
        "y_test": y_te,
        "feature_names": feature_names,
        "target_name": "disease_progression",
    }


def load_breast_cancer_split() -> dict[str, Any]:
    """Load Breast Cancer Wisconsin binary classification dataset (30 features)."""
    ds = load_breast_cancer()
    feature_names = [c.replace(" ", "_") for c in ds.feature_names]
    class_names = list(ds.target_names)
    x_tr, x_te, y_tr, y_te = train_test_split(
        ds.data, ds.target, test_size=0.25, stratify=ds.target, random_state=SEED
    )
    return {
        "X_train": x_tr,
        "X_test": x_te,
        "y_train": y_tr,
        "y_test": y_te,
        "feature_names": feature_names,
        "class_names": class_names,
    }


def load_iris_split() -> dict[str, Any]:
    """Load Iris 3-class classification/clustering dataset (4 features)."""
    ds = load_iris()
    feature_names = [
        c.replace(" (cm)", "").replace(" ", "_") for c in ds.feature_names
    ]
    class_names = list(ds.target_names)
    x_tr, x_te, y_tr, y_te = train_test_split(
        ds.data, ds.target, test_size=0.25, stratify=ds.target, random_state=SEED
    )
    return {
        "X_train": x_tr,
        "X_test": x_te,
        "y_train": y_tr,
        "y_test": y_te,
        "X_all": ds.data,
        "y_all": ds.target,
        "feature_names": feature_names,
        "class_names": class_names,
    }


def load_wine_split() -> dict[str, Any]:
    """Load Wine 3-class continuous dataset (13 features)."""
    ds = load_wine()
    feature_names = [c.replace("/", "_per_").replace(" ", "_") for c in ds.feature_names]
    class_names = list(ds.target_names)
    x_tr, x_te, y_tr, y_te = train_test_split(
        ds.data, ds.target, test_size=0.30, stratify=ds.target, random_state=SEED
    )
    return {
        "X_train": x_tr,
        "X_test": x_te,
        "y_train": y_tr,
        "y_test": y_te,
        "feature_names": feature_names,
        "class_names": class_names,
    }


def load_text_spam_corpus() -> dict[str, Any]:
    """Offline balanced SMS/Email Spam corpus for Multinomial & Bernoulli Naive Bayes."""
    spam_msgs = [
        "FREE prize winner claim cash bonus now",
        "Congratulations you won free cash lottery ticket click link",
        "URGENT claim your free gift voucher cash reward today",
        "Limited time offer win free bonus cash money now",
        "Click here to claim instant cash prize reward offer",
        "Exclusive free loan offer approved zero fee claim now",
        "Winner alert claim free phone and cash bonus today",
        "Free casino chips bonus win real money instant offer",
        "Urgent bank account alert verify free reward link now",
        "Congratulations free vacation voucher claim prize before midnight",
        "Win big cash jackpot free entry click link now",
        "Special offer cheap pills free shipping discount buy now",
    ]
    ham_msgs = [
        "Hey are we still meeting for lunch at noon today",
        "Please send the quarterly project report before Friday afternoon",
        "Can you review my pull request on the model pipeline",
        "Reminder dentist appointment tomorrow morning at nine thirty",
        "Let us schedule the architecture review meeting next Tuesday",
        "I uploaded the lecture notes and dataset to the shared folder",
        "Thanks for helping debug the server deployment yesterday",
        "Are you coming to the team dinner after work tonight",
        "The unit tests passed cleanly on the staging branch",
        "Could you bring your laptop charger to the conference room",
        "Dinner is ready let me know when you arrive home",
        "Meeting moved to room three zero two please bring slides",
    ]
    texts = spam_msgs + ham_msgs
    labels = np.array([1] * len(spam_msgs) + [0] * len(ham_msgs), dtype=np.int64)
    x_tr, x_te, y_tr, y_te = train_test_split(
        texts, labels, test_size=0.25, stratify=labels, random_state=SEED
    )
    return {
        "X_train": list(x_tr),
        "X_test": list(x_te),
        "y_train": y_tr,
        "y_test": y_te,
        "class_names": ["ham", "spam"],
    }


def load_moons_data() -> dict[str, Any]:
    """Load non-convex two-moons 2D dataset for DBSCAN clustering."""
    x, y = make_moons(n_samples=400, noise=0.08, random_state=SEED)
    return {
        "X": x,
        "y": y,
        "feature_names": ["x1", "x2"],
    }


def load_digits_split() -> dict[str, Any]:
    """Load 8x8 Handwritten Digits dataset (64 pixel features, 10 classes)."""
    ds = load_digits()
    feature_names = [f"px_{i}" for i in range(ds.data.shape[1])]
    x_tr, x_te, y_tr, y_te = train_test_split(
        ds.data, ds.target, test_size=0.25, stratify=ds.target, random_state=SEED
    )
    return {
        "X_train": x_tr,
        "X_test": x_te,
        "y_train": y_tr,
        "y_test": y_te,
        "feature_names": feature_names,
        "class_names": [str(i) for i in range(10)],
    }


def load_retail_transactions() -> list[list[str]]:
    """Offline grocery basket transactions for Apriori association rule mining."""
    base_baskets = [
        ["burger_patties", "burger_buns", "ketchup", "cheese"],
        ["burger_patties", "burger_buns", "ketchup", "fries"],
        ["burger_patties", "burger_buns", "ketchup", "soda"],
        ["burger_patties", "burger_buns", "cheese", "soda"],
        ["milk", "bread", "butter", "eggs"],
        ["milk", "bread", "butter", "jam"],
        ["milk", "bread", "eggs", "coffee"],
        ["pasta", "tomato_sauce", "garlic_bread", "parmesan"],
        ["pasta", "tomato_sauce", "garlic_bread", "olive_oil"],
        ["pasta", "tomato_sauce", "parmesan"],
        ["coffee", "sugar", "milk", "croissant"],
        ["coffee", "milk", "croissant"],
        ["chips", "soda", "salsa"],
        ["chips", "salsa", "guacamole"],
        ["burger_patties", "burger_buns", "ketchup"],
        ["milk", "cereal", "banana"],
        ["bread", "butter", "jam"],
        ["pasta", "tomato_sauce", "olive_oil"],
        ["coffee", "sugar", "croissant"],
        ["chips", "soda", "guacamole"],
    ]
    return base_baskets * 3


def load_customer_churn_categorical() -> dict[str, Any]:
    """Offline mixed numeric + categorical telecom customer churn dataset for CatBoost."""
    rng = np.random.default_rng(SEED)
    n = 600
    contracts = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.50, 0.25, 0.25])
    internet = rng.choice(["Fiber optic", "DSL", "No"], size=n, p=[0.50, 0.35, 0.15])
    payment = rng.choice(["Electronic check", "Credit card", "Bank transfer"], size=n, p=[0.45, 0.30, 0.25])
    tenure = rng.integers(1, 72, size=n)
    monthly = np.round(rng.uniform(25.0, 115.0, size=n), 2)
    tickets = rng.integers(0, 6, size=n)

    # Clear probabilistic churn rules so tree models learn authentic signal
    risk = (
        (contracts == "Month-to-month").astype(float) * 1.6
        + (internet == "Fiber optic").astype(float) * 0.7
        + (payment == "Electronic check").astype(float) * 0.8
        + (tickets >= 3).astype(float) * 1.1
        - (tenure / 36.0)
        + (monthly / 95.0)
        - 1.3
    )
    prob = 1.0 / (1.0 + np.exp(-risk))
    y = (prob > 0.50).astype(np.int64)

    df = pd.DataFrame({
        "ContractType": contracts,
        "InternetService": internet,
        "PaymentMethod": payment,
        "TenureMonths": tenure.astype(int),
        "MonthlyCharges": monthly.astype(float),
        "SupportTickets": tickets.astype(int),
    })
    cat_cols = ["ContractType", "InternetService", "PaymentMethod"]
    x_tr, x_te, y_tr, y_te = train_test_split(df, y, test_size=0.25, stratify=y, random_state=SEED)
    return {
        "X_train": x_tr.reset_index(drop=True),
        "X_test": x_te.reset_index(drop=True),
        "y_train": y_tr,
        "y_test": y_te,
        "feature_names": list(df.columns),
        "cat_features": cat_cols,
        "class_names": ["retained", "churned"],
    }


def load_mnist_arrays(data_root: str = "./data") -> dict[str, Any]:
    """Load offline MNIST digits (28x28 uint8), falling back to deterministic patterns if absent."""
    try:
        tr = torchvision.datasets.MNIST(root=data_root, train=True, download=False)
        te = torchvision.datasets.MNIST(root=data_root, train=False, download=False)
        return {
            "X_train_u8": tr.data.numpy(),
            "y_train": tr.targets.numpy(),
            "X_test_u8": te.data.numpy(),
            "y_test": te.targets.numpy(),
            "class_names": [str(i) for i in range(10)],
            "source": f"Offline MNIST ({data_root})",
        }
    except Exception:
        rng = np.random.default_rng(SEED)

        def _synth(n: int) -> tuple[np.ndarray, np.ndarray]:
            arr = np.zeros((n, 28, 28), dtype=np.uint8)
            ys = rng.integers(0, 10, size=n)
            for idx, lbl in enumerate(ys):
                r0, c0 = 4 + (lbl % 3) * 5, 4 + (lbl // 3) * 5
                arr[idx, r0 : r0 + 8, c0 : c0 + 8] = 220
            return arr, ys

        x_tr, y_tr = _synth(4000)
        x_te, y_te = _synth(1000)
        return {
            "X_train_u8": x_tr,
            "y_train": y_tr,
            "X_test_u8": x_te,
            "y_test": y_te,
            "class_names": [str(i) for i in range(10)],
            "source": "Synthetic MNIST fallback",
        }


def load_sentiment_sequences(max_len: int = 10) -> dict[str, Any]:
    """Offline sentiment classification corpus & vocabulary for RNN / LSTM models."""
    pos_templates = [
        "this movie is amazing and brilliant",
        "wonderful acting great story loved every scene",
        "fantastic direction outstanding performance best film",
        "superb visuals heartwarming story truly enjoyable",
        "great pace clever writing highly recommended",
        "loved the soundtrack brilliant cinematography awesome",
        "delightful comedy charming cast pure joy",
        "impressive depth powerful acting memorable ending",
    ]
    neg_templates = [
        "this movie is terrible and boring",
        "awful acting weak story hated every scene",
        "horrible direction dreadful performance worst film",
        "poor visuals dull story completely unwatchable",
        "slow pace lazy writing strongly disappointed",
        "hated the soundtrack terrible editing messy",
        "painful comedy annoying cast total waste",
        "shallow plot wooden acting forgettable ending",
    ]
    rng = np.random.default_rng(SEED)
    texts, labels = [], []
    for _ in range(25):
        for s in pos_templates:
            words = s.split()
            if rng.random() < 0.35 and len(words) > 4:
                words = words[:-1]
            texts.append(" ".join(words))
            labels.append(1)
        for s in neg_templates:
            words = s.split()
            if rng.random() < 0.35 and len(words) > 4:
                words = words[:-1]
            texts.append(" ".join(words))
            labels.append(0)

    vocab = {"<pad>": 0, "<unk>": 1}
    for sent in texts:
        for w in sent.lower().split():
            if w not in vocab:
                vocab[w] = len(vocab)

    def encode(sent: str) -> list[int]:
        tokens = [vocab.get(w, 1) for w in sent.lower().split()[:max_len]]
        return tokens + [0] * (max_len - len(tokens))

    x = np.array([encode(s) for s in texts], dtype=np.int64)
    y = np.array(labels, dtype=np.int64)
    x_tr, x_te, t_tr, t_te, y_tr, y_te = train_test_split(
        x, texts, y, test_size=0.25, stratify=y, random_state=SEED
    )
    return {
        "X_train": x_tr,
        "X_test": x_te,
        "texts_test": t_te,
        "y_train": y_tr,
        "y_test": y_te,
        "vocab": vocab,
        "max_len": max_len,
        "class_names": ["negative", "positive"],
    }
