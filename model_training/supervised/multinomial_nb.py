"""Multinomial Naive Bayes (Word-Count SMS Spam Classifier) — Train, Export & Examples."""

from __future__ import annotations

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from model_training.datasets import load_text_spam_corpus
from model_training.model_template import DEFAULT_EXPORT_ROOT, export_model_bundle, run_standard_script_cli

MODEL_ID = "multinomial_nb"


def train_and_export(export_dir: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    data = load_text_spam_corpus()
    model = Pipeline([
        ("vect", CountVectorizer(lowercase=True)),
        ("mnb", MultinomialNB(alpha=1.0)),
    ])
    model.fit(data["X_train"], data["y_train"])

    acc = accuracy_score(data["y_test"], model.predict(data["X_test"]))
    examples = [
        {
            "name": "Example 1: Promotional Spam Text",
            "note": "Classic spam message with repeated promotional tokens.",
            "input": {"text": "URGENT claim your free cash prize bonus winner link today"},
        },
        {
            "name": "Example 2: Work Ham Message",
            "note": "Normal team meeting communication.",
            "input": {"text": "Please review my pull request before our meeting tomorrow"},
        },
    ]

    return export_model_bundle(
        model_id=MODEL_ID,
        model=model,
        algorithm="Multinomial Naive Bayes (CountVectorizer)",
        category="supervised",
        task_type="classification",
        framework="scikit-learn",
        input_kind="text",
        class_names=data["class_names"],
        examples=examples,
        metrics={"test_accuracy": round(float(acc), 4)},
        export_root=export_dir,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
