"""Apriori Association Rule Mining (Unsupervised) with portable JSON recommender adapter."""

from __future__ import annotations

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

from ..datasets import load_retail_transactions
from ..model_template import (
    AprioriRecommenderAdapter,
    DEFAULT_EXPORT_ROOT,
    export_model_bundle,
    run_standard_script_cli,
)

MODEL_ID = "apriori_association_rules"


def train_and_export(export_root: str = DEFAULT_EXPORT_ROOT, create_zip: bool = True) -> dict:
    """Mine frequent itemsets and lift-filtered association rules with mlxtend Apriori and export."""
    transactions = load_retail_transactions()

    encoder = TransactionEncoder()
    encoded_ary = encoder.fit(transactions).transform(transactions)
    df_tx = pd.DataFrame(encoded_ary, columns=encoder.columns_)

    frequent_itemsets = apriori(df_tx, min_support=0.15, use_colnames=True)
    rules_df = association_rules(frequent_itemsets, metric="lift", min_threshold=1.05)

    rules_records: list[dict] = []
    for _, row in rules_df.iterrows():
        rules_records.append({
            "antecedents": sorted(str(x) for x in row["antecedents"]),
            "consequents": sorted(str(x) for x in row["consequents"]),
            "support": round(float(row["support"]), 4),
            "confidence": round(float(row["confidence"]), 4),
            "lift": round(float(row["lift"]), 4),
        })

    adapter = AprioriRecommenderAdapter(
        rules_records=rules_records,
        known_items=[str(c) for c in encoder.columns_],
    )

    sample_baskets = [
        ("Example 1: Grill burger basket", {"items": ["burger_patties", "burger_buns"], "top_k": 3}),
        ("Example 2: Morning breakfast basket", {"items": ["milk", "bread"], "top_k": 3}),
        ("Example 3: Italian dinner basket", {"items": ["pasta", "tomato_sauce"], "top_k": 3}),
    ]
    examples = []
    for name, payload in sample_baskets:
        recs = adapter.recommend(payload["items"], top_k=payload["top_k"])
        examples.append({
            "name": name,
            "note": "Matches mined association rules sorted by lift and confidence.",
            "input": payload,
            "expected_output": {"top_recommendation": recs[0]["item"] if recs else None},
        })

    return export_model_bundle(
        model_id=MODEL_ID,
        model=adapter,
        algorithm="Apriori Frequent Itemset & Association Rule Miner",
        category="unsupervised",
        task_type="association_rules",
        framework="scikit-learn",
        input_kind="basket",
        examples=examples,
        metrics={
            "n_transactions": len(transactions),
            "n_frequent_itemsets": int(len(frequent_itemsets)),
            "n_rules": int(len(rules_records)),
            "max_lift": round(max((r["lift"] for r in rules_records), default=0.0), 4),
        },
        export_root=export_root,
        create_zip=create_zip,
    )


if __name__ == "__main__":
    run_standard_script_cli(train_and_export)
