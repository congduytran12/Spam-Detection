"""TF-IDF + Logistic Regression baseline on the clean splits.

Run data/utils/clean_and_split.py first, then:  python baseline.py
The regularisation strength C is chosen on the validation set; the test set is used once.
"""
import json
import os
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline


def build(c):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True),
        LogisticRegression(C=c, max_iter=2000),
    )


def evaluate(model, df):
    y = (df.label == "spam").astype(int)
    prob = model.predict_proba(df.text)[:, 1]
    pred = (prob >= 0.5).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"n": len(df), "accuracy": accuracy_score(y, pred), "precision": p, "recall": r, "f1": f1,
            "pr_auc": average_precision_score(y, prob)}


def main():
    train, val, test = (pd.read_csv(f"data/clean/{s}.csv") for s in ("train", "val", "test"))
    y_train = (train.label == "spam").astype(int)

    start = time.time()
    models = {c: build(c).fit(train.text, y_train) for c in (0.1, 1, 10, 100)}
    val_f1 = {c: evaluate(m, val)["f1"] for c, m in models.items()}
    best_c = max(val_f1, key=val_f1.get)
    model = models[best_c]
    print(f"val F1 by C: { {c: round(v, 4) for c, v in val_f1.items()} } -> C={best_c} "
          f"({time.time() - start:.0f}s)")

    results = {"best_C": best_c, "test_overall": evaluate(model, test),
               "test_per_source": {s: evaluate(model, g) for s, g in test.groupby("source")}}

    # Cross-source generalisation: train on two sources, test on the third
    results["leave_one_source_out"] = {}
    for held_out in sorted(train.source.unique()):
        part = train[train.source != held_out]
        m = build(best_c).fit(part.text, (part.label == "spam").astype(int))
        results["leave_one_source_out"][held_out] = evaluate(m, test[test.source == held_out])

    print(pd.DataFrame({"all": results["test_overall"], **results["test_per_source"]}).T.round(4))
    print("\nTrained WITHOUT the source being tested:")
    print(pd.DataFrame(results["leave_one_source_out"]).T.round(4))

    os.makedirs("results", exist_ok=True)
    with open("results/baseline_metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=float)


if __name__ == "__main__":
    main()
