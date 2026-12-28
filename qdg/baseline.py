"""Step 7: TF-IDF + logistic regression baseline on the same folds as DeBERTa.

The only input is the prompt text. In each fold the model learns from the train rows, the dev
rows pick the regularization strength C, and the test rows are scored once.

Usage:
  python qdg/baseline.py    # -> data/tfidf_predictions.csv, data/tfidf_metrics.json
"""
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from common import DATA_DIR
from metrics import summarize

C_VALUES = [0.1, 1, 10, 100]
# Class weights are only used when the labels are lopsided.
BALANCED_RANGE = (0.30, 0.70)


def main() -> None:
    df = pd.read_csv(DATA_DIR / "folds.csv")
    low, high = BALANCED_RANGE
    class_weight = None if low <= df["label"].mean() <= high else "balanced"

    parts, chosen = [], {}
    for k in sorted(df["fold"].unique()):
        train, dev, test = (df[df[f"split_{k}"] == name] for name in ("train", "dev", "test"))
        best_f1 = -1.0
        for c in C_VALUES:
            model = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                LogisticRegression(C=c, class_weight=class_weight, max_iter=2000),
            ).fit(train["text"], train["label"])
            dev_f1 = f1_score(dev["label"], model.predict(dev["text"]))
            if dev_f1 > best_f1:
                best_f1, best_model, chosen[int(k)] = dev_f1, model, c
        part = test[["prompt_id", "fold", "label"]].copy()
        part["prob_search"] = best_model.predict_proba(test["text"])[:, 1]
        part["prediction"] = (part["prob_search"] >= 0.5).astype(int)
        parts.append(part)

    predictions = pd.concat(parts).sort_values("prompt_id")
    predictions.to_csv(DATA_DIR / "tfidf_predictions.csv", index=False)
    result = {"model": "TF-IDF + logistic regression", "class_weights": class_weight is not None,
              "chosen_C": chosen, **summarize(predictions)}
    (DATA_DIR / "tfidf_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, value in result["mean"].items():
        print(f"{name:>9}: {value:.3f} +/- {result['std'][name]:.3f}")
    print("chosen C per fold:", chosen, "\nconfusion matrix:", result["confusion_matrix"])


if __name__ == "__main__":
    main()
