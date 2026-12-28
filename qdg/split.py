"""Step 6: put the labeled prompts into 5 folds for cross-validation.

Each fold is the test set once, so every prompt is tested exactly once by a model that never
saw it. For each test fold, a dev set is taken from the remaining prompts for early stopping.

Related prompts always stay on the same side: prompts written in the same generation call
(same group_id), and groups that contain very similar prompts (TF-IDF cosine >= 0.60).
Folds are balanced on label x information need. Conflicting and unusable rows are left out.

Output: data/folds.csv with one row per prompt:
  prompt_id, block, text, label, fold, split_0 ... split_4
`block` is the set of related prompts. `split_k` is train, dev or test when fold k is tested.

Usage:
  python qdg/split.py    # -> data/folds.csv, data/dataset_numbers.json
"""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from common import DATA_DIR, read_jsonl

N_FOLDS = 5
SIMILAR = 0.60


def related_groups(prompts: list[dict]) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Map each group_id to a block, joining groups that contain very similar prompts."""
    block = {r["group_id"]: r["group_id"] for r in prompts}
    vectors = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform([r["text"] for r in prompts])
    first, second = np.where(np.triu((vectors @ vectors.T).toarray(), k=1) >= SIMILAR)
    pairs = []
    for i, j in zip(first, second):
        a, b = block[prompts[i]["group_id"]], block[prompts[j]["group_id"]]
        if prompts[i]["group_id"] != prompts[j]["group_id"]:
            pairs.append((prompts[i]["prompt_id"], prompts[j]["prompt_id"]))
        if a != b:
            block = {g: (a if v == b else v) for g, v in block.items()}
    return block, pairs


def main() -> None:
    labels = pd.read_csv(DATA_DIR / "labels.csv")
    df = labels[labels["ok"] & (labels["label_conflict"] == False)].reset_index(drop=True)  # noqa: E712
    df["label"] = df["label"].astype(int)
    block, pairs = related_groups(read_jsonl(DATA_DIR / "prompts.jsonl"))
    df["block"] = df["group_id"].map(block)
    balance = df["label"].astype(str) + "|" + df["info_need"]

    df["fold"] = -1
    # shuffle=True balances grouped data poorly (39-64% search per fold), so it is left off.
    folds = StratifiedGroupKFold(N_FOLDS)
    for k, (rest, test) in enumerate(folds.split(df, balance, df["block"])):
        df.loc[test, "fold"] = k
        # One eighth of the remaining prompts (about 10% of all prompts) becomes the dev set.
        _, dev = next(StratifiedGroupKFold(8).split(rest, balance[rest], df["block"][rest]))
        df[f"split_{k}"] = "train"
        df.loc[rest[dev], f"split_{k}"] = "dev"
        df.loc[test, f"split_{k}"] = "test"

    split_cols = [f"split_{k}" for k in range(N_FOLDS)]
    assert ((df[split_cols] == "test").sum(axis=1) == 1).all(), "every prompt must be tested once"
    for col in split_cols:
        assert (df.groupby("block")[col].nunique() == 1).all(), "related prompts were separated"

    df[["prompt_id", "block", "text", "label", "fold", *split_cols]].to_csv(DATA_DIR / "folds.csv", index=False)
    print(f"{len(df)} prompts in {df['block'].nunique()} blocks; {len(pairs)} similar pairs kept together")
    sizes = {}
    for k, col in enumerate(split_cols):
        sizes[k] = {s: {"prompts": len(g), "search_rate": round(g["label"].mean(), 4)} for s, g in df.groupby(col)}
        print(f"fold {k}: " + "  ".join(f"{s} {sizes[k][s]['prompts']} ({sizes[k][s]['search_rate']:.0%} search)"
                                        for s in ("train", "dev", "test")))

    runs = pd.read_csv(DATA_DIR / "runs.csv")
    agreement = json.loads((DATA_DIR / "label_agreement.json").read_text(encoding="utf-8"))
    numbers = {
        "conversations": len(runs),
        "unusable_runs": int((~runs["ok"]).sum()),
        "conflicting_runs": int((runs["label_conflict"] == True).sum()),  # noqa: E712
        "prompts": len(labels),
        "prompts_used": len(df),
        "search_prompts": int(df["label"].sum()),
        "search_rate": df["label"].mean(),
        "search_rate_by_info_need": df.groupby("info_need")["label"].mean().to_dict(),
        "search_rate_by_task_type": df.groupby("task_type")["label"].mean().to_dict(),
        "search_rate_by_length": df.groupby("length_bin")["label"].mean().to_dict(),
        "label_consistency": {k: v for k, v in agreement.items() if k != "unstable_prompt_ids"},
        "folds": sizes,
    }
    (DATA_DIR / "dataset_numbers.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
