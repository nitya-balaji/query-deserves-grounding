"""Step 3: remove exact and near-duplicate prompts -> data/prompts.jsonl.

Near-duplicates are found with TF-IDF (word 1-2 grams) cosine similarity. When two prompts
are above --threshold (default 0.70: catches short prompts that differ by one word or number),
the later one is dropped.

Usage:
  python qdg/dedupe_prompts.py
  python qdg/dedupe_prompts.py --in data/prompts_raw.jsonl --out data/prompts.jsonl --threshold 0.70
"""
from __future__ import annotations

import argparse
import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from common import DATA_DIR, read_jsonl, write_jsonl


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default=str(DATA_DIR / "prompts_raw.jsonl"))
    p.add_argument("--out", default=str(DATA_DIR / "prompts.jsonl"))
    p.add_argument("--threshold", type=float, default=0.70)
    args = p.parse_args()

    from pathlib import Path

    rows = read_jsonl(Path(args.inp))
    seen, exact_kept = set(), []
    for r in rows:
        k = norm(r["text"])
        if k and k not in seen:
            seen.add(k)
            exact_kept.append(r)

    texts = [r["text"] for r in exact_kept]
    keep = [True] * len(texts)
    if len(texts) > 1:
        sims = cosine_similarity(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts))
        for i in range(len(texts)):
            if not keep[i]:
                continue
            for j in range(i + 1, len(texts)):
                if keep[j] and sims[i, j] >= args.threshold:
                    keep[j] = False
    kept = [r for r, k in zip(exact_kept, keep) if k]

    write_jsonl(Path(args.out), kept)
    print(f"raw={len(rows)} exact-dedup={len(exact_kept)} near-dedup={len(kept)} -> {args.out}")
    for axis in ("task_type", "info_need", "length_bin"):
        print(f"  {axis}: {dict(Counter(r.get(axis) for r in kept))}")


if __name__ == "__main__":
    main()
