"""Step 1: count ShareChat task types -> data/topics.json

ShareChat (https://huggingface.co/datasets/tucnguyen/ShareChat) is gated:
  1. Open the dataset page while logged in to Hugging Face and accept the license.
  2. Create a Read token at https://huggingface.co/settings/tokens
  3. Put it in .env as HF_TOKEN=hf_...

We use the `chatgpt` config: it is by far the largest (~102k conversations) and matches
the system we label against.

The released CSV differs from the dataset card. Each row is one MESSAGE, with columns
  url (conversation id), role, plain_text, detected_language_final, topic, ...
and `topic` is a single-level TASK TYPE label (what the user wanted the chatbot to do),
e.g. specific_info, computer_programming, write_fiction, purchasable_products.
There is no separate subject/category column.

This script counts each conversation once (by url), English only, and writes:
  {"source": ..., "conversations": N,
   "taskTypeCounts": {"specific_info": 23607, ...},     # real task types, most common first
   "droppedLabels": {...}}                               # count of malformed labels (text never stored)
Only task-type names and counts are stored; no conversation text is copied.

Usage:
  python qdg/sharechat_topics.py
  python qdg/sharechat_topics.py --all-languages
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter

from common import DATA_DIR, load_env

LABEL_RE = re.compile(r"[a-z]+(?:_[a-z]+)*")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="chatgpt", choices=["chatgpt", "claude", "gemini", "grok", "perplexity"])
    p.add_argument("--all-languages", action="store_true", help="count every language, not just English")
    p.add_argument("--min-count", type=int, default=50, help="labels rarer than this are treated as malformed")
    p.add_argument("--out", default=str(DATA_DIR / "topics.json"))
    args = p.parse_args()

    load_env()
    from datasets import load_dataset

    ds = load_dataset("tucnguyen/ShareChat", args.config, split="train", streaming=True,
                      token=os.environ.get("HF_TOKEN"))

    seen: set[str] = set()
    counts: Counter = Counter()
    rows = 0
    for row in ds:
        rows += 1
        conv = row.get("url")
        if not conv or conv in seen:
            continue
        seen.add(conv)
        if not args.all_languages and (row.get("detected_language_final") or "") != "English":
            continue
        topic = (row.get("topic") or "").strip()
        if topic:
            counts[topic] += 1
        if rows % 100_000 == 0:
            print(f"  scanned {rows:,} rows, {len(seen):,} conversations", flush=True)

    out = build_output(counts, args.config, args.all_languages, args.min_count)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Scanned {rows:,} rows / {len(seen):,} conversations; "
          f"{out['conversations']:,} counted -> {args.out}")
    for t, c in out["taskTypeCounts"].items():
        print(f"  {c:>7,}  {t}")
    print(f"  {out['droppedLabels']['conversations']:>7,}  ({out['droppedLabels']['distinctLabels']} malformed labels dropped)")


def build_output(counts: Counter, config: str, all_languages: bool, min_count: int) -> dict:
    """Keep real task-type labels only. ShareChat's `topic` column has a long tail of malformed
    labels where its LLM labeler wrote sentences, code or quoted conversation text instead of a
    category; those can contain conversation fragments, so they are counted but never stored."""
    kept = {t: c for t, c in counts.most_common() if c >= min_count and LABEL_RE.fullmatch(t)}
    dropped = {t: c for t, c in counts.items() if t not in kept}
    return {
        "source": f"tucnguyen/ShareChat ({config}), topic column, "
                  f"{'all languages' if all_languages else 'English only'}",
        "conversations": sum(counts.values()),
        "taskTypeCounts": kept,
        "droppedLabels": {"distinctLabels": len(dropped), "conversations": sum(dropped.values()),
                          "rule": f"fewer than {min_count} conversations or not a snake_case label"},
    }


if __name__ == "__main__":
    main()
