"""Step 4: write the prompt file for the conversation runner (same format as the smoke-test file).

Format (a JSON array; every entry is one fresh, single-turn ChatGPT conversation):
  [{"id": "g0012-3", "turns": [{"text": "...", "constraint": "current_or_local"}]}, ...]

- `id` is the prompt id; collect_labels.py joins the runner's results back to prompts with it.
- `constraint` carries the prompt's information need (the runner passes it through as metadata).
- Prompts are shuffled. A label-noise subset (--repeat-n, spread evenly over information needs)
  is added again at the end with ids like "g0012-3__r2" and "g0012-3__r3", so repeats run at a
  later time than the originals.

Usage:
  python qdg/export_prompt_file.py                  # -> data/qdg-prompts.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from common import DATA_DIR, pick_repeat_subset, read_jsonl, stratum


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default=str(DATA_DIR / "prompts.jsonl"))
    p.add_argument("--out", default=str(DATA_DIR / "qdg-prompts.json"))
    p.add_argument("--repeat-n", type=int, default=160, help="prompts in the label-noise subset (0 = none)")
    p.add_argument("--repeats", type=int, default=3, help="total runs for each of those prompts")
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    rows = read_jsonl(Path(args.inp))
    if not rows:
        raise SystemExit(f"No prompts in {args.inp}")

    def entry(r: dict, scenario_id: str) -> dict:
        return {"id": scenario_id, "turns": [{"text": r["text"], "constraint": stratum(r)}]}

    shuffled = rows[:]
    random.Random(args.seed).shuffle(shuffled)
    out = [entry(r, r["prompt_id"]) for r in shuffled]
    repeat_ids = pick_repeat_subset(rows, args.repeat_n, args.seed)
    for rep in range(2, args.repeats + 1):
        out += [entry(r, f"{r['prompt_id']}__r{rep}") for r in rows if r["prompt_id"] in repeat_ids]

    ids = [e["id"] for e in out]
    assert len(ids) == len(set(ids)), "duplicate conversation ids"
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} prompts + {len(out) - len(rows)} repeat runs = {len(out)} conversations -> {args.out}")
    print("repeat subset by information need:",
          dict(Counter(stratum(r) for r in rows if r["prompt_id"] in repeat_ids)))


if __name__ == "__main__":
    main()
