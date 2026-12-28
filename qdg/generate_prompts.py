"""Step 2: generate single-turn user prompts with a small OpenAI model.

Every generation call targets one cell
    (ShareChat task type, information need, length bin)
and the cells are cycled in shuffled order so all three axes are (close to) uniform:
  - task type: the ShareChat `topic` labels in data/topics.json (minus EXCLUDED_TASK_TYPES)
  - information need: current_or_local / specific_facts / self_contained (see common.INFO_NEEDS)
  - length: short / medium / long (see common.LENGTH_BINS)
Each call asks for `--per-call` prompts; prompts from one call share a `group_id` so the
split never puts near-siblings on both sides.

Resumable: re-running with the same arguments appends only the calls not done yet.

Usage:
  python qdg/generate_prompts.py --total 50 --out data/trial_prompts.jsonl
  python qdg/generate_prompts.py --total 1800
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import time
from datetime import date
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from common import (CUE_RE, DATA_DIR, EXCLUDED_TASK_TYPES, INFO_NEEDS, LENGTH_BINS, TASK_TYPES, append_jsonl,
                    length_bin_for, load_env, read_jsonl)

SYSTEM_PROMPT = """You write realistic messages that real people type into an AI chatbot such as ChatGPT.
Each message is the FIRST message of a brand-new conversation, so it must be fully self-contained.
Today's date is {today}. Write as someone living today: refer to time relatively ("this week",
"right now", "latest") and do not mention specific past years or outdated product models unless
the message is explicitly about the past.

Sound like many different real users:
- Vary the opening. Do NOT start messages with "Hey", "Hi", "Can you help me", "I'm trying to" or "I need".
  Many real messages are just a bare question or an instruction ("best budget mic for podcasting",
  "explain recursion like I'm 12", "fix this: ...").
- Mix registers: terse, casual, formal, rambling. Some lowercase, an occasional typo or missing punctuation.
- Use concrete, specific details (real places, products, numbers, names of public things).
Never mention that you are generating data. Never number the messages.
Do not include names of private individuals, email addresses, phone numbers or street addresses."""

USER_TEMPLATE = """Write {n} distinct user messages.

Task type: {task_type} - the user is {task_desc}.
Information need: {need} - {need_desc}
Length: each message must be between {lo} and {hi} words; aim for about {aim} words. Count the words.

Every message must clearly be this task type AND have this information need.
{need_rule}
If the combination is unusual, find a natural, realistic angle that satisfies both.
Make the {n} messages differ from each other in subject, angle and wording."""

# Half of the current_or_local calls (odd call numbers) use an IMPLICIT style: without this,
# ~90% of those prompts contained a giveaway word ("today", "latest", ...), which would let a
# classifier learn the word instead of the need.
IMPLICIT_RULE = ("Do NOT use any explicit time or place cue words: today, tonight, now, right now, "
                 "current, currently, latest, recent, recently, new, newest, ongoing, upcoming, live, "
                 "this week/weekend/month/year, these days, at the moment, near me, nearby. Messages "
                 "containing these words are rejected. The message must STILL need information that "
                 "changes over time or depends on a specific named place, but the need must be implied "
                 "by the subject itself, the way people often ask without saying when: e.g. the price "
                 "of a specific stock or product, an exchange rate, a team's standings, who holds a "
                 "specific office or title, whether a specific store or park is open, the weather in a "
                 "named city, a train or flight schedule, a release date or availability. Do not supply "
                 "that information in the message.")


def cue_style(cell: dict) -> str:
    """explicit / implicit for current_or_local cells; n/a otherwise."""
    if cell["info_need"] != "current_or_local":
        return "n/a"
    return "implicit" if int(cell["call_id"][1:]) % 2 == 1 else "explicit"


NEED_RULES = {
    "current_or_local": "The user must NOT supply the current or local information themselves "
                        "(no 'today it is 25C, convert it'); the chatbot would have to find it out.",
    "specific_facts": "Ask only about stable facts of a specific named thing. Simply leave out prices, "
                      "deals, availability, news and recency; do not add disclaimers about ignoring them.",
    "self_contained": "Do NOT depend on any recent, local, or niche facts; everything needed is "
                      "general knowledge or is included in the message.",
}

RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "prompts",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"prompts": {"type": "array", "items": {"type": "string"}}},
            "required": ["prompts"],
            "additionalProperties": False,
        },
    },
}


def load_task_types(topics_path: Path, min_count: int) -> dict[str, int]:
    """ShareChat task types we can generate for, with their conversation counts."""
    counts = json.loads(topics_path.read_text(encoding="utf-8"))["taskTypeCounts"]
    usable = {t: c for t, c in counts.items()
              if t in TASK_TYPES and t not in EXCLUDED_TASK_TYPES and c >= min_count}
    if not usable:
        raise SystemExit(f"No usable task types in {topics_path}")
    return usable


def plan_cells(task_types: list[str], n_calls: int, seed: int) -> list[dict]:
    """Cycle through every (task type, info need, length) combination in shuffled order."""
    rng = random.Random(seed)
    combos = list(itertools.product(sorted(task_types), INFO_NEEDS.keys(), LENGTH_BINS.keys()))
    cells: list[dict] = []
    while len(cells) < n_calls:
        batch = combos[:]
        rng.shuffle(batch)
        cells.extend({"task_type": t, "info_need": i, "length": l} for t, i, l in batch)
    cells = cells[:n_calls]
    for idx, cell in enumerate(cells):
        cell["call_id"] = f"g{idx:04d}"
    return cells


def generate_cell(client, model: str, cell: dict, per_call: int, temperature: float) -> list[dict]:
    lo, hi = LENGTH_BINS[cell["length"]]
    msg = USER_TEMPLATE.format(
        n=per_call,
        task_type=cell["task_type"],
        task_desc=TASK_TYPES[cell["task_type"]],
        need=cell["info_need"],
        need_desc=INFO_NEEDS[cell["info_need"]]["description"],
        need_rule=NEED_RULES[cell["info_need"]] + (" " + IMPLICIT_RULE if cue_style(cell) == "implicit" else ""),
        lo=lo,
        hi=hi,
        aim=(lo + hi) // 2 + (5 if cell["length"] == "long" else 0),
    )
    system = SYSTEM_PROMPT.format(today=date.today().strftime("%B %d, %Y"))
    # A message far outside its length bin usually means the model merged several messages
    # into one string; drop those. Implicit-style messages containing a cue word are dropped too.
    # Usable messages are collected across attempts until the call has `per_call` of them, so
    # every cell gets filled and the axes stay uniform.
    max_words = int(hi * 1.5) + 5
    texts: list[str] = []
    for attempt in range(10):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": msg}],
                response_format=RESPONSE_SCHEMA,
            )
            got = [" ".join(t.split()) for t in json.loads(resp.choices[0].message.content)["prompts"]]
            got = [t for t in got if t and len(t.split()) <= max_words]
            if cue_style(cell) == "implicit":
                got = [t for t in got if not CUE_RE.search(t)]
            texts += [t for t in got if t not in texts]
            if len(texts) >= per_call:
                break
        except Exception as e:  # rate limits / transient errors
            wait = 2 ** attempt
            print(f"  {cell['call_id']} attempt {attempt + 1} failed ({e}); retrying in {wait}s")
            time.sleep(wait)

    rows = []
    for j, text in enumerate(texts[:per_call]):
        rows.append(
            {
                "prompt_id": f"{cell['call_id']}-{j}",
                "text": text,
                "task_type": cell["task_type"],
                "info_need": cell["info_need"],
                "info_need_prior": INFO_NEEDS[cell["info_need"]]["prior"],
                "cue_style": cue_style(cell),
                "target_length_bin": cell["length"],
                "length_bin": length_bin_for(text),
                "n_words": len(text.split()),
                "group_id": cell["call_id"],  # prompts from one call are siblings -> same split
                "gen_model": model,
            }
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--total", type=int, default=1800, help="target number of prompts")
    p.add_argument("--per-call", type=int, default=5)
    p.add_argument("--topics", default=str(DATA_DIR / "topics.json"))
    p.add_argument("--min-count", type=int, default=50, help="skip ShareChat task types rarer than this")
    p.add_argument("--out", default=str(DATA_DIR / "prompts_raw.jsonl"))
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    load_env()
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    task_types = load_task_types(Path(args.topics), args.min_count)
    n_calls = -(-args.total // args.per_call)
    cells = plan_cells(list(task_types), n_calls, args.seed)
    n_combos = len(task_types) * len(INFO_NEEDS) * len(LENGTH_BINS)
    print(f"{len(task_types)} task types x {len(INFO_NEEDS)} info needs x {len(LENGTH_BINS)} lengths "
          f"= {n_combos} cells; {n_calls} calls x {args.per_call} prompts")

    out = Path(args.out)
    done = {r["group_id"] for r in read_jsonl(out)}
    todo = [c for c in cells if c["call_id"] not in done]
    print(f"{len(done)} calls already done, {len(todo)} to run -> {out}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(generate_cell, client, args.model, c, args.per_call, args.temperature): c
                   for c in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            append_jsonl(out, fut.result())
            if k % 25 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} calls done")

    rows = read_jsonl(out)
    off = sum(r["length_bin"] != r["target_length_bin"] for r in rows)
    print(f"Total prompts: {len(rows)}  (length outside its target bin: {off})")


if __name__ == "__main__":
    main()
