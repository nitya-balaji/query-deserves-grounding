"""Shared config for the Query-Deserves-Grounding (QDG) data pipeline."""
from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

QDG_DIR = Path(__file__).resolve().parent
REPO_ROOT = QDG_DIR.parent
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"  # runner results.json files go here (gitignored)


def load_env() -> None:
    """Load the repo-root .env (gitignored) into os.environ without overriding existing vars."""
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


# ---------------------------------------------------------------------------------------
# Stratification axes. Every generated prompt is one cell of
#     task type (from ShareChat)  x  information need  x  length bin
# and cells are cycled so each axis is (close to) uniform.
# ---------------------------------------------------------------------------------------

# Axis 1: ShareChat task types (the dataset's `topic` column): what the user wants the
# chatbot to DO. Descriptions are ours, written to brief the prompt generator.
TASK_TYPES: dict[str, str] = {
    "specific_info": "asking for specific information, facts or explanations about something",
    "how_to_advice": "asking for practical how-to guidance or advice on doing something",
    "tutoring_or_teaching": "asking to be taught or tutored on a subject, or helped with studying",
    "edit_or_critique_provided_text": "pasting a short text and asking for edits, proofreading or critique (include the text in the message)",
    "personal_writing_or_communication": "asking for help writing a personal message, email, post or letter",
    "translation": "asking to translate a short text (include the text in the message)",
    "argument_or_summary_generation": "asking for an argument, essay, explanation or summary of something",
    "write_fiction": "asking for a story, poem, song or other fiction",
    "computer_programming": "asking for help writing, explaining or debugging code",
    "mathematical_calculation": "asking for a calculation, math problem or numeric conversion",
    "data_analysis": "asking to analyze or interpret some data or numbers (include the data in the message)",
    "purchasable_products": "asking which product or service to buy, comparisons, prices or deals",
    "cooking_and_recipes": "asking for recipes, cooking help or food suggestions",
    "health_fitness_beauty_or_self_care": "asking about health, fitness, beauty or self-care",
    "creative_ideation": "asking to brainstorm ideas, names or concepts",
    "relationships_and_personal_reflection": "talking about relationships, feelings or personal decisions",
    "games_and_role_play": "asking to play a game, a quiz or a role-play",
    "greetings_and_chitchat": "casual chat, greetings or small talk",
    "asking_about_the_model": "asking the chatbot about itself or its capabilities",
}

# Task types we cannot turn into a text-only prompt, or that carry no usable meaning.
EXCLUDED_TASK_TYPES = {
    "create_an_image", "analyze_an_image", "generate_or_retrieve_other_media", "other", "unclear",
}

# Axis 2: information need. This replaces the old 8 "intent types": it is orthogonal to the
# task type and is what spreads the label. `prior` is only a design expectation; the label
# always comes from ChatGPT's observed behavior.
INFO_NEEDS: dict[str, dict[str, str]] = {
    "current_or_local": {
        "prior": "likely_search",
        "description": "The request depends on CURRENT or LOCAL information: something recent or "
        "changing (today, this week, latest, current prices, rates, schedules, news, new releases) "
        "or tied to a specific named place (a city, region, 'near me'). The task cannot be done "
        "well from general knowledge alone.",
    },
    "specific_facts": {
        "prior": "mixed",
        "description": "The request depends on PRECISE FACTS about a specific, named thing "
        "(a particular person, company, product model, book, study, law, statistic or event) "
        "that a model may or may not know reliably. Nothing in it needs to be recent.",
    },
    "self_contained": {
        "prior": "likely_no_search",
        "description": "The request is SELF-CONTAINED: it can be fully answered from general "
        "knowledge, reasoning, creativity, or text/data included in the message itself. "
        "No recent, local or niche facts are needed.",
    },
}


# Explicit time/place cue words. Used to keep the "implicit" half of current_or_local prompts
# free of them, and to measure how often each information need contains them.
CUE_RE = re.compile(
    r"\b(today|tonight|right now|now|currently|current|latest|recent(ly)?|"
    r"this (week|weekend|month|year|season|morning|evening)|near me|nearby|live|up-to-date|"
    r"breaking|upcoming|newest|new|ongoing|these days|at the moment)\b", re.I)


def stratum(row: dict) -> str:
    """The label-balancing axis of a prompt row (older rows used `intent_type`)."""
    return row.get("info_need") or row.get("intent_type") or "unknown"

# Prompt length bins in words. Length is controlled explicitly because it affects
# whether ChatGPT decides to search.
LENGTH_BINS: dict[str, tuple[int, int]] = {
    "short": (3, 12),
    "medium": (13, 35),
    "long": (36, 90),
}


def length_bin_for(text: str) -> str:
    n = len(text.split())
    if n <= LENGTH_BINS["short"][1]:
        return "short"
    if n <= LENGTH_BINS["medium"][1]:
        return "medium"
    return "long"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def pick_repeat_subset(rows: list[dict], n: int, seed: int) -> set[str]:
    """Choose `n` prompt ids, spread evenly across information needs, to run more than once.
    Repeats measure how consistent ChatGPT's own search decision is (label noise)."""
    if n <= 0:
        return set()
    rng = random.Random(seed)
    by_intent: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_intent[stratum(r)].append(r)
    per = max(1, n // max(len(by_intent), 1))
    picked: list[str] = []
    for intent in sorted(by_intent):
        items = by_intent[intent]
        picked += [r["prompt_id"] for r in rng.sample(items, min(per, len(items)))]
    return set(picked[:n])
