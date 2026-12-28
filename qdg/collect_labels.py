"""Step 2b: read the runner's results.json files and build the labeled dataset.

Two result formats are supported:
  - current runner (schemaVersion on each run): turn data under `turns[0].result`
  - older runner: turn data under `turns[0].raw`

For every conversation we keep several search signals, not just `usedWebSearch`:
  - used_web_search : the runner's flag.
  - search evidence : direct signs a web search happened. `sources` alone is NOT enough:
                      some searched answers cite nothing (0 sources) but still have
                      searchResults / sitesSearched. Evidence counts any of
                      searchResults, sitesSearched > 0, sources, citationPills,
                      a "Searching the web" progress step, and (old format)
                      fanOutQueries / searchResultGroups.
  - model           : old format -> modelSlug; current format -> serving.modelExperience
                      (e.g. "instant"); the current runner exposes no exact model slug.

label (grounded) = used_web_search AND (any search evidence)
label_conflict   = the flag and the evidence disagree -> inspect by hand / exclude.

A completed run only gets a label if it is usable: the search fields must be present with the
expected type and the response must not be empty. Otherwise ok = False, the label is left
blank and `unusable_reason` says why, so a format change can never look like "no search".

Outputs:
  data/runs.csv    one row per conversation (including repeats)
  data/labels.csv  one row per prompt (the original run), joined with prompt metadata
  data/label_agreement.json  repeat-consistency stats

Usage:
  python qdg/collect_labels.py "results/*/results.json"
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

from common import DATA_DIR, read_jsonl, stratum

# Fields a usable turn must have. sitesSearched is not listed because the runner leaves it
# out when ChatGPT did not search; the older format also leaves out empty search lists.
REQUIRED_RESULT = {"usedWebSearch": bool, "searchResults": list, "sources": list,
                   "citationPills": list, "progress": list, "text": str}
REQUIRED_RAW = {"usedWebSearch": bool, "responseText": str}


def _n(value) -> int:
    return len(value) if isinstance(value, list) else 0


def unusable_reason(turn: dict) -> str | None:
    """Why a completed turn cannot be labeled, or None if it can."""
    if isinstance(turn.get("result"), dict):
        fields, required, text_key = turn["result"], REQUIRED_RESULT, "text"
    else:
        fields, required, text_key = turn.get("raw") or {}, REQUIRED_RAW, "responseText"
    bad = [k for k, kind in required.items() if not isinstance(fields.get(k), kind)]
    if bad:
        return "missing or invalid fields: " + ", ".join(bad)
    if not fields[text_key].strip():
        return "empty response"
    return None


def turn_signals(turn: dict) -> dict:
    """Normalize one turn from either result format into the fields we label on."""
    if isinstance(turn.get("result"), dict):  # current runner format
        r = turn["result"]
        serving = r.get("serving") or {}
        progress = [str(p) for p in (r.get("progress") or [])]
        return {
            "format": "result",
            "used_web_search": r.get("usedWebSearch"),
            "model": serving.get("modelExperience"),
            "n_sources": _n(r.get("sources")),
            "n_search_results": _n(r.get("searchResults")),
            "sites_searched": r.get("sitesSearched") or 0,
            "n_citation_pills": _n(r.get("citationPills")),
            "progress_searched": any("search" in p.lower() for p in progress),
            "n_fanout_queries": 0,
            "n_search_result_groups": 0,
            "response_chars": len(r.get("text") or ""),
        }
    raw = turn.get("raw") or {}  # older runner format
    return {
        "format": "raw",
        "used_web_search": raw.get("usedWebSearch"),
        "model": raw.get("modelSlug"),
        "n_sources": _n(raw.get("sources")),
        "n_search_results": 0,
        "sites_searched": 0,
        "n_citation_pills": 0,
        "progress_searched": False,
        "n_fanout_queries": _n(raw.get("fanOutQueries")),
        "n_search_result_groups": _n(raw.get("searchResultGroups")),
        "response_chars": len(raw.get("responseText") or ""),
    }


def run_rows(results_path: Path) -> list[dict]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    out = []
    for item in data.get("results", []):
        run = item.get("result", {})
        sid = item["scenarioId"]
        base_id, _, rep = sid.partition("__r")
        turns = run.get("turns") or []
        if run.get("status") != "completed":
            reason = "run failed"
        else:
            reason = unusable_reason(turns[0]) if turns else "no turns"
        ok = reason is None
        sig = turn_signals(turns[0]) if turns else turn_signals({})
        flag = bool(sig["used_web_search"])
        evidence = (
            sig["n_sources"]
            + sig["n_search_results"]
            + sig["n_citation_pills"]
            + sig["n_fanout_queries"]
            + sig["n_search_result_groups"]
            + int(sig["sites_searched"] > 0)
            + int(sig["progress_searched"])
        ) > 0
        out.append(
            {
                "scenario_id": sid,
                "prompt_id": base_id,
                "repeat": int(rep) if rep else 1,
                "run_id": item.get("runId"),
                "status": run.get("status"),
                "ok": ok,
                "unusable_reason": reason,
                "model_slug": sig["model"],
                "used_web_search": flag if ok else None,
                **{k: sig[k] for k in (
                    "n_sources", "n_search_results", "sites_searched", "n_citation_pills",
                    "progress_searched", "n_fanout_queries", "n_search_result_groups", "response_chars",
                )},
                "has_search_evidence": evidence,
                "label": int(flag and evidence) if ok else None,
                "label_conflict": (flag != evidence) if ok else None,
                "result_format": sig["format"] if turns else None,
                "error": json.dumps(run.get("error")) if run.get("error") else None,
                "results_file": str(results_path),
            }
        )
    return out


def consistency(label_lists: list[list[int]]) -> dict:
    """How often repeated runs of the same prompt got the same label."""
    pairs = [a == b for labels in label_lists for a, b in combinations(labels, 2)]
    return {
        "prompts_with_repeats": len(label_lists),
        "unanimous_rate": sum(len(set(labels)) == 1 for labels in label_lists) / len(label_lists),
        "pairwise_agreement": sum(pairs) / len(pairs),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+", help="results.json files (globs ok)")
    p.add_argument("--prompts", default=str(DATA_DIR / "prompts.jsonl"))
    p.add_argument("--out-dir", default=str(DATA_DIR))
    args = p.parse_args()

    paths = sorted({Path(x) for pat in args.results for x in glob.glob(pat)})
    if not paths:
        raise SystemExit("no results.json files matched")
    runs = pd.DataFrame([r for path in paths for r in run_rows(path)])
    # If a scenario was re-run (e.g. a failed shard retried), keep the last usable one read.
    runs = runs.sort_values(["ok"], kind="stable").drop_duplicates("scenario_id", keep="last")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "runs.csv", index=False)

    prompts = pd.DataFrame(read_jsonl(Path(args.prompts)))
    first = runs[runs["repeat"] == 1]
    labels = prompts.merge(first.drop(columns=["repeat"]), on="prompt_id", how="inner")
    labels.to_csv(out_dir / "labels.csv", index=False)

    ok = labels[labels["ok"] == True]  # noqa: E712
    print(f"conversations: {len(runs)}  ok: {int(runs['ok'].sum())}  not usable: {int((~runs['ok']).sum())}")
    for reason, n in runs["unusable_reason"].value_counts().items():
        print(f"  {n} x {reason}")
    print(f"labeled prompts: {len(ok)} / {len(prompts)}")
    if len(ok):
        print(f"grounded rate: {ok['label'].mean():.1%}   flag/evidence conflicts: {int(ok['label_conflict'].sum())}")
        print("model slugs:", ok["model_slug"].value_counts().to_dict())
        for axis in ("info_need", "intent_type", "task_type"):
            if axis in ok.columns and ok[axis].notna().any():
                print(f"grounded rate by {axis}:")
                print(ok.groupby(axis)["label"].agg(["mean", "count"]).round(2).to_string())
        print("grounded rate by length bin:")
        print(ok.groupby("length_bin")["label"].agg(["mean", "count"]).round(2).to_string())

    # Label consistency: how often repeated runs of the same prompt get the same label
    ok_runs = runs[runs["ok"] == True]  # noqa: E712
    groups = defaultdict(list)
    for pid, lab in zip(ok_runs["prompt_id"], ok_runs["label"]):
        groups[pid].append(int(lab))
    multi = {k: v for k, v in groups.items() if len(v) >= 2}
    if multi:
        need_of = {r["prompt_id"]: stratum(r) for r in read_jsonl(Path(args.prompts))}
        by_need = defaultdict(list)
        for pid, v in multi.items():
            by_need[need_of.get(pid, "unknown")].append(v)
        stats = {
            **consistency(list(multi.values())),
            "unstable_prompt_ids": sorted(k for k, v in multi.items() if len(set(v)) > 1),
            "by_info_need": {need: consistency(v) for need, v in sorted(by_need.items())},
        }
        (out_dir / "label_agreement.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        for name, s in (("label consistency", stats), *((f"  {n}", s) for n, s in stats["by_info_need"].items())):
            print(f"{name}: {s['prompts_with_repeats']} prompts, "
                  f"unanimous {s['unanimous_rate']:.1%}, pairwise agreement {s['pairwise_agreement']:.1%}")


if __name__ == "__main__":
    main()
