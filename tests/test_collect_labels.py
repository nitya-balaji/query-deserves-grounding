"""Tests for qdg/collect_labels.py. Run from the repo root: python -m unittest discover tests"""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qdg"))

import collect_labels  # noqa: E402

SMOKE = ROOT / "results" / "smoke" / "results.json"
SMOKE_LABELS = {
    "c0000-0": "1", "c0001-0": "0", "c0002-0": "1", "c0003-0": "0", "c0004-0": "0",
    "c0005-0": "1", "c0006-0": "0", "c0007-0": "0", "c0008-0": "0", "c0009-0": "1",
}


def searched(**changes) -> dict:
    return {"usedWebSearch": True, "searchResults": [{"url": "x"}], "sources": [{"url": "x"}], "citationPills": [],
            "progress": ["Searching the web"], "sitesSearched": 3, "text": "An answer.", **changes}


def not_searched(**changes) -> dict:
    # The runner leaves sitesSearched out when ChatGPT did not search.
    return {"usedWebSearch": False, "searchResults": [], "sources": [], "citationPills": [],
            "progress": [], "text": "An answer.", **changes}


def item(turn_result, sid="p-0", status="completed", key="result") -> dict:
    return {"scenarioId": sid, "result": {"status": status, "turns": [{key: turn_result}]}}


class TempDirTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name, items) -> Path:
        path = self.dir / name
        path.write_text(json.dumps({"results": items}), encoding="utf-8")
        return path

    def row(self, one_item) -> dict:
        return collect_labels.run_rows(self.write("one.json", [one_item]))[0]

    def run_main(self, results, prompts) -> dict:
        argv = ["collect_labels.py", *map(str, results), "--prompts", str(prompts), "--out-dir", str(self.dir)]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            collect_labels.main()
        with open(self.dir / "labels.csv", encoding="utf-8", newline="") as f:
            return {r["prompt_id"]: r for r in csv.DictReader(f)}


class RowTests(TempDirTest):
    def assert_unusable(self, row, reason):
        self.assertFalse(row["ok"])
        self.assertIsNone(row["label"])
        self.assertIsNone(row["label_conflict"])
        self.assertIn(reason, row["unusable_reason"])

    def test_valid_runs_are_labeled(self):
        for fields, label in ((searched(), 1), (searched(sources=[]), 1), (not_searched(), 0)):
            with self.subTest(label=label, sources=len(fields["sources"])):
                row = self.row(item(fields))
                self.assertTrue(row["ok"])
                self.assertEqual(row["label"], label)
                self.assertFalse(row["label_conflict"])

    def test_missing_renamed_or_null_field_is_unusable(self):
        for make in (searched, not_searched):
            for field in ("usedWebSearch", "searchResults", "sources", "citationPills", "progress", "text"):
                renamed = make()
                renamed[field + "V2"] = renamed.pop(field)
                for case, fields in (("renamed", renamed), ("null", make(**{field: None}))):
                    with self.subTest(make=make.__name__, field=field, case=case):
                        self.assert_unusable(self.row(item(fields)), field)

    def test_unknown_turn_format_is_unusable(self):
        self.assert_unusable(self.row(item(searched(), key="output")), "usedWebSearch")

    def test_empty_response_is_unusable(self):
        for text in ("", " \n"):
            with self.subTest(text=text):
                self.assert_unusable(self.row(item(not_searched(text=text))), "empty response")

    def test_failed_run_and_no_turns_are_unusable(self):
        self.assert_unusable(self.row(item(searched(), status="failed")), "run failed")
        self.assert_unusable(self.row({"scenarioId": "p-0", "result": {"status": "completed", "turns": []}}), "no turns")

    def test_disagreement_is_still_a_conflict(self):
        for fields in (not_searched(usedWebSearch=True), searched(usedWebSearch=False)):
            with self.subTest(flag=fields["usedWebSearch"]):
                row = self.row(item(fields))
                self.assertTrue(row["ok"])
                self.assertTrue(row["label_conflict"])

    def test_older_format_still_works(self):
        yes = {"usedWebSearch": True, "responseText": "An answer.", "sources": [{"url": "x"}]}
        no = {"usedWebSearch": False, "responseText": "An answer."}
        self.assertEqual(self.row(item(yes, key="raw"))["label"], 1)
        self.assertEqual(self.row(item(no, key="raw"))["label"], 0)
        self.assert_unusable(self.row(item({"responseText": "An answer."}, key="raw")), "usedWebSearch")


class MainTests(TempDirTest):
    def prompts(self, needs) -> Path:
        path = self.dir / "prompts.jsonl"
        path.write_text("".join(json.dumps({"prompt_id": p, "text": p, "info_need": n, "length_bin": "short"}) + "\n"
                                for p, n in needs.items()), encoding="utf-8")
        return path

    def test_usable_run_beats_an_unusable_rerun(self):
        good = self.write("a.json", [item(searched())])
        bad = self.write("b.json", [item(not_searched(text=""))])
        labels = self.run_main([good, bad], self.prompts({"p-0": "specific_facts"}))
        self.assertEqual((labels["p-0"]["ok"], float(labels["p-0"]["label"])), ("True", 1.0))

    def test_consistency_by_information_need_ignores_unusable_runs(self):
        results = self.write("r.json", [
            item(searched(), "p-0"), item(searched(), "p-0__r2"), item(not_searched(text=""), "p-0__r3"),
            item(searched(), "p-1"), item(searched(), "p-1__r2"), item(not_searched(), "p-1__r3"),
        ])
        self.run_main([results], self.prompts({"p-0": "current_or_local", "p-1": "specific_facts"}))
        stats = json.loads((self.dir / "label_agreement.json").read_text(encoding="utf-8"))
        self.assertEqual(stats["unanimous_rate"], 0.5)
        self.assertEqual(stats["pairwise_agreement"], 0.5)  # 1 of 1 pairs, then 1 of 3
        self.assertEqual(stats["unstable_prompt_ids"], ["p-1"])
        self.assertEqual(stats["by_info_need"]["current_or_local"]["pairwise_agreement"], 1.0)
        self.assertAlmostEqual(stats["by_info_need"]["specific_facts"]["pairwise_agreement"], 1 / 3)

    @unittest.skipUnless(SMOKE.exists(), "smoke results are not in git")
    def test_smoke_labels_are_unchanged(self):
        labels = self.run_main([SMOKE], ROOT / "data" / "smoke_prompts.jsonl")
        self.assertEqual({p: r["label"] for p, r in labels.items()}, SMOKE_LABELS)


if __name__ == "__main__":
    unittest.main()
