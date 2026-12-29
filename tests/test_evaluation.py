"""Exercise the experimental units, blinding controls and statistics in memory."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind, ttest_rel

from mpkg import evaluation as ev
from mpkg.io import rows, save_rows


class MetricTests(unittest.TestCase):
    def test_distinct_locations_cutoff_and_full_rr(self):
        self.assertFalse(any(ev.retrieval_metrics(["x"], []).values()))
        ranking = list(map(str, range(15)))
        m = ev.retrieval_metrics(ranking, ["10"])
        self.assertEqual(m["recall"], 0)
        self.assertEqual(m["ndcg"], 0)
        self.assertAlmostEqual(m["mrr"], 1 / 11)
        m = ev.retrieval_metrics(["x", "x", "y"], ["y", "z"])
        self.assertEqual(m["recall"], 0.5)
        self.assertEqual(m["mrr"], 0.5)
        self.assertAlmostEqual(m["ndcg"], 1 / (1 + math.log2(3)))

    def test_query_level_comparisons(self):
        table = []
        for method in ("kt", "agent_private", "agent_multimodal", "full"):
            for run in range(5):
                for q in range(4):
                    value = (q + run) / 10 if method == "full" else 0.2
                    table.append(
                        {
                            "method": method,
                            "id": str(q),
                            "run": run,
                            "recall": value,
                            "mrr": value,
                            "ndcg": value,
                        }
                    )
        s = ev.retrieval_summary(table)
        self.assertAlmostEqual(s["methods"]["full"]["recall_sd"], np.std(np.arange(5) / 10, ddof=1))
        self.assertEqual(len(s["tests"]), 9)
        test = s["tests"][0]
        expected = ttest_rel([0.2, 0.3, 0.4, 0.5], [0.2] * 4)
        self.assertEqual(test["df"], 3)
        self.assertAlmostEqual(test["p"], expected.pvalue)
        self.assertAlmostEqual(test["ci95"][0], expected.confidence_interval().low)
        self.assertAlmostEqual(test["holm_p"], min(1, 9 * expected.pvalue))
        self.assertIn("full", ev.retrieval_summary(table[:-1])["incomplete"])
        with self.assertRaises(ValueError):
            ev.retrieval_summary(table + table[:1])

    def test_post_ranking_invariance_holds_within_query(self):
        records = [
            {"method": method, "id": index, "run": 0, "mrr": value, "recall": value, "ndcg": value}
            for method, pair in (("full", (0, 1)), ("no_paths", (1, 0)))
            for index, value in enumerate(pair)
        ]
        with self.assertRaises(ValueError):
            ev.retrieval_summary(records)

    def test_holm_and_agreement(self):
        np.testing.assert_allclose(ev.holm([0.04, 0.01, 0.011, 0.4]), [0.08, 0.04, 0.04, 0.4])
        self.assertEqual(ev.fleiss_kappa([[1, 1, 1], [0, 0, 0]]), 1)
        self.assertEqual(ev.ordinal_alpha([[1, 1, 1], [5, 5, 5]]), 1)
        self.assertLess(ev.ordinal_alpha([[1, 5], [5, 1]]), 0)
        self.assertIsNone(ev.ordinal_alpha([[2, 2]]))
        with self.assertRaises(ValueError):
            ev.ordinal_alpha([[0, 1]])

    def test_audit(self):
        decisions = [
            {"id": i, "task": "relation", "gold": x, "pred": y}
            for i, (x, y) in enumerate(((1, 1), (0, 1), (0, 0)))
        ]
        task = ev.audit_summary(decisions)["tasks"]["relation"]
        self.assertAlmostEqual(task["f1"], 2 / 3)
        self.assertEqual(task["recall"], 1.0)
        self.assertEqual(task["precision"], 0.5)

    def test_classroom_families_and_effect_size(self):
        groups = {"access": [1, 2, 5], "comparison": [1, 2, 2, 3]}
        records = [
            dict(
                id=f"{k}{i}",
                group=k,
                **dict.fromkeys(("entrance",) + ev.COMMON + ev.INTERFACE, value),
            )
            for k, values in groups.items()
            for i, value in enumerate(values)
        ]
        s = ev.classroom_summary(records)
        expected = ttest_ind(*groups.values(), equal_var=False)
        self.assertAlmostEqual(s["grade"]["p"], expected.pvalue)
        self.assertEqual(s["entrance"]["df"], 5)
        self.assertIn("holm_7", s["grade"])
        self.assertIn("holm_9", s["grade"])
        pooled = math.sqrt(sum(np.var(v, ddof=1) * (len(v) - 1) for v in groups.values()) / 5)
        self.assertAlmostEqual(s["grade"]["g"], (1 - 3 / 19) * (8 / 3 - 2) / pooled)
        for row in records:
            if row["group"] == "comparison":
                row["graph_visits"] = ""
        missing = ev.classroom_summary(records)
        self.assertNotIn("holm_9", missing["grade"])
        self.assertEqual(missing["graph_visits"]["comparison"]["n"], 0)

    def test_cumulative_debug_and_cost(self):
        records = [
            {
                "id": str(i),
                "method": m,
                "first": i == 0,
                "second": (None if i == 0 else m == "full"),
                "error_type": "logic",
            }
            for i in range(3)
            for m in ["full", "structured"]
        ]
        report = ev.debug_summary(records)
        self.assertEqual(report["error_counts"]["logic"], 3)
        self.assertEqual(report["methods"]["full"]["cumulative"], 3)
        self.assertEqual(report["contrasts"][0]["cumulative_cases"], 2)
        with self.assertRaises(ValueError):
            ev.debug_summary([{"id": 1, "method": "full", "first": False, "second": None}])
        costs = ev.cost_summary(
            [
                {"method": "full", "id": i, "costs": {"calls": 2, "latency_s": t}}
                for i, t in enumerate((1, 1, 5))
            ]
        )
        self.assertEqual(costs["full"]["latency_s"], 1)


class ReviewerTests(unittest.TestCase):
    def test_paired_context_resume_and_integrity(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            items = [
                {
                    "id": "q",
                    "method": m,
                    "task": "qa",
                    "question": "?",
                    "answer": "!",
                    "units": [{"id": "s", "score": 1.0, "text": "x"}],
                }
                for m in ("full", "no_induction", "no_paths")
            ]
            items[1]["units"][0]["text"] = "y"
            ev.blind(items, out, 1)
            pack = list(rows(out / "blind/qa.jsonl"))
            self.assertEqual(pack[0]["references"], pack[1]["references"])
            self.assertEqual(len(pack[0]["references"]["units"]), 2)
            self.assertNotIn("score", pack[0]["units"][0])
            self.assertNotIn("method", pack[0])
            ev.blind(items[::-1], out, 1)
            self.assertEqual(list(rows(out / "blind/qa.jsonl")), pack)
            items[0]["answer"] = "changed"
            with self.assertRaises(ValueError):
                ev.blind(items, out, 1)

    def test_independent_scores_consensus_and_step_weighting(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            items = [
                {"id": str(i), "method": "full", "task": "qa", "question": "?", "answer": "!"}
                for i in (1, 2)
            ]
            save_rows(out / "responses.jsonl", items)
            ev.blind(items, out, 5)
            ids = [r["blind_id"] for r in rows(out / "blind_key.jsonl")]
            ratings = [
                {
                    "blind_id": bid,
                    "rater": str(i),
                    "fit": score,
                    "coherence": 3,
                    "groundedness": 4,
                    "correctness": 4,
                }
                for bid in ids
                for i, score in enumerate((1, 3, 4))
            ]
            save_rows(out / "ratings.jsonl", ratings)
            pending = ev.rating_summary(out, items)
            self.assertNotIn("fit", pending["qa"]["full"])
            self.assertEqual(pending["pending"], 4)
            save_rows(
                out / "adjudication.jsonl",
                [
                    {"blind_id": ids[0], "fit": 4, "inspected": 4, "supported": 2},
                    {"blind_id": ids[1], "fit": 3, "inspected": 1, "supported": 1},
                ],
            )
            report = ev.summarize(out, out, {"plots": False})
            json.dumps(report, allow_nan=False)
            qa = report["ratings"]["qa"]["full"]
            self.assertEqual(qa["fit"], 3.5)
            self.assertEqual(qa["cpf"], 3 / 5)
            self.assertEqual(report["ratings"]["pending"], 0)
            save_rows(out / "ratings.jsonl", ratings + ratings[:1])
            with self.assertRaises(ValueError):
                ev.rating_summary(out, items)


if __name__ == "__main__":
    unittest.main()
