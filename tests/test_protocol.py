"""Protocol and response invariants. All inputs are created in temporary memory."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from mpkg.__main__ import configuration
from mpkg.debugging import trace_details
from mpkg.experiment import Experiment
from mpkg.io import load, rows, save_rows
from mpkg.protocol import DEBUG, MECHANISMS, questions, simplex, variants
from mpkg.tuning import objective
from mpkg.tutor import Tutor, release


class Codec:
    cfg = {}

    def tokens(self, text):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))

    def __call__(self, text):
        return np.eye(4)[len(text) % 4]

    def close(self):
        pass


class ProtocolTests(unittest.TestCase):
    def test_grid(self):
        weights = list(simplex())
        self.assertEqual(len(set(weights)), 1771)
        self.assertTrue(all(min(w) >= 0 and abs(sum(w) - 1) < 1e-9 for w in weights))
        self.assertAlmostEqual(objective(1, 1, 5, 2, 1), 0.95)
        settings = variants({})
        self.assertEqual(len(settings) + len(MECHANISMS), 34)
        for _, opts in settings.values():
            self.assertAlmostEqual(sum(opts.get("weights", [1])), 1)

    def test_mask_preserves_boundary_tokens(self):
        tutor = Tutor(Codec(), 0)
        ids = tutor.prompt("evidence", "p->d")
        masked = tutor.prompt("evidence", "p->d", True)
        self.assertEqual(len(ids), len(masked))
        self.assertEqual(tutor.api.decode(ids).replace("p->d", "    "), tutor.api.decode(masked))

    def test_verifier_and_disclosure(self):
        q = {"text": "question", "blocked_patterns": ["secret"]}
        claims = [{"text": t, "ids": ["u"]} for t in ["a", "b", "c", "secret", "e"]]
        verdicts = [
            dict(index=i, ids=["u"], disclosure=False, support="supported", action="retain")
            for i in range(len(claims))
        ]
        verdicts[0].update(support="partial", narrowed="n", action="narrow")
        verdicts[1]["support"] = "unsupported"
        verdicts[2]["disclosure"] = True
        verdicts[4]["ids"] = ["absent"]
        self.assertEqual(release(q, claims, verdicts, {"u"}, True, True), "n [u]")
        self.assertEqual(release(q, claims, verdicts, {"u"}, True, False), "a [u]\nb [u]\ne [u]")

    def test_split_and_cross_family(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            qs = [
                dict(
                    id=str(i),
                    time=i,
                    text=str(i),
                    vector=np.eye(4)[min(i, 3)].tolist(),
                    family=str(i),
                    relevant=[],
                )
                for i in range(5)
            ]
            cfg = dict(split_sizes=[1, 1, 2], qa_size=1, seed=0)
            save_rows(root / "queries.jsonl", qs[::-1])
            self.assertEqual(
                [q["split"] for q in questions(root, None, cfg, set())],
                ["dev", "validation", "test", "test"],
            )
            qs[2]["family"] = qs[1]["family"]
            save_rows(root / "queries.jsonl", qs)
            with self.assertRaisesRegex(ValueError, "boundary"):
                questions(root, None, cfg, set())

    def test_trace(self):
        detail = trace_details("z = b[i]", 'File "main.py", line 1')
        self.assertEqual(detail["names"], ["b", "i", "z"])


class PipelineTests(unittest.TestCase):
    def test_routing_resume_and_scoring(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, out = root / "input", root / "output"
            data.mkdir()
            cfg = configuration()
            cfg["protocol"].update(split_sizes=[1, 1, 2], qa_size=1, debug_size=1, runs=2)
            cfg["build"]["dimension"] = 4
            cfg["retrieval"]["backend"] = "numpy"
            cfg["debug"].update(judge="http", repair="model")
            cfg["tuning"]["enabled"] = False
            cfg["evaluation"]["plots"] = False
            vectors = np.eye(4).tolist()
            save_rows(
                data / "queries.jsonl",
                [
                    dict(
                        id=str(i), time=i + 1, text=str(i), vector=v, family=str(i), relevant=["u"]
                    )
                    for i, v in enumerate(vectors)
                ],
            )
            save_rows(data / "concepts.jsonl", [dict(id="a", text="a", vector=vectors[0])])
            save_rows(
                data / "units.jsonl", [dict(id="u", text="u", vector=vectors[0], concepts=["a"])]
            )
            save_rows(
                data / "debug.jsonl",
                [dict(id="d", task="t", learner="l", time=5, text="t", code="bad", trace="error")],
            )

            class TestEndpoint(Codec):
                def complete(self, prompt, seed, repair=False):
                    user = self.decode(prompt)
                    if repair:
                        return json.dumps({"code": "pass"})
                    if user.startswith("Return one"):
                        return json.dumps({"questions": ["q"]})
                    if user.startswith("List the"):
                        return json.dumps({"next": "STOP"})
                    if user.startswith("Independently"):
                        return json.dumps(
                            {
                                "checks": [
                                    dict(
                                        index=0,
                                        ids=["u"],
                                        disclosure=False,
                                        support="supported",
                                        action="retain",
                                    )
                                ]
                            }
                        )
                    return json.dumps({"claims": [dict(text="A", ids=["u"])]})

            def judge(self, task, code):
                return code == "pass", "trace"

            with patch("mpkg.debugging.Judge.grade", judge):
                Experiment(data, out, cfg, TestEndpoint()).run("all")
            result = load(out / "summary.json")
            self.assertEqual(len(result["retrieval"]["methods"]), 34)
            self.assertEqual(len(result["retrieval"]["tests"]), 9)
            self.assertEqual(len(result["debug"]["methods"]), len(DEBUG))
            self.assertEqual(result["cost"]["full"]["calls"], 2)
            self.assertEqual(result["cost"]["agent_private"]["calls"], 3)
            self.assertEqual(result["cost"]["deploy"]["calls"], 1)
            self.assertEqual(result["ratings"]["pending"], 34 + len(DEBUG))
            key = list(rows(out / "blind_key.jsonl"))
            self.assertEqual(len(key), 34 + len(DEBUG))
            Experiment(data, out, cfg, Codec()).run("qa")
            self.assertEqual(key, list(rows(out / "blind_key.jsonl")))
            cfg["protocol"]["seed"] += 1
            with self.assertRaisesRegex(ValueError, "changed"):
                Experiment(data, out, cfg, Codec())


class BoundaryTests(unittest.TestCase):
    def test_unknown_and_contradictory_actions(self):
        claims = [{"text": "direct"}]
        decision = dict(index=0, ids=["u"], support="supported", disclosure=False, action="remove")
        q = {"text": "?", "insufficient": "empty"}
        self.assertEqual(release(q, claims, [decision], {"u"}, True, True), "empty")
        self.assertEqual(release(q, claims, [decision], {"u"}, True, False), "direct")
        self.assertEqual(release(q, claims, [decision, decision], {"u"}, True, False), "empty")

    def test_grader_separates_expected_output(self):
        from types import SimpleNamespace

        from mpkg.debugging import Judge

        with TemporaryDirectory() as folder:
            data = Path(folder)
            save_rows(
                data / "tests.jsonl",
                [{"task": "t", "tests": [{"stdin": "input", "stdout": "hidden"}]}],
            )
            judge = Judge(data, {"judge": "docker", "repair": "model", "image": "python:3.11-slim"})
            self.addCleanup(judge.service.close)
            result = SimpleNamespace(stdout=json.dumps({"exit": 0, "stdout": "wrong"}))
            with patch("mpkg.debugging.subprocess.run", return_value=result) as invoke:
                self.assertFalse(judge.grade("t", "pass")[0])
            self.assertNotIn("hidden", invoke.call_args.kwargs["input"])
            self.assertIn("--network=none", invoke.call_args.args[0])

    def test_project_queries(self):
        from mpkg.encoding import QueryEncoder

        with TemporaryDirectory() as folder:
            data = Path(folder)
            np.savez(data / "model.npz", text_W=np.eye(4)[::-1], text_b=np.zeros(4))
            encoder = QueryEncoder(Codec(), data, 4)
            np.testing.assert_equal(encoder("q"), np.eye(4)[2])
