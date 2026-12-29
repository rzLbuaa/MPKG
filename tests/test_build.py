import itertools
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mpkg.build import build_graph
from mpkg.encoding import (
    affinity,
    alignment,
    clip_intervals,
    code_segments,
    project,
    segment_source,
    token_windows,
)
from mpkg.retrieval import Engine


class Encoder:
    @staticmethod
    def encode(texts, modality):
        return np.repeat([[1.0, 0.0]], len(texts), axis=0)

    @staticmethod
    def tokens(text):
        return list(map(ord, text))

    @staticmethod
    def decode(tokens):
        return "".join(map(chr, tokens))

    @staticmethod
    def contextual(text):
        return np.eye(2)


class Segmentation(unittest.TestCase):
    def test_equal_windows(self):
        for n in (1, 181, 260, 261, 314, 320, 480, 481, 728, 913):
            windows = list(token_windows(n))
            self.assertEqual(windows[0][0], 0)
            self.assertEqual(windows[-1][1], n)
            for (a, b), (c, d) in itertools.pairwise(windows):
                self.assertEqual(b - c, 40)
                self.assertLessEqual(b - a, 260)
                if n >= 320:
                    self.assertGreaterEqual(d - c, 180)

    def test_code_boundaries(self):
        src = "x = 0\n@wrapper\ndef f():\n    pass\n"
        parts = list(code_segments(src))
        self.assertEqual(parts[1][:2], (2, 4))
        broken = "if (\n" * 161
        segments = list(code_segments(broken))
        self.assertEqual("".join(s[2] for s in segments), broken)
        self.assertTrue(all(25 <= stop - start + 1 <= 80 for start, stop, _ in segments))

    def test_provenance_and_clips(self):
        source = {
            "id": "s",
            "modality": "video",
            "duration": 90,
            "cues": [{"start": 0, "end": 90, "text": "t"}],
            "frames": [{"time": t, "vector": v} for t, v in [(0, [1, 0]), (45, [0, 1])]],
            "roles": ["r"],
        }
        a, b = segment_source(source, Encoder())
        self.assertEqual(b["features"]["image"], [0, 1])
        self.assertEqual(a["end"], b["start"])
        self.assertEqual(b["roles"], ["r"])
        self.assertEqual(len(list(clip_intervals(99))), 3)
        self.assertEqual(b["id"], "s#clip-2")
        slides = list(
            segment_source({"id": "a", "modality": "slide", "pages": ["a", "b"]}, Encoder())
        )
        self.assertEqual(slides[1]["location"], "page-2")

    def test_project_and_align(self):
        params = {"image_W": np.array([[1, 0, 0], [0, 1, 0]]), "image_b": [1, 0]}
        x = project([0, 0, 1], "image", params, 2)
        np.testing.assert_array_equal(x, [1, 0])
        actual = alignment(
            {"text": [0, 1], "image": x},
            [1, 0],
            {"text": 0.4, "image": 0.5},
            time=60,
            anchor=30,
            zeta=0.1,
            delta=30,
        )
        self.assertAlmostEqual(actual, 0.5 + 0.1 / math.e)
        self.assertAlmostEqual(affinity(x, x, {"a"}, {"a", "b"}, True, 0.5, 0.1), 0.85)


class Builder(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.write(
            "concepts",
            {"id": "a", "text": "a"},
            {"id": "b", "text": "b", "vector": [0, 1]},
        )
        self.write("units", {"id": "u", "text": "x", "concepts": ["a"]})
        self.cfg = {"dimension": 2}

    def write(self, filename, *rows):
        (self.root / (filename + ".jsonl")).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8"
        )

    def run_build(self):
        bundle = build_graph(self.root, self.cfg, Encoder())
        json.dumps(bundle, allow_nan=False)
        return bundle

    def test_classifiers_and_intrinsic_predictions(self):
        np.savez(
            self.root / "model.npz",
            entity_labels=["concept", "error"],
            entity_W=np.eye(2) * 5,
            entity_b=np.zeros(2),
            relation_labels=["exhibits", "none"],
            relation_W=[[2, 0, 0, 2, 0], [0] * 5],
            relation_b=np.zeros(2),
        )
        self.write("errors", {"id": "e", "text": "error"})
        self.write(
            "mentions",
            {
                "unit": "u",
                "entities": [
                    {"id": "m", "token": 0, "node": "b"},
                    {"id": "n", "token": 1, "node": "e"},
                ],
                "relations": [{"id": "rel", "src": "m", "dst": "n", "kind": "exhibits"}],
            },
        )
        self.write(
            "audit",
            {"task": "entity", "id": "n", "gold": 0},
            {"task": "relation", "id": "rel", "gold": 1},
        )
        bundle = self.run_build()
        self.assertEqual([x["pred"] for x in bundle["audit"]], [1, 1])
        self.assertIn("b", bundle["units"][0]["concepts"])
        self.assertIn("rel", [e["id"] for e in bundle["edges"]])
        self.cfg["entity_threshold"] = 1.0
        self.assertEqual([x["pred"] for x in self.run_build()["audit"]], [0, 0])

    def test_mixed_nodes_and_alignment_sensitivity(self):
        self.write("nodes", {"id": "t", "type": "task"}, {"id": "l", "type": "learner"})
        self.write(
            "edges",
            {"id": "g", "src": "u", "dst": "t", "kind": "grounds", "weight": 0.7},
        )
        self.write(
            "sources",
            {
                "id": "s",
                "modality": "text",
                "time": 5,
                "text": "t" * 451,
                "private": True,
            },
        )
        self.write(
            "units",
            {
                "id": "u",
                "text": "x",
                "features": {"image": [0, 1]},
                "midpoint": 0,
                "align_to": {"a": 10},
            },
        )
        self.write("audit", {"task": "alignment", "id": "align:a:u", "gold": 1})
        bundle = self.run_build()
        self.assertEqual(bundle["stats"]["nodes"]["private_document"], 1)
        self.assertEqual(bundle["stats"]["units"], 3)
        self.assertEqual(bundle["audit"][0]["pred"], 0)
        self.assertGreater(bundle["edges"][0]["alignment"], 0.55)
        engine = Engine(bundle, [], Encoder(), {"backend": "numpy"}, 3)
        self.assertNotIn("l", engine.pos)
        self.assertNotIn("t", engine.labels)
        self.cfg["alignment_threshold"] = 0.55
        self.assertEqual(self.run_build()["audit"][0]["pred"], 1)

    def test_two_cutoffs_no_future_revisions(self):
        self.write("sources", {"id": "s", "modality": "code", "text": "x=2", "time": 2})
        self.write(
            "edges",
            {
                "id": "e",
                "src": "a",
                "dst": "u",
                "kind": "explains",
                "weight": 0.5,
                "revisions": [{"time": 2, "weight": 0.9}],
            },
        )
        self.write("revisions", {"edge": "e", "time": 3, "weight": 0.3})
        self.write("snapshots", {"time": 1}, {"time": 3})
        b = self.run_build()
        self.assertEqual(b["edges"][0]["weight"], 0.5)
        self.assertEqual([r["weight"] for r in b["edges"][0]["revisions"]], [0.9, 0.3])
        self.assertEqual([s["units"] for s in b["stats"]["snapshots"]], [1, 2])
        self.assertTrue(all(s["update_s"] >= 0 for s in b["stats"]["snapshots"]))
        self.write("snapshots", {"time": 1})
        with self.assertRaisesRegex(ValueError, "excludes"):
            self.run_build()

    def test_prerequisite_direction_and_ontology(self):
        self.write("prerequisites", {"id": "p", "src": "a", "dst": "b", "rule": True})
        self.write("audit", {"task": "prerequisite", "id": "p", "gold": 1})
        self.assertEqual(self.run_build()["audit"][0]["pred"], 0)
        self.cfg["rule_bonus"] = 0.75
        self.assertEqual(self.run_build()["audit"][0]["pred"], 1)
        self.write(
            "edges",
            {"id": "bad", "kind": "prerequisite", "src": "u", "dst": "b", "weight": 1},
        )
        with self.assertRaisesRegex(ValueError, "Ontology"):
            self.run_build()

    def test_unknown_audit_does_not_fabricate_a_negative(self):
        self.write("audit", {"task": "entity", "id": "m", "gold": 1})
        with self.assertRaisesRegex(ValueError, "No prediction"):
            self.run_build()
