"""Properties of candidate generation and evidence selection on in-memory graphs."""

import importlib.util
import json
import unittest

from mpkg.retrieval import Engine


def unit(key, vector=(1, 0), **fields):
    return {
        "id": key,
        "source": key,
        "location": "0",
        "text": key,
        "vector": vector,
        "modality": "text",
    } | fields


def edge(key, src, dst, weight=1.0, **fields):
    return {
        "id": key,
        "src": src,
        "dst": dst,
        "weight": weight,
        "kind": "explains",
    } | fields


def query(**fields):
    return {
        "id": "q",
        "learner": "x",
        "time": 5,
        "text": "q",
        "vector": [1, 0],
    } | fields


def make(units, edges=(), events=(), embed=None, **cfg):
    bundle = {
        "units": units,
        "edges": edges,
        "concepts": [{"id": a, "text": a, "vector": [1, 0]} for a in ("a", "b")],
        "errors": [{"id": "e", "text": "e"}],
    }
    return Engine(bundle, events, embed, cfg, 13)


class Retrieval(unittest.TestCase):
    def test_past_activity_and_neutral_components(self):
        def event(time, **fields):
            return {"time": time, "learner": "x", "concepts": ["a"]} | fields

        events = [
            event(1, error=True),
            event(2, correct=False, difficulty=0.2),
            event(3, mastery={"a": 0.4}, progress=0.7),
            event(4, learner="y", mastery={"a": 1.0}),
            event(4, kind="assessment", correct=True),
            event(5, mastery={"a": 1.0}),
            event(6, correct=True),
        ]
        eng = make([unit("u", concepts=["a"]), unit("v")], events=events)
        p = eng.prepare(query())
        self.assertEqual(p.state["coverage"], {"a": 3})
        self.assertEqual(p.state["progress"], 0.7)
        self.assertEqual(p.state["errors"], {"a": 1.0})
        self.assertAlmostEqual(p.features[0, 2], (0.8 + 0.7) / 2)
        self.assertEqual(p.features[1, 2], 0.5)
        self.assertAlmostEqual(eng.prepare(query(time=0)).features[0, 2], 0.75)
        self.assertTrue(all(eng.prepare(query(), "no_learner").features[:, 2] == 0))
        self.assertEqual(eng.retrieve(query(), "graph")["state"], {})

    def test_kt_updates_after_practice(self):
        e = make(
            [unit("u", concepts=["a"])],
            events=[{"time": 1, "learner": "x", "concepts": ["a"], "correct": True}],
        )
        self.assertAlmostEqual(e.state(query())["mastery"]["a"], 2 / 3)
        post = 0.9 / (0.9 + 0.2)
        self.assertAlmostEqual(
            e.retrieve(query(), "kt")["state"]["mastery"]["a"], post + (1 - post) * 0.1
        )

    def test_timestamp_roles_and_single_location(self):
        eng = make(
            [
                unit("1", roles=["teacher"]),
                unit("2", time=8),
                unit("3", private=True),
                unit("4", [0, 1], source="3"),
                unit("5", [-1, 0], concepts=["a"]),
            ],
            [edge("hidden", "1", "a"), edge("later", "a", "2")],
        )
        out = eng.retrieve(query())
        self.assertEqual(out["ranking"], ["3", "5"])
        self.assertEqual(eng.canonical["4"], "3")
        self.assertIn("1", eng.retrieve(query(roles=["teacher"]))["ranking"])
        self.assertIn("2", eng.retrieve(query(time=8))["ranking"])
        self.assertEqual(set(eng.retrieve(query(), "no_private")["ranking"]), {"4", "5"})
        json.dumps(out, allow_nan=False)

    def test_snapshot_paths_and_direction(self):
        eng = make(
            [unit("1", concepts=["a"]), unit("2", [-1, 0])],
            [
                edge("concept", "a", "b", 1.1, kind="prerequisite"),
                edge(
                    "resource",
                    "2",
                    "b",
                    0.2,
                    revisions=[{"time": 3, "weight": 0.8}, {"time": 6, "weight": 0.0}],
                ),
            ],
            k0=1,
        )
        updated = eng.retrieve(query())
        frozen = eng.retrieve(query(), "frozen")
        self.assertEqual(updated["ranking"], frozen["ranking"])
        self.assertAlmostEqual(updated["paths"][0]["score"], 0.4)
        self.assertAlmostEqual(frozen["paths"][0]["score"], 0.1)
        path = updated["paths"][0]
        self.assertEqual([e["src"] for e in path["edges"]], ["a", "2"])
        self.assertEqual(eng.retrieve(query(), "full", {"hops": 1})["ranking"], ["1"])
        self.assertEqual(eng.retrieve(query(), "kt")["paths"], [])

    def test_hops_prerequisites_and_repair(self):
        units = [unit("1", concepts=["a"]), unit("2", [0, 1])]
        edges = [
            edge("a_b", "a", "b", kind="prerequisite"),
            edge("b_e", "b", "e", kind="exhibits"),
            edge("e_u", "e", "2", kind="repair-suggests", error_type="type"),
        ]
        e = make(units, edges, hops=3, k0=1)
        self.assertEqual(e.retrieve(query())["ranking"], ["1"])
        path = e.retrieve(query(error_type="type"))["paths"][0]
        self.assertAlmostEqual(path["score"], 1 / 3)
        edges[0].update(src="b", dst="a")
        reverse = make(units, edges, hops=3, k0=1)
        self.assertFalse(reverse.retrieve(query(error_type="type"))["paths"])

    def test_alignment_and_temporal_cutoffs(self):
        e = make(
            [unit("1"), unit("2", [0, 1])],
            [
                edge("aligned", "a", "1", alignment=0.60),
                edge("later", "a", "2", time=4),
            ],
            k0=1,
        )
        self.assertEqual(e.retrieve(query())["ranking"], ["1", "2"])
        self.assertEqual(e.retrieve(query(), "no_alignment")["ranking"], ["1"])
        self.assertEqual(e.retrieve(query(), overrides={"alignment": 0.65})["ranking"], ["1"])
        self.assertEqual(e.retrieve(query(), overrides={"cutoff": 3})["ranking"], ["1"])

    def test_diversity_does_not_change_evaluation_ranking(self):
        e = make(
            [unit("1", [0.8, 0.6]), unit("2", [0.8, 0.6]), unit("3", [0.79, -0.61])],
            weights=[1, 0, 0, 0],
            budget=2,
        )
        p = e.prepare(query())
        selected = e.rerank(p)
        plain = e.rerank(p, {"induction": False})
        self.assertEqual(selected["ranking"], plain["ranking"])
        self.assertEqual([u["id"] for u in plain["units"]], plain["ranking"][:2])
        self.assertEqual([u["id"] for u in selected["units"]], ["1", "3"])
        self.assertEqual(e.rerank(p, {"budget": 0})["ranking"], plain["ranking"])
        with self.assertRaises(ValueError):
            e.rerank(p, {"anchors": 1})

    def test_lexicographic_coverage(self):
        e = make(
            [unit("1", concepts=["a", "b"]), unit("2"), unit("3")],
            [
                edge("A", "a", "1"),
                edge("B", "b", "1", 0.95),
                edge("C", "a", "2", 0.9),
                edge("D", "b", "3", 0.3),
            ],
            weights=[0, 1, 0, 0],
        )
        out = e.retrieve(query())
        self.assertEqual([p["edges"][0]["id"] for p in out["paths"]], ["A", "D", "C", "B"])
        limited = e.retrieve(query(), overrides={"budget": 1})
        self.assertEqual({p["unit"] for p in limited["paths"]}, {"1"})

    def test_empty_authorized_set_and_baseline_indexes(self):
        e = make([unit("image", modality="image"), unit("code", modality="code")])
        self.assertEqual(e.retrieve(query(), "text")["ranking"], [])
        self.assertEqual(e.retrieve(query(), "private")["ranking"], ["code"])
        self.assertEqual(set(e.retrieve(query(), "multimodal")["ranking"]), {"image", "code"})
        hidden = make([unit("1", roles=["staff"])])
        self.assertEqual(hidden.retrieve(query())["units"], [])

    def test_search_planner_followup_and_stop(self):
        texts = []

        def embed(text):
            texts.append(text)
            return [1, 0] if text == "first" else [0, 1]

        class Planner:
            def plan(self, task):
                if "relevant" in task:
                    raise RuntimeError("planner saw relevance judgments")
                return ["first", "unused"]

            def check(self, task, units):
                return self.next

        agent = Planner()
        e = make([unit("z"), unit("v", [0, 1])], embed=embed, k0=1)
        agent.next = "second"
        out = e.retrieve(query(relevant=["v"]), "agent_private", agent=agent)
        self.assertEqual(texts, ["first", "second"])
        self.assertEqual(out["ranking"], ["v", "z"])
        self.assertEqual(out["costs"]["searches"], 2)
        self.assertFalse(out["state"])
        agent.next = "STOP"
        self.assertEqual(
            e.retrieve(query(), "agent_multimodal", agent=agent)["costs"]["searches"], 1
        )

    @unittest.skipUnless(importlib.util.find_spec("faiss"), "FAISS optional")
    def test_hnsw_authorized_subset(self):
        e = make(
            [unit("u", roles=["staff"]), unit("v", [0, 1]), unit("w", [-1, 0])],
            backend="faiss",
            k0=1,
        )
        e.warmup()
        self.assertGreater(e.index_bytes(), 0)
        self.assertEqual(e.retrieve(query())["ranking"], ["v"])
        self.assertEqual(e.retrieve(query(roles=["staff"]))["ranking"], ["u"])
