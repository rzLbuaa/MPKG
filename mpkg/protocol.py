"""Time-respecting benchmark selection and the experimental design."""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np

from .io import rows

BASE = (
    "text",
    "private",
    "multimodal",
    "graph",
    "learner",
    "kt",
    "agent_private",
    "agent_multimodal",
    "full",
)
COMPONENTS = ("no_alignment", "no_private", "no_learner", "frozen")
MECHANISMS = ("no_induction", "no_paths", "no_suppression")
DEBUG = ("interpreter", "llm", "trace", "structured", "full")
WEIGHTS = (0.35, 0.25, 0.25, 0.15)
SPLITS = ("dev", "validation", "test")


def simplex():
    for a in range(21):
        for b in range(21 - a):
            for c in range(21 - a - b):
                yield tuple(v / 20 for v in (a, b, c, 20 - a - b - c))


def variants(config):
    plans = {name: (name, {}) for name in BASE + COMPONENTS}
    for i in range(4):
        for sign, delta in (("minus", -0.1), ("plus", 0.1)):
            w = np.array(config.get("weights", WEIGHTS), dtype=float)
            w[i] += delta
            if min(w) < 0:
                raise ValueError("The weight sweep requires all four base weights >= 0.1")
            plans[f"w{i}_{sign}"] = ("full", {"weights": (w / w.sum()).tolist()})
    for prefix, key, values, base in (
        ("align", "alignment", [0.55, 0.60, 0.65], 0.60),
        ("anchors", "anchors", [3, 5, 7], 5),
        ("hops", "hops", [1, 2, 3], 2),
        ("budget", "budget", [4, 6, 8, 10, 12], 8),
    ):
        for value in values:
            if value != config.get(key, base):
                plans[f"{prefix}_{value}"] = ("full", {key: value})
    return plans


def stratify(records, n, seed):
    """Proportional allocation by largest remainder, sampling without replacement."""
    if not 0 < n <= len(records):
        raise ValueError(f"Requested {n} from {len(records)} records")
    groups = defaultdict(list)
    for r in records:
        groups[str(r.get("stratum", r.get("task", "_")))].append(r)
    rng = random.Random(seed)
    quotas = {g: n * len(v) / len(records) for g, v in groups.items()}
    sizes = {g: int(x) for g, x in quotas.items()}
    extra = n - sum(sizes.values())
    for g in sorted(groups, key=lambda g: (sizes[g] - quotas[g], g))[:extra]:
        sizes[g] += 1
    return {r["id"] for g in sorted(groups) for r in rng.sample(groups[g], sizes[g])}


def unique(items, name):
    ids = [r.get("id") for r in items]
    if not all(isinstance(x, str) and x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{name}: nonempty, unique string ids required")


def questions(data, embed, cfg, unit_ids):
    qs = sorted(rows(data / "queries.jsonl"), key=lambda q: (q["time"], q["id"]))
    unique(qs, "queries")
    if not qs:
        raise ValueError("No queries")
    for q in qs:
        if not q.get("family") or not isinstance(q.get("text"), str) or not q["text"].strip():
            raise ValueError(f"Missing assignment family or question in {q['id']}")
        if not isinstance(q["relevant"], list) or set(q["relevant"]) - unit_ids:
            raise ValueError(f"Invalid relevance ids in {q['id']}")
        if not np.isfinite(q["time"]) or ("week" in q and not 3 <= q["week"] <= 12):
            raise ValueError(f"Invalid benchmark time in {q['id']}")
    missing = [q for q in qs if "vector" not in q]
    if missing:
        vecs = embed.encode([q["text"] for q in missing])
        for q, v in zip(missing, vecs, strict=True):
            q["vector"] = v.tolist()
    mat = np.asarray([q["vector"] for q in qs], dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    if not np.isfinite(mat).all() or np.any(norms == 0):
        raise ValueError("Invalid question vectors")
    mat /= norms
    kept = []
    for start in range(0, len(qs), 256):
        sim = mat[start : start + 256] @ mat.T
        for j, row in enumerate(sim):
            if not kept or row[kept].max() < cfg.get("duplicate_threshold", 0.92):
                kept.append(start + j)
    qs = [qs[i] for i in kept]
    sizes = cfg.get("split_sizes", [748, 250, 250])
    if (
        len(sizes) != 3
        or not all(isinstance(v, int) and v > 0 for v in sizes)
        or sum(sizes) != len(qs)
    ):
        raise ValueError(
            f"After near-duplicate filtering {len(qs)} items remain, expected split sizes {sizes}"
        )
    families = {}
    for q, label in zip(qs, np.repeat(SPLITS, sizes).tolist(), strict=True):
        if q.get("split", label) != label:
            raise ValueError(f"Chronological split disagrees with {q['id']}")
        if families.setdefault(q["family"], label) != label:
            raise ValueError(f"Assignment family {q['family']} straddles a chronological boundary")
        q["split"] = label
        if q.get("qa") and label != "test":
            raise ValueError("QA subset must be drawn from the test partition")
    test = [q for q in qs if q["split"] == "test"]
    count = cfg.get("qa_size", 120)
    chosen = {q["id"] for q in test if q.get("qa")} or stratify(test, count, cfg["seed"])
    if len(chosen) != count:
        raise ValueError("Unexpected QA subset size")
    for q in qs:
        q["qa"] = q["id"] in chosen
    return qs


def cases(data, cfg):
    """Use curated cases or take the first buggy submission in each eligible chain."""
    curated = (data / "debug.jsonl").is_file()
    raw = list(rows(data / ("debug.jsonl" if curated else "submissions.jsonl")))
    unique(raw, "debugging corpus")
    held = set(cfg.get("heldout_tasks", []))
    if not curated and not held:
        raise ValueError("Set protocol.heldout_tasks to select debugging tasks")
    selected = {}
    for item in sorted(raw, key=lambda x: (x["time"], x["id"])):
        if held and item["task"] not in held:
            if curated:
                raise ValueError("Unlisted task in held-out cases")
            continue
        if not curated and not isinstance(item.get("correct"), bool):
            raise ValueError("Submissions require a Boolean correct field")
        if item.get("correct", False):
            if curated:
                raise ValueError("Debugging cases must be buggy")
            continue
        key = (
            item["task"],
            item["learner"],
            item.get("chain", item["id"]) if curated else item["chain"],
        )
        if curated and key in selected:
            raise ValueError("Repeated submission chain")
        selected.setdefault(key, item)
    result = list(selected.values())
    n = cfg.get("debug_size", 236)
    if not curated:
        ids = stratify(result, n, cfg["seed"])
        result = [r for r in result if r["id"] in ids]
    if len(result) != n:
        raise ValueError(f"Expected {n} debugging cases, found {len(result)}")
    for case in result:
        if not all(
            isinstance(case.get(k), str) for k in ("task", "learner", "text", "code", "trace")
        ):
            raise ValueError(
                "Each debugging case needs task, learner, text, code and trace strings"
            )
        if not np.isfinite(case["time"]):
            raise ValueError("Invalid debugging case timestamp")
    return result
