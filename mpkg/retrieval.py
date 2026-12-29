"""Access-controlled candidate retrieval and two-budget subgraph induction."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np


def _unit_vector(values, dimension=None):
    v = np.asarray(values, dtype=np.float32)
    if v.ndim != 1 or (dimension is not None and v.size != dimension):
        raise ValueError(f"expected a vector of dimension {dimension}, got shape {v.shape}")
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("embeddings must be finite and nonzero")
    return v / norm


def _similarity(cosine):
    return 0.5 * (1 + np.clip(cosine, -1.0, 1.0))


def _probability(value):
    x = float(value)
    if not 0 <= x <= 1:
        raise ValueError("learner features and difficulty must be in [0, 1]")
    return x


def _confidence(value):
    x = float(value)
    if not isfinite(x):
        raise ValueError("edge confidence must be finite")
    return min(1.0, max(0.0, x))


def _trace(prior, correct, *, learn, guess, slip):
    """Bayesian knowledge tracing update after a practice opportunity."""
    known = prior * ((1 - slip) if correct else slip)
    unknown = (1 - prior) * (guess if correct else (1 - guess))
    posterior = known / (known + unknown)
    return posterior + (1.0 - posterior) * learn


_DEFAULTS = {
    "backend": "numpy",
    "M": 32,
    "ef_search": 128,
    "k0": 12,
    "anchors": 5,
    "hops": 2,
    "alignment": 0.60,
    "weights": (0.35, 0.25, 0.25, 0.15),
    "budget": 8,
    "connectors": 4,
    "rho": 0.10,
    "induction": True,
    "recent_errors": 20,
    "bkt": {"learn": 0.10, "guess": 0.20, "slip": 0.10},
    "text_modalities": ("text",),
    "private_modalities": ("text", "code", "slide", "transcript", "trace", "audio"),
}

_FULL = {"full", "no_alignment", "no_private", "no_learner", "frozen"}
_GRAPH = _FULL | {"graph", "kt"}
_AGENT = {"agent_private", "agent_multimodal"}
_PRIVATE = {"learner", "private", "agent_private"}
_SUPPORTED = _GRAPH | _AGENT | _PRIVATE | {"text", "multimodal"}


def _index_name(method):
    if method not in _SUPPORTED:
        raise ValueError(f"unknown retrieval method {method!r}")
    if method in _PRIVATE:
        return "private"
    return "text" if method == "text" else "multimodal"


def _id_map(rows):
    out = {}
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key or key in out:
            raise ValueError(f"missing or duplicate identifier {key!r}")
        out[key] = row
    return out


def _roles(record):
    roles = record.get("roles", [])
    if not isinstance(roles, (tuple, list, set, frozenset)) or not all(
        isinstance(role, str) and role for role in roles
    ):
        raise ValueError("roles must be a collection of nonempty strings")
    return frozenset(roles)


def _public_unit(row):
    return {k: row[k] for k in ("id", "source", "location", "text")}


class _History:
    def __init__(self, events, config):
        self.window = int(config["recent_errors"])
        if self.window < 1:
            raise ValueError("recent_errors must be positive")
        self.bkt = _DEFAULTS["bkt"] | config["bkt"]
        if not all(0 < x < 1 for x in self.bkt.values()):
            raise ValueError("BKT parameters must lie strictly between 0 and 1")
        self.events = defaultdict(list)
        for event in events:
            if not event["learner"] or not isfinite(event["time"]):
                raise ValueError("each event needs a learner and a finite timestamp")
            self.events[event["learner"]].append(event)
        for rows in self.events.values():
            rows.sort(key=lambda e: e["time"])

    def before(self, query, tracing):
        """Use only past practice and activity. Ignore grades and assessment labels."""
        learner = query.get("learner")
        events = self.events.get(learner, ())
        limit = bisect_left(events, query["time"], key=lambda e: e["time"])
        recent = deque(maxlen=self.window)
        coverage, attempts, successes = Counter(), Counter(), Counter()
        mastery = {}
        difficulty = progress = 0.5
        for i in range(limit):
            event = events[i]
            if event.get("kind") in {"assessment", "grade"}:
                continue
            concepts = tuple(dict.fromkeys(event.get("concepts", ())))
            coverage.update(concepts)
            correct = event.get("correct")
            if correct is not None:
                if not isinstance(correct, bool):
                    raise ValueError("practice correctness must be a boolean")
                for a in concepts:
                    if tracing:
                        mastery[a] = _trace(mastery.get(a, 0.5), correct, **self.bkt)
                    else:
                        attempts[a] += 1
                        successes[a] += int(correct)
                        mastery[a] = (1 + successes[a]) / (2 + attempts[a])
            if event.get("error") or correct is False:
                recent.append(concepts)
            for a, value in event.get("mastery", {}).items():
                mastery[a] = _probability(value)
            difficulty = _probability(event.get("difficulty", difficulty))
            progress = _probability(event.get("progress", progress))
        counts = Counter(a for tags in recent for a in tags)
        return {
            "mastery": mastery,
            "errors": {a: count / len(recent) for a, count in counts.items()},
            "error_count": len(recent),
            "coverage": dict(coverage),
            "difficulty": difficulty,
            "progress": progress,
        }


def _need(state, a, tracing=False):
    mastery = state["mastery"].get(a, 0.5)
    if tracing:
        return 1.0 - mastery
    errors = state["errors"].get(a, 0.0) if state["error_count"] else 0.5
    return 0.5 * (1.0 - mastery + errors)


@dataclass(frozen=True, slots=True)
class _Edge:
    id: str
    src: str
    dst: str
    kind: str
    initial: float
    time: float
    error_type: str | None
    alignment: float | None
    revisions: tuple

    def weight(self, cutoff, frozen):
        if not self.revisions or frozen:
            return self.initial
        i = bisect_right(self.revisions, cutoff, key=lambda item: item[0])
        return self.revisions[i - 1][1] if i else self.initial

    def show(self, weight):
        return {
            "id": self.id,
            "src": self.src,
            "dst": self.dst,
            "kind": self.kind,
            "weight": weight,
        }


@dataclass(frozen=True, slots=True)
class _Path:
    anchor: str
    unit: int
    edges: tuple
    score: float


@dataclass
class _Prepared:
    method: str
    config: dict
    indices: np.ndarray
    features: np.ndarray
    state: dict
    anchors: list
    paths: dict
    costs: dict
    similarities: dict


class Engine:
    """Retrieve from one graph version. Build a new engine after materializing updates."""

    def __init__(self, bundle, events, embed, config, seed):
        self.config = _DEFAULTS | config
        self.embed = embed
        self.seed = int(seed)
        if self.config["backend"] not in {"numpy", "faiss"}:
            raise ValueError("backend must be 'numpy' or 'faiss'")
        self.history = _History(events, self.config)
        units = _id_map(bundle["units"])
        if not units:
            raise ValueError("empty evidence index")
        self.concepts = _id_map(bundle["concepts"])
        errors = _id_map(bundle.get("errors", []))
        self.labels = {k: row.get("text", k) for k, row in (self.concepts | errors).items()}
        node_times = {k: row.get("time", -np.inf) for k, row in (self.concepts | errors).items()}
        self.node_times = node_times
        auxiliary = _id_map(bundle.get("nodes", []))
        if units.keys() & self.labels.keys() or errors.keys() & self.concepts.keys():
            raise ValueError("concepts, errors and evidence must have disjoint IDs")
        self.units = sorted(units.values(), key=lambda u: (u["source"], u["id"]))
        self.pos = {u["id"]: i for i, u in enumerate(self.units)}
        self.ids = np.array(list(self.pos), dtype=object)
        self.vectors = np.stack([_unit_vector(u["vector"]) for u in self.units])
        self.dim = self.vectors.shape[1]
        self.concept_vectors = {
            a: _unit_vector(row["vector"], self.dim) for a, row in self.concepts.items()
        }
        self.tags = []
        self.roles = []
        self.locations = []
        self.canonical = {}
        canonical = {}
        for u in self.units:
            tags = frozenset(u.get("concepts", ()))
            if not tags.issubset(self.concepts):
                raise ValueError(f"unknown concept tag on {u['id']}")
            self.tags.append(tags)
            self.roles.append(_roles(u))
            loc = (u["source"], str(u["location"]))
            self.locations.append(loc)
            self.canonical[u["id"]] = canonical.setdefault(loc, u["id"])
        self.aliases = len(canonical) != len(units)
        self.released = np.array([float(u.get("time", -np.inf)) for u in self.units])
        self.private = np.array([u.get("private", False) for u in self.units], dtype=bool)
        self.approved = np.array([int(bool(u.get("approved", False))) for u in self.units])
        self.difficulty = [_probability(u.get("difficulty", 0.5)) for u in self.units]
        self.adjacency = defaultdict(list)
        self.alignments = defaultdict(list)
        for key, raw in _id_map(bundle["edges"]).items():
            src, dst, kind = raw["src"], raw["dst"], raw["kind"]
            if src in auxiliary or dst in auxiliary:
                continue
            if (
                src not in self.pos
                and src not in self.labels
                or dst not in self.pos
                and dst not in self.labels
            ):
                raise ValueError(f"edge {key} has an unknown endpoint")
            if kind == "prerequisite" and not raw.get("documented", True):
                continue
            revs = sorted(raw.get("revisions", ()), key=lambda r: r["time"])
            edge = _Edge(
                key,
                src,
                dst,
                kind,
                _confidence(raw["weight"]),
                max(
                    float(raw.get("time", -np.inf)),
                    node_times.get(src, -np.inf),
                    node_times.get(dst, -np.inf),
                ),
                raw.get("error_type"),
                raw.get("alignment"),
                tuple((float(r["time"]), _confidence(r["weight"])) for r in revs),
            )
            for a, b in ((src, dst), (dst, src)):
                if a not in self.labels or (a == dst and kind == "prerequisite"):
                    continue
                self.adjacency[a].append((b, edge))
                if a in self.concepts and b in self.pos and edge.alignment is not None:
                    self.alignments[self.pos[b]].append((a, edge))
        self.permutation = np.random.default_rng(self.seed).permutation(len(units))
        self.tie_order = np.argsort(self.permutation)
        self._indexes = {}
        self.index_s = 0.0

    def _index(self, method):
        name = _index_name(method)
        if name not in self._indexes:
            start = perf_counter()
            ids = self.permutation
            if name != "multimodal":
                modalities = self.config[f"{name}_modalities"]
                mask = np.array(
                    [u.get(f"{name}_index", u["modality"] in modalities) for u in self.units],
                    dtype=bool,
                )
                ids = ids[mask[ids]]
            index = None
            if self.config["backend"] == "faiss":
                import faiss

                index = faiss.IndexHNSWFlat(self.dim, self.config["M"], faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efSearch = self.config["ef_search"]
                if ids.size:
                    index.add(self.vectors[ids])
            self._indexes[name] = ids, index
            self.index_s += perf_counter() - start
        return self._indexes[name]

    def warmup(self, query=None, method=None):
        """Initialize ANN indexes outside the request timer."""
        for name in ("text", "private", "multimodal") if method is None else (method,):
            self._index(name)

    def index_bytes(self, method="full"):
        ids, index = self._index(method)
        if index is None:
            return int(ids.size * self.dim * self.vectors.itemsize)
        import faiss

        return int(faiss.serialize_index(index).nbytes)

    def state(self, query):
        return self.history.before(query, tracing=False)

    def _allowed(self, query, method, cutoff):
        roles = _roles(query)
        allowed = self.released <= cutoff
        if method == "no_private":
            allowed &= ~self.private
        allowed &= np.fromiter(
            (not acl or not acl.isdisjoint(roles) for acl in self.roles),
            dtype=bool,
            count=len(self.units),
        )
        return allowed

    def _search(self, vector, method, allowed, k):
        ids, index = self._index(method)
        valid = np.flatnonzero(allowed[ids])
        count = min(k, len(valid))
        if not count:
            return []
        if index is not None:
            import faiss

            params = faiss.SearchParametersHNSW()
            params.efSearch = self.config["ef_search"]
            if valid.size != ids.size:
                selector = faiss.IDSelectorBatch(valid.astype(np.int64, copy=False))
                params.sel = selector
            _, labels = index.search(vector[None, :], count, params=params)
            hits = labels[0]
            if np.all(hits >= 0) and np.all(allowed[ids[hits]]):
                # Keep the seeded insertion order for exact ties.
                valid = np.sort(hits)
            # A very selective ACL can yield fewer ANN hits than requested.
            # Refill by exact cosine over the same eligible set in that case.
        candidates = ids[valid]
        cosines = np.einsum("ij,j->i", self.vectors[candidates], vector)
        order = np.argsort(-cosines, kind="stable")[:count]
        return [(int(candidates[i]), float(cosines[i])) for i in order]

    def _agent_search(self, query, method, agent, search):
        if agent is None:
            raise ValueError(f"{method} requires a planner and checker")
        task = {k: query[k] for k in ("id", "text", "constraints", "error_type") if k in query}
        questions = agent.plan(task)
        if not isinstance(questions, list) or not 1 <= len(questions) <= 2:
            raise ValueError("planner must return one or two questions")
        next_text = questions[0]
        best = {}
        for step in range(2):
            before = len(best)
            if not isinstance(next_text, str) or not next_text.strip():
                raise ValueError("empty search question")
            hits = search(next_text)
            for rank, (i, cosine) in enumerate(hits):
                loc = self.locations[i]
                uid = self.units[i]["id"]
                candidate = (-cosine, rank, uid, i)
                if loc in best:
                    prev = best[loc]
                    # Preserve the best within-step rank across searches.
                    winner = min(prev, candidate)
                    candidate = (winner[0], min(rank, prev[1]), winner[2], winner[3])
                best[loc] = candidate
            merged = sorted(best.values())
            follow = agent.check(task, [_public_unit(self.units[row[3]]) for row in merged])
            if step or len(best) == before or follow.strip().upper() == "STOP":
                break
            next_text = follow.strip() or (questions[1] if len(questions) > 1 else "")
            if not next_text:
                break
        return [(row[3], -row[0]) for row in merged]

    def _expand(self, anchors, admissible, allowed, cutoff, cfg, frozen):
        """Enumerate simple paths using a single batched neighborhood per query."""
        paths = defaultdict(list)
        # Cache the checked neighbors, including revised weights, for shared branches.
        neighbors = {}

        def visit(anchor, node, seen, chain, confidence):
            if node not in neighbors:
                adjacent = []
                for dst, edge in self.adjacency[node]:
                    if not admissible(edge):
                        continue
                    if dst in self.pos and not allowed[self.pos[dst]]:
                        continue
                    adjacent.append((dst, edge, edge.weight(cutoff, frozen)))
                neighbors[node] = adjacent
            for dst, edge, w in neighbors[node]:
                if dst in seen:
                    continue
                product = confidence * w
                next_chain = chain + ((edge, w),)
                if dst in self.pos:
                    i = self.pos[dst]
                    paths[i].append(_Path(anchor, i, next_chain, product / len(next_chain)))
                elif len(next_chain) < cfg["hops"]:
                    visit(anchor, dst, seen | {dst}, next_chain, product)

        for a in anchors:
            visit(a, a, {a}, (), 1.0)
        return paths

    def prepare(self, query, method="full", overrides=None, agent=None):
        """Compute the four features once for all reranking weights and budgets."""
        _index_name(method)
        cfg = self.config | (overrides or {})
        if cfg["hops"] not in (1, 2, 3) or cfg["k0"] < 1 or cfg["anchors"] < 0:
            raise ValueError("expected 1–3 hops, at least one seed and nonnegative anchors")
        if not isfinite(query["time"]):
            raise ValueError("query time must be finite")
        cutoff = min(query["time"], cfg.get("cutoff", np.inf))
        allowed = self._allowed(query, method, cutoff)
        costs = {
            "searches": 0,
            "graph_queries": int(method in _GRAPH),
            "vector_s": 0.0,
            "graph_s": 0.0,
        }
        vector = None

        def search(text):
            nonlocal vector
            start = perf_counter()
            raw = query.get("vector") if text == query["text"] else None
            vector = _unit_vector(self.embed(text) if raw is None else raw, self.dim)
            hits = self._search(vector, method, allowed, cfg["k0"])
            costs["vector_s"] += perf_counter() - start
            costs["searches"] += 1
            return hits

        if method in _AGENT:
            hits = self._agent_search(query, method, agent, search)
        else:
            hits = search(query["text"])
        start = perf_counter()
        state = {}
        if method in _FULL | {"learner", "kt"}:
            state = self.history.before(query, tracing=method == "kt")
        seed_scores = {i: (1 + max(-1.0, min(cos, 1.0))) / 2 for i, cos in hits}
        anchors, paths = [], {}
        tag_cache = {}

        def admissible(edge):
            if edge.time > cutoff:
                return False
            if edge.alignment is not None and (
                method == "no_alignment" or edge.alignment < cfg["alignment"]
            ):
                return False
            if edge.kind in {"repair", "repair-suggests", "repair_suggests"}:
                return bool(edge.error_type) and edge.error_type == query.get("error_type")
            return True

        def tags(i):
            if i not in tag_cache:
                result = {a for a in self.tags[i] if self.node_times[a] <= cutoff}
                if method in _GRAPH:
                    result = result.union(a for a, e in self.alignments.get(i, ()) if admissible(e))
                tag_cache[i] = result
            return tag_cache[i]

        def need(a):
            return _need(state, a, method == "kt") if state else 0.5

        if method in _GRAPH:
            best = {}
            for i, s in seed_scores.items():
                for a in tags(i):
                    best[a] = max(best.get(a, 0.0), s)

            def anchor_key(a):
                semantic = float(_similarity(self.concept_vectors[a] @ vector))
                return -(semantic + best[a] + need(a)) / 3, a

            anchors = sorted(best, key=anchor_key)[: cfg["anchors"]]
            paths = self._expand(anchors, admissible, allowed, cutoff, cfg, method == "frozen")
            indices = np.array(sorted(seed_scores.keys() | paths.keys()), dtype=np.int64)
        else:
            indices = np.array(list(seed_scores), dtype=np.int64)

        features = np.zeros((len(indices), 4), dtype=float)
        if method in _GRAPH:
            cosines = np.einsum("ij,j->i", self.vectors[indices], vector)
            features[:, 0] = _similarity(cosines)
        else:
            features[:, 0] = list(seed_scores.values())
        for row, i in enumerate(indices):
            if method in _GRAPH:
                features[row, 1] = max((p.score for p in paths.get(i, ())), default=0.0)
                if method != "no_private":
                    features[row, 3] = self.approved[i]
            if state and method != "no_learner":
                match = 1 - abs(self.difficulty[i] - state["difficulty"])
                features[row, 2] = max((0.5 * (need(a) + match) for a in tags(i)), default=0.5)
        if method in _GRAPH:
            costs["graph_s"] = perf_counter() - start
        return _Prepared(method, cfg, indices, features, state, anchors, paths, costs, {})

    def _select(self, prepared, scores, order, cfg):
        """Eq. (9), with a lazily cached cosine row for each chosen unit."""
        count = min(int(cfg["budget"]), len(order))
        if prepared.method not in _FULL or not cfg["induction"] or not cfg["rho"]:
            return order[:count]
        active = np.full(len(scores), -np.inf)
        active[order] = scores[order]
        chosen = []
        redundancy = np.zeros(len(scores))
        matrix = None
        for _ in range(count):
            row = int(np.argmax(active - cfg["rho"] * redundancy))
            chosen.append(row)
            active[row] = -np.inf
            if len(chosen) == count:
                break
            cache = prepared.similarities
            if row not in cache:
                if matrix is None:
                    matrix = self.vectors[prepared.indices]
                cache[row] = _similarity(np.einsum("ij,j->i", matrix, matrix[row]))
            np.maximum(redundancy, cache[row], out=redundancy)
        return chosen

    def _connect(self, prepared, selected, cfg):
        """Eq. (10). Each edge is displayed in its stored direction."""
        if prepared.method not in _FULL:
            return []
        remaining = [p for i in selected for p in prepared.paths.get(i, ())]
        units, anchors, result = set(), set(), []

        def path_key(p):
            return (
                p.unit in units,
                p.anchor in anchors,
                -selected[p.unit] * p.score,
                len(p.edges),
                self.units[p.unit]["source"],
                tuple(edge.id for edge, _ in p.edges),
                self.units[p.unit]["id"],
            )

        number = 0
        while remaining and len(result) < cfg["connectors"]:
            p = min(remaining, key=path_key)
            remaining.remove(p)
            units.add(p.unit)
            anchors.add(p.anchor)
            labels = {
                node: self.labels[node]
                for edge, _ in p.edges
                for node in (edge.src, edge.dst)
                if node in self.labels
            }
            number += 1
            while f"P{number}" in self.pos:
                number += 1
            result.append(
                {
                    "id": f"P{number}",
                    "anchor": p.anchor,
                    "unit": self.units[p.unit]["id"],
                    "score": p.score,
                    "edges": [edge.show(w) for edge, w in p.edges],
                    "labels": labels,
                }
            )
        return result

    def rerank(self, prepared, overrides=None):
        """Select a ranked list, evidence and paths without rerunning the planner."""
        start = perf_counter()
        if overrides and set(overrides) - {
            "weights",
            "budget",
            "connectors",
            "rho",
            "induction",
        }:
            raise ValueError("candidate-generation changes require a fresh prepare()")
        cfg = prepared.config | (overrides or {})
        if min(cfg["budget"], cfg["connectors"], cfg["rho"]) < 0:
            raise ValueError("budgets and redundancy penalty must be nonnegative")
        weights = np.asarray(cfg["weights"], dtype=float)
        if weights.shape != (4,) or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
            raise ValueError("expected four nonnegative weights summing to one")
        if prepared.method not in _GRAPH | {"learner"}:
            scores = prepared.features[:, 0]
            order = np.arange(len(scores))
        else:
            scores = prepared.features @ weights
            order = np.lexsort((self.tie_order[prepared.indices], -scores))

        if self.aliases:
            distinct = {}
            for row in order:
                distinct.setdefault(self.locations[prepared.indices[row]], row)
            order = np.asarray(list(distinct.values()), dtype=np.int64)

        selected = self._select(prepared, scores, order, cfg)
        by_unit = {int(prepared.indices[row]): float(scores[row]) for row in selected}
        paths = self._connect(prepared, by_unit, cfg)
        costs = prepared.costs.copy()
        if prepared.method in _GRAPH:
            costs["graph_s"] += perf_counter() - start
        return {
            "ranking": self.ids[prepared.indices[order]].tolist(),
            "units": [_public_unit(self.units[i]) for i in by_unit],
            "paths": paths,
            "anchors": prepared.anchors,
            "state": prepared.state,
            "costs": costs,
        }

    def retrieve(self, query, method="full", overrides=None, agent=None):
        return self.rerank(self.prepare(query, method, overrides, agent))
