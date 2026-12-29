"""Build a versioned course graph and score intrinsic audit candidates."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .encoding import Head, affinity, alignment, normalize, project, segment_source
from .io import rows as read_rows

MODALITIES = {
    "text",
    "code",
    "slide",
    "image",
    "audio",
    "video",
    "transcript",
    "keyframe",
    "trace",
}
EVIDENCE = {"resource", "private_document"}
ONTOLOGY = {
    "prerequisite": ({"concept"}, {"concept"}),
    "explains": ({"concept", "error"} | EVIDENCE, {"concept", "error"} | EVIDENCE),
    "demonstrates": ({"concept", "error"} | EVIDENCE, {"concept", "error"} | EVIDENCE),
    "grounds": (
        {"task", "concept", "error"} | EVIDENCE,
        {"task", "concept", "error"} | EVIDENCE,
    ),
    "exhibits": (
        {"concept", "task", "learner", "error"} | EVIDENCE,
        {"error", "concept", "task"} | EVIDENCE,
    ),
    "repair-suggests": (
        {"error", "concept"} | EVIDENCE,
        {"error", "concept"} | EVIDENCE,
    ),
}


def _read(data: Path, name: str):
    return read_rows(data / f"{name}.jsonl", optional=True)


def _index(rows, label):
    indexed = {}
    for x in rows:
        key = x.get("id")
        if not isinstance(key, str) or not key or key in indexed:
            raise ValueError(f"Invalid or duplicate {label} ID {key!r}")
        indexed[key] = x
    return indexed


def _when(row):
    t = float(row.get("time", 0))
    if not isfinite(t):
        raise ValueError(f"Invalid timestamp {t}")
    return t


def _clip(weight):
    w = float(weight)
    if not isfinite(w):
        raise ValueError("Edge weights must be finite")
    return max(0.0, min(w, 1.0))


def _prepare(unit):
    if not isinstance(unit.get("text"), str) or not unit["text"].strip():
        raise ValueError(f"Unit {unit['id']} requires a nonempty textual representation")
    unit.setdefault("source", unit["id"])
    unit.setdefault("location", "whole")
    unit.setdefault("modality", "text")
    unit.setdefault("concepts", [])
    unit.setdefault("approved", False)
    unit.setdefault("private", False)
    unit.setdefault("difficulty", 0.5)
    unit["time"] = _when(unit)
    if not isinstance(unit["source"], str) or not unit["source"] or not str(unit["location"]):
        raise ValueError("Unit source and location must be nonempty")
    if unit["modality"] not in MODALITIES:
        raise ValueError(f"Unsupported modality {unit['modality']}")
    if not all(isinstance(unit[x], bool) for x in ("private", "approved")):
        raise ValueError("Private and approved must be booleans")
    if "roles" in unit and (
        not isinstance(unit["roles"], list) or not all(isinstance(x, str) for x in unit["roles"])
    ):
        raise ValueError("Roles must be an array of strings")
    if not 0 <= unit["difficulty"] <= 1:
        raise ValueError("Difficulty must lie in [0, 1]")
    if not isinstance(unit["concepts"], list):
        raise TypeError("Concepts must be a list of concept IDs")
    unit["concepts"] = list(dict.fromkeys(unit["concepts"]))


def _features(rows, config, embed, parameters):
    """Batch missing encoder calls. A supplied vector is already in the shared space."""
    dim = config.get("dimension", 768)
    batch = config.get("batch_size", 32)
    pending = defaultdict(list)
    pieces = {}
    for row in rows:
        name = "code" if row.get("modality") == "code" else "text"
        parts = pieces[row["id"]] = {
            m: project(v, m, parameters, dim) for m, v in row.pop("features", {}).items()
        }
        if "vector" in row:
            row["vector"] = normalize(row["vector"], dim).tolist()
            if not parts:
                parts[name] = np.asarray(row["vector"])
        elif name not in parts:
            pending[name].append(row)
    for name, requests in pending.items():
        for i in range(0, len(requests), batch):
            group = requests[i : i + batch]
            encoded = embed.encode([row["text"] for row in group], modality=name)
            for row, x in zip(group, encoded, strict=True):
                pieces[row["id"]][name] = project(x, name, parameters, dim)
    for row in rows:
        if "vector" not in row:
            parts = pieces[row["id"]]
            weight = config.get("fusion_weights", {})
            v = sum(weight.get(m, 1.0) * x for m, x in parts.items())
            row["vector"] = normalize(v, dim).tolist()
    return pieces


class _Builder:
    def __init__(self, data, config, embed):
        self.cfg = config
        self.embed = embed
        self.parameters = {}
        if (data / "model.npz").exists():
            with np.load(data / "model.npz", allow_pickle=False) as params:
                self.parameters = dict(params)
        self.concepts = _index(_read(data, "concepts"), "concept")
        self.errors = _index(_read(data, "errors"), "error")
        self.other = _index(_read(data, "nodes"), "task or learner")
        self.types = {k: "concept" for k in self.concepts}
        self.types.update({k: "error" for k in self.errors})
        for k, row in self.other.items():
            if row["type"] not in {"task", "learner"}:
                raise ValueError(f"Unexpected node type {row['type']}")
            self.types[k] = row["type"]
        if len(self.types) != len(self.concepts) + len(self.errors) + len(self.other):
            raise ValueError("Node IDs must be globally unique")
        self.node_times = {
            k: _when(row)
            for node_group in (self.concepts, self.errors, self.other)
            for k, row in node_group.items()
        }
        self.ontology = {
            **ONTOLOGY,
            **{k: (set(src), set(dst)) for k, (src, dst) in config.get("ontology", {}).items()},
        }
        self.units = {}
        self.edges = {}
        self.predictions = {}
        self.neighbors = defaultdict(dict)
        self.tagged = {}
        self.threshold = float(config.get("alignment_threshold", 0.60))
        self.sources = {}
        self.encode_s = self.induct_s = 0.0
        self.revision_count = 0
        self.refresh_times = defaultdict(float)
        begin = perf_counter()
        _features(list(self.concepts.values()), config, embed, self.parameters)
        self.concept_vectors = {
            k: np.array(r["vector"], dtype=np.float32) for k, r in self.concepts.items()
        }
        self.encode_s += perf_counter() - begin

    def register(self, unit):
        _prepare(unit)
        key = unit["id"]
        if not isinstance(key, str) or not key or key in self.types:
            raise ValueError(f"Invalid or duplicate unit ID {key!r}")
        unknown = set(unit["concepts"]) - self.concepts.keys()
        if unknown:
            raise ValueError(f"Unknown concept tags on {key}: {unknown}")
        self.units[key] = unit
        self.node_times[key] = unit["time"]
        kind = "private_document" if unit["private"] else "resource"
        self.types[key] = kind
        self.sources[(unit["source"], kind)] = kind

    def allowed(self, edge):
        src, dst = edge["src"], edge["dst"]
        if src not in self.types or dst not in self.types:
            raise ValueError(f"Unknown or later endpoint for {edge['id']}")
        if edge["kind"] not in self.ontology or src == dst:
            return False
        left, right = self.ontology[edge["kind"]]
        return self.types[src] in left and self.types[dst] in right

    def link(self, edge):
        key = edge["id"]
        if not isinstance(key, str) or not key or key in self.edges:
            raise ValueError(f"Invalid or duplicate edge ID {key!r}")
        if not self.allowed(edge):
            raise ValueError(f"Ontology rejects edge {key}")
        src, dst = edge["src"], edge["dst"]
        ts = max(_when(edge), self.node_times[src], self.node_times[dst])
        edge["time"] = ts
        edge["weight"] = _clip(edge["weight"])
        if edge["kind"] == "repair-suggests" and not edge.get("error_type"):
            raise ValueError(f"Repair link {key} requires error_type")
        self.edges[key] = edge
        if "alignment" in edge:
            if not isfinite(edge["alignment"]):
                raise ValueError(f"Non-finite alignment on {key}")
            matched = edge["alignment"] >= self.threshold
            self.observe("alignment", key, matched)
            if not matched:
                return
        elif edge["kind"] in {"explains", "demonstrates", "grounds"}:
            self.tagged[src, dst] = self.tagged[dst, src] = min(ts, self.tagged.get((src, dst), ts))
        for a, b in ((src, dst), (dst, src)):
            self.neighbors[a][b] = min(self.neighbors[a].get(b, ts), ts)

    def observe(self, task, key, pred):
        if (task, key) in self.predictions:
            raise ValueError(f"Duplicate {task} prediction {key}")
        self.predictions[task, key] = int(pred)

    def align(self, unit, features):
        targets = unit.pop("align_to", None)
        if targets is None:
            if len(features) < 2 and unit["modality"] not in {
                "image",
                "video",
                "keyframe",
                "audio",
            }:
                return
            targets = list(self.concepts)
        if isinstance(targets, list):
            targets = dict.fromkeys(targets)
        weights = self.cfg.get("modality_weights", dict.fromkeys(features, 1 / len(features)))
        for cid, anchor in targets.items():
            score = alignment(
                features,
                self.concept_vectors[cid],
                weights,
                time=unit.get("midpoint"),
                anchor=anchor,
                zeta=self.cfg.get("time_weight", 0.1),
                delta=self.cfg.get("time_decay", 30.0),
            )
            self.link(
                {
                    "id": f"align:{cid}:{unit['id']}",
                    "src": cid,
                    "dst": unit["id"],
                    "kind": "demonstrates",
                    "alignment": score,
                    "weight": _clip(score),
                }
            )

    def extract(self, row):
        """Classify grounded mention candidates without using any audit labels."""
        unit = self.units[row["unit"]]
        h = row.get("contextual")
        if h is None:
            h = self.embed.contextual(unit["text"])
        h = np.asarray(h, dtype=np.float32)
        if h.ndim != 2:
            raise ValueError("Expected [tokens, hidden dimension] contextual features")
        entities = _index(row["entities"], "mention")
        ent = Head.load(self.parameters, "entity")
        pred = ent.predict(h)
        accepted = set()
        for mid, item in entities.items():
            index = item["token"]
            if not 0 <= index < len(pred):
                raise ValueError(f"Invalid token position {index}")
            label, probability = pred[index]
            node = item["node"]
            ok = label == self.types[node] and probability > self.cfg.get("entity_threshold", 0.5)
            self.observe("entity", mid, ok)
            if ok:
                accepted.add(mid)
                if label == "concept" and node not in unit["concepts"]:
                    unit["concepts"].append(node)

        pairs = row.get("relations", [])
        if not pairs:
            return
        rel = Head.load(self.parameters, "relation")
        x = []
        for item in pairs:
            i, j = (entities[item[k]]["token"] for k in ("src", "dst"))
            phi = item.get("phi", [(j - i) / len(h), *item.get("syntax", [])])
            x.append(np.concatenate((h[i], h[j], phi)))
        for item, (label, probability) in zip(pairs, rel.predict(x), strict=True):
            src, dst = item["src"], item["dst"]
            edge = {
                "src": entities[src]["node"],
                "dst": entities[dst]["node"],
                "kind": label,
                "id": item["id"],
                "weight": probability,
                "time": _when(unit),
            }
            if "error_type" in item:
                edge["error_type"] = item["error_type"]
            ok = (
                src in accepted
                and dst in accepted
                and probability > self.cfg.get("relation_threshold", 0.5)
                and self.allowed(edge)
            )
            self.observe("relation", edge["id"], ok and label == item.get("kind", label))
            if ok:
                self.link(edge)

    def prerequisite(self, row):
        src, dst = row["src"], row["dst"]
        ts = _when(row)
        if ts < max(self.node_times[src], self.node_times[dst]):
            raise ValueError(f"Prerequisite {row['id']} predates one or both concepts")
        vectors = [
            self.concepts[k].get("graph_vector", self.concepts[k]["vector"]) for k in (src, dst)
        ]
        sets = [{k for k, t in self.neighbors[i].items() if t <= ts} for i in (src, dst)]
        score = affinity(
            *vectors,
            *sets,
            bool(row.get("rule", False)),
            self.cfg.get("affinity_mix", 0.5),
            self.cfg.get("rule_bonus", 0.1),
        )
        edge = {
            "id": row["id"],
            "src": src,
            "dst": dst,
            "time": ts,
            "kind": "prerequisite",
            "weight": _clip(score),
        }
        accept = score >= self.cfg.get("prerequisite_threshold", 0.6) and self.allowed(edge)
        self.observe("prerequisite", row["id"], accept)
        return edge if accept else None

    def revise(self, revision):
        edge = self.edges[revision["edge"]]
        ts = _when(revision)
        updates = edge.setdefault("revisions", [])
        if ts < edge["time"] or (updates and ts <= updates[-1]["time"]):
            raise ValueError(f"Invalid revision time on {edge['id']}")
        updates.append({"time": ts, "weight": _clip(revision["weight"])})
        self.revision_count += 1

    def process(self, changes):
        begin = perf_counter()
        units = list(changes["units"])
        for source in changes["sources"]:
            units.extend(segment_source(source, self.embed))
        for unit in units:
            self.register(unit)
        features = _features(units, self.cfg, self.embed, self.parameters)
        for unit in units:
            self.align(unit, features[unit["id"]])
        self.encode_s += perf_counter() - begin
        begin = perf_counter()
        for edge in changes["edges"]:
            self.link(edge)
        for row in changes["mentions"]:
            self.extract(row)
        for unit in units:
            if not self.cfg.get("tag_edges", True):
                continue
            for cid in unit["concepts"]:
                if self.tagged.get((cid, unit["id"]), float("inf")) > max(
                    unit["time"], self.node_times[cid]
                ):
                    self.link(
                        {
                            "id": f"tag:{cid}:{unit['id']}",
                            "src": cid,
                            "dst": unit["id"],
                            "kind": "explains",
                            "weight": self.cfg.get("tag_weight", 1.0),
                        }
                    )
        # Candidates from one timestamp see identical pre-inference neighborhoods.
        grouped = defaultdict(list)
        for row in changes["prerequisites"]:
            grouped[_when(row)].append(row)
        for _, group in sorted(grouped.items()):
            induced = [self.prerequisite(row) for row in group]
            for edge in induced:
                if edge:
                    self.link(edge)
        for revision in changes["revisions"]:
            start = perf_counter()
            self.revise(revision)
            if revision.get("interaction") is not None:
                self.refresh_times[revision["interaction"]] += perf_counter() - start
        self.induct_s += perf_counter() - begin

    def counts(self, cutoff=float("inf")):
        nodes = Counter(self.sources.values())
        nodes.update(
            self.types[k]
            for k, ts in self.node_times.items()
            if ts <= cutoff and k not in self.units
        )
        return {
            "nodes": {
                k: nodes[k]
                for k in (
                    "concept",
                    "resource",
                    "private_document",
                    "learner",
                    "task",
                    "error",
                )
            },
            "edges": sum(
                e["time"] <= cutoff and e.get("alignment", 1.0) >= self.threshold
                for e in self.edges.values()
            ),
            "units": len(self.units),
        }

    def audit(self, rows):
        out = []
        for item in rows:
            key = (item["task"], item["id"])
            if key in self.predictions:
                item["pred"] = self.predictions[key]
            elif "pred" not in item:
                raise ValueError(f"No prediction available for audit item {key}")
            out.append(item)
        return out


def _schedule(data, cutoffs):
    """Partition the append-only feed into non-overlapping update batches."""
    from bisect import bisect_left

    batches = [defaultdict(list) for _ in cutoffs]
    known = {}
    links = []

    def add(collection, row, earliest=0):
        ts = max(earliest, _when(row))
        if "time" in row and _when(row) < earliest:
            raise ValueError(f"{collection} record predates its source")
        row["time"] = ts
        i = bisect_left(cutoffs, ts)
        if i == len(batches):
            raise ValueError(f"Last snapshot excludes {collection} change at {ts}")
        batches[i][collection].append(row)

    def release(key):
        return known.get(key, known.get(key.rsplit("#", 1)[0], 0))

    for kind in ("units", "sources"):
        for row in _read(data, kind):
            add(kind, row)
            known[row["id"]] = row["time"]
    for edge in _read(data, "edges"):
        add("edges", edge, max(release(edge[k]) for k in ("src", "dst")))
        for change in edge.pop("revisions", []):
            links.append({**change, "edge": edge["id"]})
    for row in _read(data, "mentions"):
        if "time" in row and _when(row) != release(row["unit"]):
            raise ValueError("Mention inference belongs to the unit's release batch")
        add("mentions", row, release(row["unit"]))
    for row in _read(data, "prerequisites"):
        add("prerequisites", row)
    links.extend(_read(data, "revisions"))
    for row in sorted(links, key=_when):
        if "time" not in row:
            raise ValueError("A weight revision needs an effective time")
        add("revisions", row)
    return batches


def _export(graph, settings):
    """Commit a new immutable Neo4j namespace in one transaction."""
    from neo4j import GraphDatabase

    graph_id = settings["graph_id"]
    if not graph_id:
        raise ValueError("Neo4j graph_id must be nonempty")
    nodes = [
        {
            "uid": row["id"],
            "kind": graph.types[row["id"]],
            "text": row.get("text", ""),
            "source": row.get("source"),
            "location": row.get("location"),
            "time": _when(row),
            "roles": row.get("roles", []),
            "approved": row.get("approved"),
        }
        for collection in (graph.concepts, graph.errors, graph.other, graph.units)
        for row in collection.values()
    ]
    edges = [
        {
            "uid": e["id"],
            "kind": e["kind"],
            "src": e["src"],
            "dst": e["dst"],
            "weight": e["weight"],
            "alignment": e.get("alignment"),
            "time": e["time"],
            "error_type": e.get("error_type"),
            "revision_times": [r["time"] for r in e.get("revisions", [])],
            "revision_weights": [r["weight"] for r in e.get("revisions", [])],
        }
        for e in graph.edges.values()
        if e.get("alignment", 1.0) >= graph.threshold
    ]
    auth = (settings.get("user", "neo4j"), os.environ["MPKG_NEO4J_PASSWORD"])
    with (
        GraphDatabase.driver(settings["uri"], auth=auth) as driver,
        driver.session(database=settings.get("database", "neo4j")) as session,
    ):
        session.run(
            "CREATE CONSTRAINT mpkg_node IF NOT EXISTS FOR (n:MPKGNode) "
            "REQUIRE (n.graph, n.uid) IS UNIQUE"
        ).consume()
        with session.begin_transaction() as tx:
            conflict = tx.run(
                "MATCH (n:MPKGNode {graph:$g}) RETURN n.uid LIMIT 1", g=graph_id
            ).single()
            if conflict:
                raise ValueError("Use a new graph_id for each immutable graph version")
            for i in range(0, len(nodes), 500):
                tx.run(
                    "UNWIND $rows AS r CREATE (n:MPKGNode {graph:$g}) SET n += r",
                    g=graph_id,
                    rows=nodes[i : i + 500],
                ).consume()
            for i in range(0, len(edges), 500):
                tx.run(
                    "UNWIND $rows AS r MATCH (a:MPKGNode {graph:$g, uid:r.src}), "
                    "(b:MPKGNode {graph:$g, uid:r.dst}) "
                    "CREATE (a)-[e:COURSE_RELATION]->(b) SET e += r",
                    g=graph_id,
                    rows=edges[i : i + 500],
                ).consume()
            tx.commit()


def build_graph(data: Path, config: dict, embed) -> dict:
    """Build a JSON-serializable graph, retaining link history for frozen replay."""
    start = perf_counter()
    data = Path(data)
    snapshots = [_when(r) for r in _read(data, "snapshots")]
    if sorted(set(snapshots)) != snapshots:
        raise ValueError("Snapshot cutoffs must be strictly increasing")
    if not 0 <= config.get("affinity_mix", 0.5) <= 1:
        raise ValueError("affinity_mix must lie in [0,1]")
    batches = _schedule(data, snapshots or [float("inf")])
    graph = _Builder(data, config, embed)
    if snapshots and any(t > snapshots[-1] for t in graph.node_times.values()):
        raise ValueError("Last snapshot excludes at least one node")
    timeline = []
    for i, batch in enumerate(batches):
        begin = perf_counter()
        graph.process(batch)
        elapsed = perf_counter() - begin
        if snapshots:
            counts = graph.counts(snapshots[i])
            timeline.append(
                {
                    **counts,
                    "nodes": sum(counts["nodes"].values()),
                    "time": snapshots[i],
                    "update_s": elapsed,
                }
            )
    if forbidden := [
        r["id"] for r in graph.edges.values() if snapshots and r["time"] > snapshots[-1]
    ]:
        raise ValueError(f"Last snapshot excludes edge {forbidden[0]}")
    if not graph.units:
        raise ValueError("No evidence units. Supply units.jsonl or sources.jsonl")
    audit = graph.audit(_read(data, "audit"))
    storage_s = 0.0
    if config.get("neo4j"):
        begin = perf_counter()
        _export(graph, config["neo4j"])
        storage_s = perf_counter() - begin
    stats = {
        **graph.counts(),
        "snapshots": timeline,
        "revisions": graph.revision_count,
        "local_refresh_count": len(graph.refresh_times),
        "local_revision_median_s": median(graph.refresh_times.values())
        if graph.refresh_times
        else None,
        "encoding_s": graph.encode_s,
        "induction_s": graph.induct_s,
        "materialization_s": storage_s,
        "build_s": perf_counter() - start,
    }
    return {
        "units": list(graph.units.values()),
        "concepts": list(graph.concepts.values()),
        "edges": list(graph.edges.values()),
        "errors": list(graph.errors.values()),
        "nodes": list(graph.other.values()),
        "stats": stats,
        "audit": audit,
    }
