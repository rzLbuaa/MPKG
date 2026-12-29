"""Run graph, IR, QA, controlled debugging and validation as resumable stages."""

from __future__ import annotations

import hashlib
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import fmean
from time import perf_counter

from .build import build_graph
from .debugging import Judge, simulate
from .encoding import QueryEncoder
from .evaluation import blind, summarize
from .gateway import Gateway
from .io import dump, fingerprint, load, rows, save_rows
from .protocol import DEBUG, MECHANISMS, cases, questions, variants
from .retrieval import Engine
from .tuning import grid_summary, run_grid, score
from .tutor import Tutor, online_query


def record(q, method, result, answer, costs=None):
    row = {"id": q["id"], "method": method, "question": q["text"], "answer": answer}
    row.update({key: result[key] for key in ("state", "paths", "units")})
    if costs is not None:
        row["costs"] = costs
    return row


def profile(session, hit, start):
    cost = session.cost(hit, perf_counter() - start)
    for label, key in (("draft", "generation_s"), ("verify", "verification_s")):
        cost[key] = sum(row["seconds"] for row in session.trace if row["stage"] == label)
    return cost


def compare_qa(engine, api, q, seed, plans):
    """Only independent online requests contribute to the cost comparison."""
    q = online_query(q)
    records = []
    for name, (method, options) in plans.items():
        start = perf_counter()
        tutor = Tutor(api, seed)
        prepared = engine.prepare(q, method, options, agent=tutor)
        hit = engine.rerank(prepared)
        result = tutor.answer(
            q, hit, verify=method in {"full", "no_alignment", "no_private", "no_learner", "frozen"}
        )
        records.append(record(q, name, hit, result["answer"], profile(tutor, hit, start)))
        if name != "full":
            continue
        # Both release policies consume this one draft and its one set of verdicts.
        records.append(record(q, "no_suppression", hit, result["unsuppressed"]))
        masked = Tutor(api, seed).answer(q, hit, hidden=True)
        records.append(record(q, "no_paths", hit, masked["answer"]))
        top = engine.rerank(prepared, {"induction": False})
        if top["ranking"] != hit["ranking"]:
            raise AssertionError("Induction changed the ranking")
        direct = Tutor(api, seed).answer(q, top)
        records.append(record(q, "no_induction", top, direct["answer"]))
    start = perf_counter()
    service = Tutor(api, seed)
    r = engine.retrieve(q)
    reply = service.answer(q, r, verify=False)
    records.append(record(q, "deploy", r, reply["answer"], profile(service, r, start)))
    return records


def _checkpoint(directory, index, compute):
    path = directory / f"{index:06d}.json"
    if not path.exists():
        dump(path, compute())
    return load(path)


def measure_snapshots(bundle, events, api, config, seed, test):
    for snapshot in bundle["stats"]["snapshots"]:
        cutoff = snapshot["time"]
        scoped = dict(bundle)
        for k in ("units", "edges"):
            scoped[k] = [r for r in bundle[k] if r.get("time", 0) <= cutoff]
        if not scoped["units"]:
            raise ValueError("Each snapshot requires at least one indexed unit")
        engine = Engine(scoped, events, api, {**config, "cutoff": cutoff}, seed)
        engine.warmup(method="full")
        times = []
        for question in test:
            q = online_query(question)
            start = perf_counter()
            engine.retrieve(q)
            times.append(perf_counter() - start)
        yield {
            **snapshot,
            "retrieval_s": fmean(times),
            "index_s": engine.index_s,
            "index_bytes": engine.index_bytes(),
        }


class Experiment:
    def __init__(self, data, out, config, api=None):
        self.data = Path(data).resolve(strict=True)
        self.out = Path(out).resolve()
        if self.out.is_relative_to(self.data) or self.data.is_relative_to(self.out):
            raise ValueError("Use disjoint input and run directories")
        self.cfg = config
        self.protocol = config["protocol"]
        self.seed = self.protocol["seed"]
        self.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.cache = self.out / "checkpoints"
        self.cache.mkdir(exist_ok=True, mode=0o700)
        identity = {"inputs": fingerprint(self.data, config)}
        tokenizer = os.getenv("MPKG_TOKENIZER")
        if tokenizer:
            with open(tokenizer, "rb") as f:
                identity["tokenizer"] = hashlib.file_digest(f, "sha256").hexdigest()
        manifest = self.out / "manifest.json"
        if manifest.exists():
            prior = load(manifest)
            if (
                any(k in prior and prior[k] != v for k, v in identity.items())
                or "inputs" not in prior
            ):
                raise ValueError(
                    "Inputs, tokenizer or configuration changed. Choose a new output directory."
                )
            if "tokenizer" in prior and not tokenizer:
                identity["tokenizer"] = prior["tokenizer"]
        if not manifest.exists():
            packages = {}
            for name in (
                "numpy",
                "scipy",
                "faiss-cpu",
                "matplotlib",
                "tokenizers",
                "httpx",
                "neo4j",
            ):
                try:
                    packages[name] = version(name)
                except PackageNotFoundError:
                    continue
            metadata = {"python": platform.python_version(), "packages": packages}
        else:
            metadata = prior.get("runtime", {})
        dump(manifest, {**identity, "config": config, "runtime": metadata})
        self.api = api or Gateway(config["model"])
        self.encoder = QueryEncoder(self.api, self.data, config["build"]["dimension"])
        self._bundle = None
        self._events = None
        self._queries = None
        self._engine = None
        self.plans = variants(config["retrieval"])

    @property
    def bundle(self):
        if self._bundle is None:
            path = self.cache / "bundle.json"
            if not path.exists():
                graph = build_graph(self.data, self.cfg["build"], self.api)
                dump(path, graph)
                self._bundle = graph
            else:
                self._bundle = load(path)
            save_rows(self.out / "audit.jsonl", self._bundle["audit"])
            if not (self.out / "graph_stats.json").exists():
                dump(self.out / "graph_stats.json", self._bundle["stats"])
        return self._bundle

    @property
    def events(self):
        if self._events is None:
            self._events = list(rows(self.data / "events.jsonl", optional=True))
        return self._events

    def engine(self, run=0):
        if run == 0 and self._engine is not None:
            return self._engine
        engine = Engine(
            self.bundle, self.events, self.encoder, self.cfg["retrieval"], self.seed + run
        )
        engine.warmup(method="full")
        if run == 0:
            self._engine = engine
            path = self.out / "graph_stats.json"
            stats = load(path)
            stats.setdefault("index_s", engine.index_s)
            stats.setdefault("index_bytes", engine.index_bytes())
            stats["total_build_s"] = stats["build_s"] + stats["index_s"]
            dump(path, stats)
        engine.warmup()
        return engine

    def queries(self, split):
        if self._queries is None:
            path = self.cache / "queries.jsonl"
            if not path.exists():
                qs = questions(
                    self.data, self.encoder, self.protocol, {u["id"] for u in self.bundle["units"]}
                )
                save_rows(path, qs)
            self._queries = list(rows(path))
        return [q for q in self._queries if q["split"] == split]

    def prepare(self):
        self.engine()
        test = self.queries("test")
        timeline = self.out / "snapshots.jsonl"
        if not timeline.exists():
            save_rows(
                timeline,
                measure_snapshots(
                    self.bundle, self.events, self.encoder, self.cfg["retrieval"], self.seed, test
                ),
            )

    def rank_one(self, q, engine, run):
        results = []
        shared = engine.prepare(q)
        for name, (method, opts) in self.plans.items():
            if method == "full" and set(opts) <= {"weights", "budget"}:
                hit = engine.rerank(shared, opts)
            else:
                hit = engine.retrieve(q, method, opts, agent=Tutor(self.api, self.seed))
            values = score(engine, q, hit)
            for label in ("full", *MECHANISMS) if name == "full" else (name,):
                results.append({"id": q["id"], "method": label, "run": run, **values})
        return results

    def rank(self):
        def run_queries():
            for run in range(self.protocol["runs"]):
                print(f"Retrieval run {run + 1}/{self.protocol['runs']}", flush=True)
                engine = self.engine(run)
                for j, q in enumerate(self.queries("test")):
                    yield from _checkpoint(
                        self.cache / f"rank{run}",
                        j,
                        lambda q=q, engine=engine, run=run: self.rank_one(q, engine, run),
                    )

        save_rows(self.out / "retrieval.jsonl", run_queries())

    def qa(self):
        engine = self.engine()

        def generate():
            for j, q in enumerate(q for q in self.queries("test") if q["qa"]):
                yield from _checkpoint(
                    self.cache / "qa",
                    j,
                    lambda q=q: compare_qa(engine, self.api, q, self.seed, self.plans),
                )
                print(f"Question {j + 1}/{self.protocol['qa_size']}", flush=True)

        save_rows(self.out / "responses.jsonl", generate())

    def debug(self):
        selected = cases(self.data, self.protocol)
        engine = self.engine()
        judge = Judge(self.data, self.cfg["debug"])

        def trials():
            for j, case in enumerate(selected):
                for i, method in enumerate(DEBUG):
                    yield _checkpoint(
                        self.cache / "debug",
                        j * len(DEBUG) + i,
                        lambda case=case, method=method: simulate(
                            engine, self.api, judge, case, method, self.seed
                        ),
                    )
                print(f"Debugging case {j + 1}/{len(selected)}", flush=True)

        try:
            save_rows(self.out / "debug.jsonl", trials())
        finally:
            judge.service.close()

    def blind(self):
        items = [
            dict(r, task=task)
            for task, file in (("qa", "responses"), ("debug", "debug"))
            for r in rows(self.out / (file + ".jsonl"), optional=True)
            if r["method"] != "deploy"
        ]
        if items:
            blind(items, self.out, self.seed)

    def tune(self):
        run_grid(self.out, self.engine(), self.api, self.queries("validation"), self.seed)

    def summarize(self):
        report = summarize(self.out, self.data, self.cfg)
        report["validation"] = grid_summary(self.out, self.protocol["split_sizes"][1])
        report["repair_policy"] = self.cfg["debug"]["repair"]
        report["coverage"] = {
            "completed_stages": [
                k
                for k, file in (
                    ("build", "graph_stats.json"),
                    ("rank", "retrieval.jsonl"),
                    ("qa", "responses.jsonl"),
                    ("debug", "debug.jsonl"),
                )
                if (self.out / file).is_file()
            ],
            "audit_tasks": sorted(report["audit"]["tasks"]),
            "classroom": bool(report["classroom"]),
            "snapshots": len(report["snapshots"]),
            "frozen_vs_updated": bool(report["graph"].get("revisions", 0)),
        }
        dump(self.out / "summary.json", report)
        print(
            "Pending review items:",
            report["ratings"]["pending"],
            "| Validation:",
            report["validation"]["status"],
            flush=True,
        )
        return report

    def check_inputs(self):
        """Identify missing full-run dependencies before expensive model calls."""
        required = ["concepts.jsonl", "queries.jsonl"]
        if not (self.data / "debug.jsonl").is_file():
            required.append("submissions.jsonl")
        if self.cfg["debug"]["judge"] == "docker":
            required.append("tests.jsonl")
        if self.cfg["debug"]["repair"] == "recorded":
            required.append("repairs.jsonl")
        missing = [name for name in required if not (self.data / name).is_file()]
        if not any((self.data / f).is_file() for f in ("units.jsonl", "sources.jsonl")):
            missing.append("units.jsonl or sources.jsonl")
        if missing:
            raise FileNotFoundError("Missing full-run inputs: " + ", ".join(missing))
        selected = cases(self.data, self.protocol)
        judge = Judge(self.data, self.cfg["debug"])
        try:
            if self.cfg["debug"]["judge"] == "docker" and any(
                r["task"] not in judge.suites for r in selected
            ):
                raise ValueError("At least one selected task has no test suite")
            if self.cfg["debug"]["repair"] == "recorded":
                absent = sum(
                    (r["id"], method, 1) not in judge.repairs for r in selected for method in DEBUG
                )
                if absent:
                    raise ValueError(f"Missing {absent} initial repair records")
        finally:
            judge.service.close()

    def run(self, stage):
        try:
            if stage == "all":
                self.check_inputs()
                self.prepare()
                self.rank()
                self.qa()
                self.debug()
                self.blind()
                self.summarize()
                if self.cfg["tuning"]["enabled"]:
                    self.tune()
                    return self.summarize()
                return
            if stage == "build":
                self.engine()
                return
            if stage == "summarize":
                return self.summarize()
            if stage not in {"rank", "qa", "debug", "tune", "prepare", "blind"}:
                raise ValueError("Unknown stage")
            getattr(self, stage)()
            if stage in {"qa", "debug"}:
                self.blind()
        finally:
            self.api.close()
