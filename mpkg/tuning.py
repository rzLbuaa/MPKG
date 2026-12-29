"""Validation-only search with measured latency and independent step annotations."""

from __future__ import annotations

import hashlib
import random
import secrets
import sqlite3
from contextlib import closing
from statistics import fmean, median
from time import perf_counter

from .evaluation import retrieval_metrics
from .io import pack, rows, save_rows
from .protocol import WEIGHTS, simplex
from .tutor import Tutor, online_query


def score(engine, q, retrieved):
    canonical = engine.canonical
    return retrieval_metrics(
        [canonical[x] for x in retrieved["ranking"]], [canonical[x] for x in q["relevant"]]
    )


def objective(recall, cpf, fit, latency, reference):
    if reference <= 0:
        raise ValueError("Reference median must be positive")
    return (
        0.40 * recall + 0.30 * cpf + 0.30 * (fit - 1) / 4 - 0.05 * max(0, latency / reference - 1)
    )


def run_grid(out, engine, api, queries, seed):
    """Repeat each full request. Share ratings only for identical rendered items."""
    grid = list(simplex())
    directory = out / "validation"
    directory.mkdir(exist_ok=True)
    with closing(sqlite3.connect(directory / "grid.sqlite3")) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS review(
                digest TEXT PRIMARY KEY, blind TEXT UNIQUE NOT NULL, item TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS trial(
                q TEXT, w INTEGER, recall REAL NOT NULL, seconds REAL NOT NULL,
                digest TEXT NOT NULL REFERENCES review(digest), PRIMARY KEY(q,w));
        """)
        for j, q in enumerate(queries):
            request = online_query(q)
            done = {w for (w,) in db.execute("SELECT w FROM trial WHERE q=?", (q["id"],))}
            order = list(range(len(grid)))
            random.Random(seed + j).shuffle(order)
            for k in order:
                if k in done:
                    continue
                start = perf_counter()
                hit = engine.retrieve(request, overrides={"weights": grid[k]})
                answer = Tutor(api, seed).answer(request, hit)["answer"]
                elapsed = perf_counter() - start
                result = score(engine, q, hit)
                item = pack(
                    {
                        "question": q["text"],
                        "answer": answer,
                        **{field: hit[field] for field in ("units", "paths", "state")},
                    }
                )
                digest = hashlib.sha256(pack([q["id"], item]).encode()).hexdigest()
                with db:
                    db.execute(
                        "INSERT OR IGNORE INTO review VALUES (?,?,?)",
                        (digest, secrets.token_hex(12), item),
                    )
                    db.execute(
                        "INSERT INTO trial VALUES (?,?,?,?,?)",
                        (q["id"], k, result["recall"], elapsed, digest),
                    )
            print(f"Validation {j + 1}/{len(queries)}", flush=True)
        import json

        save_rows(
            directory / "blind.jsonl",
            (
                {"blind_id": bid, **json.loads(item)}
                for bid, item in db.execute("SELECT blind,item FROM review ORDER BY blind")
            ),
        )


def grid_summary(out, expected):
    directory = out / "validation"
    path = directory / "grid.sqlite3"
    if not path.exists():
        return {"status": "not_run"}
    scores = {}
    for row in rows(directory / "ratings.jsonl", optional=True):
        bid = row["blind_id"]
        x, n = row["supported"], row["inspected"]
        if (
            bid in scores
            or not 1 <= row["fit"] <= 5
            or type(x) is not int
            or type(n) is not int
            or not 0 <= x <= n
        ):
            raise ValueError(f"Invalid validation rating for {bid}")
        scores[bid] = (x, n, float(row["fit"]))
    grid = list(simplex())
    with closing(sqlite3.connect(path)) as db:
        total = db.execute("SELECT count(*) FROM trial").fetchone()[0]
        ids = {bid for (bid,) in db.execute("SELECT blind FROM review")}
        if set(scores) - ids:
            raise ValueError("Unknown validation blind ID")
        result = {
            "trials": total,
            "expected": expected * len(grid),
            "pending": len(ids) - len(scores),
        }
        if total != expected * len(grid) or result["pending"]:
            return {
                **result,
                "status": "awaiting_trials" if total != result["expected"] else "awaiting_ratings",
            }
        reference = median(
            row[0]
            for row in db.execute("SELECT seconds FROM trial WHERE w=?", (grid.index(WEIGHTS),))
        )
        db.execute("CREATE INDEX IF NOT EXISTS by_weight ON trial(w)")
        table = []
        for k, w in enumerate(grid):
            trials = list(
                db.execute(
                    "SELECT recall,seconds,blind FROM trial JOIN review USING(digest) WHERE w=?",
                    (k,),
                )
            )
            if len(trials) != expected:
                raise ValueError("Incomplete validation grid")
            recalls, times, bids = zip(*trials, strict=True)
            x, n, fit = zip(*(scores[b] for b in bids), strict=True)
            if sum(n) == 0:
                raise ValueError("Each configuration requires at least one inspected step")
            values = (fmean(recalls), sum(x) / sum(n), fmean(fit), median(times))
            table.append(
                {
                    "weights": w,
                    "recall": values[0],
                    "cpf": values[1],
                    "fit": values[2],
                    "latency_s": values[3],
                    "objective": objective(*values, reference),
                }
            )
        best = min(table, key=lambda row: (-row["objective"], row["latency_s"], row["weights"]))
        save_rows(directory / "scores.jsonl", table)
        return {**result, "status": "scored", "reference_s": reference, "selected": best}
