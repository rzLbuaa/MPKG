"""Evaluation at the query, case, and student levels (Sections 4.4 and 4.6)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import secrets
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median, stdev

import numpy as np
from scipy.stats import t as student_t

from .io import rows as read_rows
from .io import save_rows as _write
from .protocol import MECHANISMS

QA_METRICS = ("correctness", "groundedness", "fit", "coherence")
COMMON = ("grade", "clicks", "hours", "clarity", "difficulty", "support", "interest")
INTERFACE = ("graph_visits", "assistant_calls")
FAILURES = (
    "missing_evidence",
    "wrong_concept",
    "insufficient_specificity",
    "general_explanation",
    "state_mismatch",
)


def holm(pvalues):
    """Step-down adjusted probabilities in the order of the input family."""
    values = np.asarray(pvalues, dtype=float)
    if values.ndim != 1 or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Expected probabilities in [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(values[order] * np.arange(len(order), 0, -1))
    )
    return adjusted.tolist()


def _interval(center, se, df):
    half = float(student_t.ppf(0.975, df)) * se
    return [center - half, center + half]


def _contrast(delta, se, df):
    # With no variation the statistic is either undefined or has an infinite limit.
    statistic = delta / se if se else None
    p = float(2 * student_t.sf(abs(statistic), df)) if se else float(delta == 0)
    return {"delta": delta, "ci95": _interval(delta, se, df), "t": statistic, "df": df, "p": p}


def _adjust(rows, field="holm_p"):
    for row, value in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row[field] = value


def _sample(values):
    n = len(values)
    mu = fmean(values) if n else None
    sd = stdev(values) if n > 1 else None
    return {
        "n": n,
        "mean": mu,
        "sd": sd,
        "ci95": (_interval(mu, sd / math.sqrt(n), n - 1) if sd is not None else None),
    }


def _compare(access, comparison, equal_var=False):
    a, b = _sample(access), _sample(comparison)
    result = {"access": a, "comparison": b}
    n, m = a["n"], b["n"]
    if min(n, m) < 2:
        return result
    nu = n + m - 2
    va, vb = a["sd"] ** 2, b["sd"] ** 2
    pooled = math.sqrt(((n - 1) * va + (m - 1) * vb) / nu)
    if equal_var or not pooled:
        se, df = pooled * math.sqrt(1 / n + 1 / m), nu
    else:
        x, y = va / n, vb / m
        se = math.sqrt(x + y)
        df = (x + y) ** 2 / (x * x / (n - 1) + y * y / (m - 1))
    delta = a["mean"] - b["mean"]
    result.update(_contrast(delta, se, df))
    if pooled:
        g = (1 - 3 / (4 * nu - 1)) * delta / pooled
        half = 1.96 * math.sqrt(1 / n + 1 / m + g * g / (2 * nu))
        result.update(g=g, g_ci95=[g - half, g + half])
    return result


def _likert(value):
    if isinstance(value, bool) or value not in (1, 2, 3, 4, 5):
        raise ValueError("Expected an integer score from 1 to 5")
    return int(value)


def ordinal_alpha(ratings):
    """Krippendorff's ordinal alpha on the independent, pre-adjudication scores."""
    observed = np.zeros((5, 5), dtype=float)
    for item in ratings:
        if len(item) < 2:
            continue
        counts = np.bincount([_likert(x) - 1 for x in item], minlength=5)
        observed += (np.outer(counts, counts) - np.diag(counts)) / (len(item) - 1)
    totals = observed.sum(axis=0)
    n = totals.sum()
    if n < 2:
        return None
    expected = (np.outer(totals, totals) - np.diag(totals)) / (n - 1)
    midpoints = totals.cumsum() - 0.5 * totals
    distance = np.subtract.outer(midpoints, midpoints) ** 2
    den = np.sum(distance * expected)
    return float(1 - np.sum(distance * observed) / den) if den else None


def fleiss_kappa(ratings):
    """Nominal kappa for an equal number of instructors per item."""
    if not ratings:
        return None
    k = len(ratings[0])
    if k < 2 or any(len(row) != k for row in ratings):
        raise ValueError("Every item needs an equal number of independent labels (>=2)")
    total = Counter()
    matches = 0
    for row in ratings:
        counts = Counter(row)
        total.update(counts)
        matches += sum(c * (c - 1) for c in counts.values())
    pe = sum((c / total.total()) ** 2 for c in total.values())
    po = matches / (len(ratings) * k * (k - 1))
    return (po - pe) / (1 - pe) if pe < 1 else None


def retrieval_metrics(ranking, relevant):
    """Binary qrels and canonical, distinct source locations before context selection."""
    gold = set(relevant)
    if not gold:
        return {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    hits = [i for i, item in enumerate(dict.fromkeys(ranking), 1) if item in gold]
    top = [i for i in hits if i <= 10]
    dcg = sum(1 / math.log2(i + 1) for i in top)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(10, len(gold)) + 1))
    return {
        "recall": len(top) / len(gold),
        "mrr": 1 / hits[0] if hits else 0.0,
        "ndcg": dcg / ideal,
    }


def retrieval_summary(rows):
    metrics = ("recall", "mrr", "ndcg")
    baselines = ("agent_private", "agent_multimodal", "kt")
    runs = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        scores = [float(row[m]) for m in metrics]
        if not all(0 <= v <= 1 for v in scores):
            raise ValueError("Ranking score outside [0, 1]")
        subset = runs[row["method"]][row["run"]]
        qid = row["id"]
        if qid in subset:
            raise ValueError(f"Duplicate query in a retrieval run: {qid}")
        subset[qid] = scores

    if "full" in runs:
        for name, records in runs.items():
            if name in MECHANISMS or name.startswith("budget_"):
                for seed, group in records.items():
                    reference = runs["full"].get(seed, {})
                    if any(
                        qid in reference and scores != reference[qid]
                        for qid, scores in group.items()
                    ):
                        raise ValueError(f"{name} changed the fixed ranking scores in run {seed}")

    methods, per_query, incomplete = {}, {}, []
    for method, group in runs.items():
        ids = sorted(next(iter(group.values())))
        if any(set(values) != set(ids) for values in group.values()):
            incomplete.append(method)
            continue
        # Dimensions are initialization, query and metric, respectively.
        values = np.array([[run[k] for k in ids] for run in group.values()])
        run_means = values.mean(axis=1)
        entry = {"queries": len(ids), "runs": len(group)}
        for i, metric in enumerate(metrics):
            entry[metric] = float(run_means[:, i].mean())
            entry[metric + "_sd"] = float(run_means[:, i].std(ddof=1)) if len(group) > 1 else None
        methods[method] = entry
        per_query[method] = (ids, values.mean(axis=0))

    tests = []
    if "full" in per_query:
        ids, full = per_query["full"]
        for baseline in baselines:
            if baseline not in per_query:
                continue
            other_ids, other = per_query[baseline]
            if ids != other_ids or runs["full"].keys() != runs[baseline].keys():
                incomplete.append(baseline)
                continue
            if len(ids) < 2:
                continue
            for metric, d in zip(metrics, (full - other).T, strict=True):
                tests.append(
                    {
                        "baseline": baseline,
                        "metric": metric,
                        "n": len(d),
                        **_contrast(
                            float(d.mean()), float(d.std(ddof=1)) / math.sqrt(len(d)), len(d) - 1
                        ),
                    }
                )
    # Avoid a smaller, more favorable Holm family during incremental execution.
    if len(tests) == len(baselines) * len(metrics):
        _adjust(tests)
    return {"methods": methods, "tests": tests, "incomplete": incomplete}


def _binary(x):
    if x not in (0, 1):
        raise ValueError("Expected a binary decision")
    return bool(x)


def audit_summary(rows):
    """Report binary task performance and independent instructor agreement."""
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = row["task"], row["id"]
        if key in seen:
            raise ValueError(f"Duplicate audit item {key}")
        seen.add(key)
        groups[row["task"]].append(row)
    methods, all_ratings = {}, []
    for task, group in groups.items():
        counts = Counter((_binary(row["pred"]), _binary(row["gold"])) for row in group)
        tp, fp, fn = counts[1, 1], counts[1, 0], counts[0, 1]
        ratings = [row["ratings"] for row in group if row.get("ratings")]
        all_ratings.extend(ratings)
        methods[task] = {
            "n": len(group),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": counts[0, 0],
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "rated": len(ratings),
            "kappa": fleiss_kappa(ratings),
        }
    return {"tasks": methods, "kappa": fleiss_kappa(all_ratings), "rated": len(all_ratings)}


def classroom_summary(rows):
    """Estimate access minus comparison, preserving item-specific denominators."""
    groups = {"access": defaultdict(list), "comparison": defaultdict(list)}
    seen = set()
    fields = ("entrance",) + COMMON + INTERFACE
    for row in rows:
        group = row["group"]
        if group not in groups:
            raise ValueError("Section must be access or comparison")
        if not row["id"] or row["id"] in seen:
            raise ValueError("Missing or duplicate study code")
        seen.add(row["id"])
        for field in fields:
            if row.get(field) in (None, ""):
                continue
            x = float(row[field])
            if not math.isfinite(x) or x < 0:
                raise ValueError(f"Invalid classroom value for {field}")
            if field in COMMON[3:]:
                _likert(x)
            groups[group][field].append(x)
    results = {
        field: _compare(
            groups["access"][field], groups["comparison"][field], equal_var=field == "entrance"
        )
        for field in fields
    }
    for family in (COMMON, COMMON + INTERFACE):
        if all("p" in results[name] for name in family):
            _adjust([results[name] for name in family], f"holm_{len(family)}")
    return results if seen else {}


def _by_method(rows):
    grouped = defaultdict(dict)
    for row in rows:
        group = grouped[row["method"]]
        if row["id"] in group:
            raise ValueError(f"Duplicate item in {row['method']}: {row['id']}")
        group[row["id"]] = row
    return grouped


def cost_summary(rows):
    result = {}
    for method, group in _by_method(rows).items():
        costs = [r["costs"] for r in group.values() if r.get("costs")]
        if not costs:
            continue
        info = {"n": len(costs)}
        for key in (
            "calls",
            "tokens",
            "searches",
            "graph_queries",
            "latency_s",
            "vector_s",
            "graph_s",
            "generation_s",
            "verification_s",
        ):
            if all(c.get(key) is not None for c in costs):
                values = [float(c[key]) for c in costs]
                if not all(math.isfinite(v) and v >= 0 for v in values):
                    raise ValueError(f"Invalid cost for {key}")
                info[key] = median(values) if key == "latency_s" else fmean(values)
        result[method] = info
    return result


def debug_summary(rows):
    groups = _by_method(rows)
    methods, contrasts, types = {}, [], {}
    for method, group in groups.items():
        first = cumulative = 0
        for case, r in group.items():
            passed = _binary(r["first"])
            second = r.get("second")
            if passed != (second is None):
                raise ValueError(
                    f"A second repair is required exactly after a failed attempt for {case}"
                )
            first += passed
            cumulative += passed or _binary(second)
            label = r.get("error_group") or r.get("error_type")
            if label:
                if types.setdefault(case, label) != label:
                    raise ValueError(f"Conflicting error types for {case}")
        n = len(group)
        methods[method] = {
            "n": n,
            "first": first,
            "cumulative": cumulative,
            "additional": cumulative - first,
            "first_pct": 100 * first / n,
            "cumulative_pct": 100 * cumulative / n,
        }
    for method, group in groups.items():
        if method == "full" or group.keys() != groups.get("full", {}).keys():
            continue
        diff = {"baseline": method}
        for key in ("first", "cumulative"):
            d = methods["full"][key] - methods[method][key]
            diff[key + "_cases"] = d
            diff[key + "_pp"] = 100 * d / len(group)
        contrasts.append(diff)
    return {
        "methods": methods,
        "contrasts": contrasts,
        "error_counts": dict(Counter(types.values())),
    }


def _read(path):
    return list(read_rows(path, optional=True))


def _public(row):
    """Allow-list fields visible to reviewers. Do not export cost or ranking metadata."""
    item = {field: row.get(field) for field in ("question", "answer", "state")}
    for field, keys in (
        ("units", ("id", "source", "location", "text")),
        ("paths", ("id", "anchor", "unit", "edges", "labels")),
    ):
        item[field] = [{k: v[k] for k in keys if k in v} for v in row.get(field, [])]
    return item


def _presentation(rows):
    fixed = {"full", "no_induction", "no_paths", "no_suppression"}
    references = defaultdict(lambda: {"units": {}, "paths": {}})
    items = {}
    for r in rows:
        key = r["task"], r["method"], r["id"]
        if key in items or r["task"] not in ("qa", "debug"):
            raise ValueError(f"Duplicate or invalid response key {key}")
        item = items[key] = _public(r)
        if r["task"] == "qa" and r["method"] in fixed:
            # Keep a common reference bank and local citation names. Different
            # contexts can assign the same short name to different paths.
            for name in ("units", "paths"):
                for source in item[name]:
                    record = dict(source)
                    if name == "paths":
                        record.pop("id", None)
                    signature = json.dumps(record, sort_keys=True, ensure_ascii=False)
                    references[r["id"]][name][signature] = record
    for (task, method, qid), item in items.items():
        if task == "qa" and method in fixed:
            item["references"] = {
                name: [bank[k] for k in sorted(bank)] for name, bank in references[qid].items()
            }
        digest = hashlib.sha256(
            json.dumps(item, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        yield (task, method, qid), item, digest


def blind(rows, out, seed):
    """Export a randomized reviewer pack. Responses and scores are kept separate."""
    out = Path(out)
    public = out / "blind"
    public.mkdir(parents=True, exist_ok=True)
    key_path = out / "blind_key.jsonl"
    keys = {(r["task"], r["method"], r["id"]): r for r in _read(key_path)}
    packs = {"qa": [], "debug": []}
    for key, item, digest in _presentation(rows):
        task, method, qid = key
        if key not in keys:
            keys[key] = {
                "task": task,
                "method": method,
                "id": qid,
                "blind_id": secrets.token_hex(12),
                "digest": digest,
            }
        if keys[key]["digest"] != digest:
            raise ValueError(f"Changed response or review context for {key}. Use a new run.")
        packs[task].append({"blind_id": keys[key]["blind_id"], **item})

    _write(key_path, keys.values())
    key_path.chmod(0o600)
    rng = random.Random(seed)
    for task, items in packs.items():
        if items:
            # The opaque IDs define an initial secret ordering independent of method.
            items.sort(key=lambda r: r["blind_id"])
            rng.shuffle(items)
            _write(public / f"{task}.jsonl", items)
    return {task: len(items) for task, items in packs.items()}


def _count_steps(row):
    if "supported" not in row and "inspected" not in row:
        return None
    x, n = row.get("supported"), row.get("inspected")
    if type(x) is not int or type(n) is not int or not 0 <= x <= n:
        raise ValueError("Expected step counts 0 <= supported <= inspected")
    return x, n


def _annotations(out, raters):
    if type(raters) is not int or raters < 1:
        raise ValueError("raters must be a positive integer")
    reviews, decisions = defaultdict(dict), {}
    for row in _read(out / "ratings.jsonl"):
        bid, rater = row["blind_id"], row["rater"]
        if not rater or rater in reviews[bid]:
            raise ValueError(f"Missing or duplicate rater for {bid}")
        reviews[bid][rater] = row
        if len(reviews[bid]) > raters:
            raise ValueError(f"Unexpected number of raters for {bid}")
    for row in _read(out / "adjudication.jsonl"):
        bid = row["blind_id"]
        if bid in decisions:
            raise ValueError(f"Duplicate adjudication for {bid}")
        decisions[bid] = row
    return reviews, decisions


def rating_summary(out, rows, raters=3):
    """Aggregate independent scores by response before averaging over questions."""
    keys = {(r["task"], r["method"], r["id"]): r for r in _read(out / "blind_key.jsonl")}
    reviews, decisions = _annotations(out, raters)
    groups = {"qa": defaultdict(list), "debug": defaultdict(list)}
    reliab = defaultdict(list)
    fidelity = defaultdict(list)
    pending, valid = [], set()
    for key, _, digest in _presentation(rows):
        task, method, _qid = key
        group = groups[task][method]
        group.append(None)
        if key not in keys:
            pending.append({"task": task, "reason": "unblinded"})
            continue
        blind_key = keys[key]
        bid = blind_key["blind_id"]
        if digest != blind_key["digest"] or bid in valid:
            raise ValueError(f"Changed or ambiguous blind item {bid}")
        valid.add(bid)
        records = list(reviews[bid].values())
        dimensions = QA_METRICS if task == "qa" else ("usefulness",)
        independent = {d: [_likert(r[d]) for r in records] for d in dimensions}
        if len(records) < raters:
            pending.append(
                {"blind_id": bid, "reason": "independent", "remaining": raters - len(records)}
            )
            continue
        final, missing = {}, []
        decision = decisions.get(bid, {})
        for name, values in independent.items():
            reliab[name].append(values)
            if max(values) - min(values) > 1:
                if name not in decision:
                    missing.append(name)
                else:
                    final[name] = _likert(decision[name])
            else:
                final[name] = fmean(values)
        if task == "qa":
            counts = _count_steps(decision)
            if counts is None:
                candidates = {_count_steps(record) for record in records}
                candidates.discard(None)
                if len(candidates) == 1:
                    counts = candidates.pop()
            if counts is not None:
                fidelity[method].append(counts)
            else:
                pending.append({"blind_id": bid, "reason": "step_counts"})
        if missing:
            pending.append({"blind_id": bid, "reason": "adjudicate", "dimensions": missing})
        else:
            group[-1] = final
    bad_ids = (set(reviews) | set(decisions)) - valid
    if bad_ids:
        raise ValueError(f"Unknown or stale rating IDs: {sorted(bad_ids)[:3]}")
    result = {"qa": {}, "debug": {}, "pending": len(pending)}
    for task, methods in groups.items():
        for method, items in methods.items():
            complete = [x for x in items if x is not None]
            values = {"expected": len(items), "scored": len(complete)}
            if len(complete) == len(items):
                for name in complete[0]:
                    values[name] = fmean(x[name] for x in complete)
            if task == "qa":
                counts = fidelity[method]
                values["step_ratings"] = len(counts)
                if len(counts) == len(items):
                    total = sum(n for _, n in counts)
                    values["inspected"] = total
                    values["supported"] = sum(x for x, _ in counts)
                    values["cpf"] = values["supported"] / total if total else None
            result[task][method] = values
    result["alpha"] = {name: ordinal_alpha(bank) for name, bank in reliab.items()}
    result["alpha"]["qa_pooled"] = ordinal_alpha([row for d in QA_METRICS for row in reliab[d]])
    _write(out / "pending.jsonl", pending)
    return result


def _failures(out):
    lookup = {r["blind_id"]: r["task"] for r in _read(out / "blind_key.jsonl")}
    counts, seen = defaultdict(Counter), set()
    for row in _read(out / "failures.jsonl"):
        bid, code = row["blind_id"], row["code"]
        if (bid, code) in seen or bid not in lookup or code not in FAILURES:
            raise ValueError(f"Invalid or duplicate failure annotation for {bid}")
        seen.add((bid, code))
        counts[lookup[bid]][code] += 1
    return {task: dict(c) for task, c in counts.items()}


def _comparisons(retrieval, qa, responses):
    """Use the full ranking for arms that intervene only after ranking."""
    figures = {}
    ids = {m: set(g) for m, g in _by_method(responses).items()}
    for name in set(retrieval) | set(qa):
        row = {k: v for k, v in qa.get(name, {}).items() if k in (*QA_METRICS, "cpf")}
        if name in MECHANISMS or name.startswith("budget_"):
            ranking = retrieval.get("full", {})
            for metric in ("recall", "mrr", "ndcg"):
                score = retrieval.get(name, {}).get(metric)
                if (
                    score is not None
                    and metric in ranking
                    and not math.isclose(score, ranking[metric], rel_tol=0, abs_tol=1e-12)
                ):
                    raise ValueError(f"{name} changed a fixed upstream ranking")
        else:
            ranking = retrieval.get(name, {})
        if "recall" in ranking:
            row["recall"] = ranking["recall"]
        figures[name] = row

    contrasts = {}
    full = figures.get("full", {})
    for name, row in sorted(figures.items()):
        if name == "full" or name not in ids or ids[name] != ids.get("full"):
            continue
        contrasts[name] = {
            k: full[k] - v
            for k, v in row.items()
            if k != "recall" and v is not None and full.get(k) is not None
        }
    mechanisms = {m: figures[m] for m in ("full",) + MECHANISMS if m in figures}
    sweeps = {}
    for label, prefix in (
        ("weights", "w"),
        ("alignment", "align_"),
        ("anchors", "anchors_"),
        ("hops", "hops_"),
        ("budget", "budget_"),
    ):
        labels = sorted(m for m in figures if m.startswith(prefix))
        if not labels or "full" not in figures:
            continue
        settings = {name: figures[name] for name in ["full", *labels]}
        ranges = {}
        for metric in ("recall", "cpf", "fit"):
            values = [v.get(metric) for v in settings.values()]
            if None not in values:
                ranges[metric] = [min(values), max(values)]
        sweeps[label] = {"settings": settings, "ranges": ranges}
    return {"qa_differences": contrasts, "mechanisms": mechanisms, "sensitivity": sweeps}


def summarize(out, data, config):
    """Read available checkpoints without invoking any models or changing ratings."""
    out, data = Path(out), Path(data)
    config = config.get("evaluation", config)
    retrieval = retrieval_summary(_read(out / "retrieval.jsonl"))
    responses = _read(out / "responses.jsonl")
    cases = _read(out / "debug.jsonl")
    items = [dict(r, task="qa") for r in responses if r["method"] != "deploy"]
    items.extend(dict(r, task="debug") for r in cases)
    ratings = rating_summary(out, items, config.get("raters", 3))
    debug = debug_summary(cases)
    for method, fields in ratings["debug"].items():
        if "usefulness" in fields:
            debug["methods"][method]["usefulness"] = fields["usefulness"]
    classroom = {}
    if (data / "classroom.csv").is_file():
        with (data / "classroom.csv").open(encoding="utf-8-sig", newline="") as stream:
            classroom = classroom_summary(csv.DictReader(stream))
    stats = out / "graph_stats.json"
    graph = json.loads(stats.read_text(encoding="utf-8")) if stats.is_file() else {}
    results = {
        "retrieval": retrieval,
        "ratings": ratings,
        "cost": cost_summary(responses),
        "classroom": classroom,
        "debug": debug,
        "audit": audit_summary(_read(out / "audit.jsonl")),
        "failures": _failures(out),
        "graph": graph,
        "snapshots": _read(out / "snapshots.jsonl") or graph.get("snapshots", []),
        **_comparisons(retrieval["methods"], ratings["qa"], responses),
    }
    if config.get("plots", True):
        from .plots import render

        results["figures"] = render(results, out / "figures")
    return results
