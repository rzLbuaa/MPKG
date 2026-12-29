"""Vector figures generated exclusively from a local evaluation summary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from .evaluation import COMMON, QA_METRICS
from .protocol import BASE, COMPONENTS, DEBUG

LABELS = {
    "text": "Text-Only RAG",
    "private": "Private Vector RAG",
    "multimodal": "Multimodal RAG",
    "graph": "GraphRAG-style",
    "learner": "Learner reranker",
    "kt": "KT-Graph Tutor",
    "full": "MPKG-EDU",
    "no_alignment": "No alignment",
    "no_private": "No private grounding",
    "no_learner": "No learner reranking",
    "frozen": "Frozen weights",
    "interpreter": "Interpreter",
    "llm": "Graph-free LLM",
    "trace": "Trace-augmented RAG",
    "structured": "Structured Debug Tutor",
    "grade": "Final grade",
    "clicks": "Multimodal resource clicks",
    "hours": "Online study time",
    "clarity": "Knowledge-structure clarity",
    "difficulty": "Perceived difficulty",
    "support": "Personalized support",
    "interest": "Interest and participation",
    "QA questions": "QA questions",
    "learner_state": "Learner state",
    "fit": "Pedagogical fit",
    "cpf": "CPF",
    "recall": "Recall@10",
    "ndcg": "nDCG@10",
    "mrr": "MRR",
}
PALETTE = ("#4477AA", "#228877", "#D98B37", "#667799", "#A46598", "#335476", "#BF4538")
MAIN = BASE[:6] + ("full",)


def _label(name):
    words = name.replace("_", " ")
    return LABELS.get(name, words[:1].upper() + words[1:])


def _canvas(width, height, n=1, **kwargs):
    fig = Figure(figsize=(width, height), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, n, **kwargs))
    for i, ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E6EBF0", lw=0.6)
        ax.tick_params(length=0)
        if n > 1:
            ax.text(0, 1.05, chr(97 + i), weight="bold", transform=ax.transAxes)
    return fig, axes


def _counts(ax, counts, label, *, percentages=False):
    y = np.arange(len(counts))
    bars = ax.barh(y, list(counts.values()), color=PALETTE[0], height=0.63)
    labels = [f"{v:,}" for v in counts.values()]
    if percentages and sum(counts.values()):
        labels = [f"{v:,} ({100 * v / sum(counts.values()):.1f}%)" for v in counts.values()]
    ax.bar_label(bars, labels=labels, padding=4, fontsize=8)
    ax.set_yticks(y, [_label(k) for k in counts])
    ax.set_xlabel(label)
    ax.margins(x=0.65 if percentages else 0.29)
    ax.invert_yaxis()


def _overview(results):
    nodes = results["graph"]["nodes"]
    datasets = {"index": results["graph"]["units"]}
    test = results["retrieval"]["methods"].get("full")
    qa = results["ratings"]["qa"].get("full")
    debug = results["debug"]["methods"].get("full")
    if test:
        datasets["retrieval queries"] = test["queries"]
    if qa:
        datasets["QA questions"] = qa["expected"]
    if debug:
        datasets["debugging cases"] = debug["n"]
    if results["classroom"]:
        grade = results["classroom"]["grade"]
        datasets["students with grades"] = grade["access"]["n"] + grade["comparison"]["n"]
    fig, axes = _canvas(9, 3.0, 2)
    _counts(
        axes[0],
        {("learner_state" if k == "learner" else k): v for k, v in nodes.items()},
        "Graph nodes",
    )
    _counts(axes[1], datasets, "Count")
    return fig


def _growth(history):
    rows = sorted(history, key=lambda x: x["time"])
    panels = [("Node, edge and index counts", ("nodes", "edges", "units"), 1)]
    for field, name, factor in (
        ("retrieval_s", "Retrieval (ms)", 1000),
        ("update_s", "Update (min)", 1 / 60),
    ):
        if any(row.get(field) is not None for row in rows):
            panels.append((name, (field,), factor))
    fig, axes = _canvas(3.6 * len(panels) + 0.6, 3.3, len(panels))
    x = np.arange(1, len(rows) + 1)
    for i, (ax, (label, fields, scale)) in enumerate(zip(axes, panels, strict=True)):
        for j, key in enumerate(fields):
            y = [r[key] * scale if r.get(key) is not None else np.nan for r in rows]
            ax.plot(x, y, color=PALETTE[j + i], marker="o", ms=4, label=_label(key))
        ax.set_xticks(x)
        ax.set(xlabel="Chronological snapshot", ylabel=label)
        if len(fields) > 1:
            ax.legend(frameon=False, fontsize=8)
    return fig


def _audit(tasks):
    fig, (ax,) = _canvas(7, 3.2)
    order = [k for k in ("entity", "relation", "alignment", "prerequisite") if k in tasks]
    order += sorted(set(tasks) - set(order))
    y = np.arange(len(order))
    for j, key in enumerate(("precision", "recall", "f1")):
        values = [tasks[k][key] for k in order]
        ax.barh(y + 0.21 * (j - 1), values, 0.2, color=PALETTE[j], label=key.capitalize())
    ax.set_yticks(y, [_label(k) for k in order])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    return fig


def _metrics(methods, source, fields):
    eligible = [m for m in methods if all(source.get(m, {}).get(k) is not None for k in fields)]
    if not eligible:
        return None
    y = np.arange(len(eligible))
    fig, axes = _canvas(2.6 + 2.3 * len(fields), 1.45 + len(y) * 0.36, len(fields), sharey=True)
    colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(methods)}
    colors.update(full=PALETTE[-1], frozen="#89959D")
    axes[0].set_yticks(y, [_label(k) for k in eligible])
    axes[0].invert_yaxis()
    for ax, metric in zip(axes, fields, strict=True):
        values = [source[m][metric] for m in eligible]
        scale = (1, 5) if metric in QA_METRICS else (0, 1)
        if scale[0]:
            ax.scatter(values, y, color=[colors[m] for m in eligible], s=34)
            ax.set_xticks([1, 2, 3, 4, 5])
        else:
            ax.barh(y, values, height=0.63, color=[colors[m] for m in eligible])
            ax.set_xticks([0, 0.5, 1])
        ax.set_xlim(*(scale if not scale[0] else (0.86, 5.14)))
        ax.set_xlabel(_label(metric))
        for pos, value in enumerate(values):
            ax.text(
                1.04,
                pos,
                f"{value:.2f}" if scale[0] else f"{value:.3f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=8,
            )
    return fig


def _debug(report):
    methods = report["methods"]
    ordered = [name for name in DEBUG if name in methods]
    has_types = bool(report["error_counts"])
    has_scores = all("usefulness" in methods[m] for m in ordered)
    n = 1 + int(has_types) + int(has_scores)
    fig, axes = _canvas(2.3 + n * 3.4, 3.2, n)
    y = np.arange(len(ordered))
    for j, (key, label) in enumerate(
        (("first_pct", "First attempt"), ("cumulative_pct", "Within two attempts"))
    ):
        values = [methods[k][key] for k in ordered]
        bars = axes[0].barh(
            y + (j - 0.5) * 0.34, values, height=0.31, label=label, color=PALETTE[j]
        )
        axes[0].bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    axes[0].set_yticks(y, [_label(k) for k in ordered])
    axes[0].set(xlim=(0, 118), xlabel="Pass rate (%)")
    axes[0].set_xticks(np.arange(0, 101, 25))
    axes[0].invert_yaxis()
    axes[0].legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.08), frameon=False, fontsize=8, ncol=2
    )
    if has_scores:
        axes[1].scatter([methods[k]["usefulness"] for k in ordered], y, c=PALETTE[2])
        axes[1].set(xlim=(0.9, 5.1), ylim=axes[0].get_ylim(), xlabel="Hint usefulness")
        axes[1].set_yticks(y, [_label(k) for k in ordered])
    if has_types:
        _counts(axes[-1], report["error_counts"], "Cases by error type", percentages=True)
    return fig


def _effects(outcomes):
    names = [name for name in COMMON if "g" in outcomes.get(name, {})]
    if not names:
        return None
    fig, (ax,) = _canvas(8, 1.5 + 0.38 * len(names))
    ax.axvline(0, color="#46525D", lw=1, ls="--")
    for y, name in enumerate(names):
        g = outcomes[name]["g"]
        lo, hi = outcomes[name]["g_ci95"]
        color = PALETTE[0 if name == "grade" else 1 if name in ("clicks", "hours") else 2]
        ax.errorbar(g, y, xerr=hi - g, fmt="o", color=color, capsize=3)
        ax.text(
            1.04,
            y,
            f"{g:.2f}  [{lo:.2f}, {hi:.2f}]",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=8,
        )
    ax.set_yticks(np.arange(len(names)), [_label(k) for k in names])
    ax.set_xlabel("Access minus comparison (Hedges’ g, 95% CI)")
    ax.invert_yaxis()
    return fig


def render(results, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    files = []

    def save(number, figure):
        if figure is None:
            return
        path = directory / f"figure_{number:02d}.pdf"
        figure.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})
        figure.clear()
        files.append(str(path.relative_to(directory.parent)))

    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#B4BEC7",
        }
    ):
        if results["graph"].get("nodes") and "units" in results["graph"]:
            save(3, _overview(results))
        if results["snapshots"]:
            save(4, _growth(results["snapshots"]))
        if results["audit"]["tasks"]:
            save(5, _audit(results["audit"]["tasks"]))
        ranking = results["retrieval"]["methods"]
        qa = results["ratings"]["qa"]
        save(6, _metrics(MAIN, ranking, ("recall", "mrr", "ndcg")))
        save(7, _metrics(MAIN, qa, QA_METRICS + ("cpf",)))
        ablation = ("full",) + COMPONENTS
        merged = {m: {**ranking.get(m, {}), **qa.get(m, {})} for m in ablation}
        save(8, _metrics(ablation, merged, ("recall", "groundedness", "fit")))
        if results["debug"]["methods"]:
            save(9, _debug(results["debug"]))
        save(11, _effects(results["classroom"]))
    return files
