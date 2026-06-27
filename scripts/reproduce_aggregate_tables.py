"""Read public aggregate tables and write a compact JSON summary."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "aggregate_summary.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    summary = {}

    graph_inventory = read_csv(ROOT / "aggregate_tables" / "graph_inventory.csv")
    summary["graph_inventory"] = {row["category"]: int(row["count"]) for row in graph_inventory}

    retrieval = read_csv(ROOT / "aggregate_tables" / "retrieval_results.csv")
    full = next(row for row in retrieval if row["method"] == "Full model")
    kt = next(row for row in retrieval if row["method"] == "KT-Graph Tutor")
    summary["full_vs_kt_retrieval_delta"] = {
        "recall_at_10": round(float(full["recall_at_10"]) - float(kt["recall_at_10"]), 3),
        "mrr": round(float(full["mrr"]) - float(kt["mrr"]), 3),
        "ndcg_at_10": round(float(full["ndcg_at_10"]) - float(kt["ndcg_at_10"]), 3),
    }

    debugging = read_csv(ROOT / "aggregate_tables" / "debugging_results.csv")
    full_dbg = next(row for row in debugging if row["method"] == "Full model")
    summary["debugging_full_model"] = {
        "pass_at_1": float(full_dbg["pass_at_1"]),
        "two_round_cumulative_success": float(full_dbg["two_round_cumulative_success"]),
        "hint_usefulness": float(full_dbg["hint_usefulness"]),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
