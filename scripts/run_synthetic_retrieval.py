"""Run a deterministic synthetic retrieval workflow.

The workflow uses lexical overlap and simple graph/learner/private-grounding
features. It is intended for artifact inspection, not for reproducing private
benchmark scores.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
sys.path.insert(0, str(ROOT / "scripts"))

from metrics import ndcg_at_k, recall_at_k, reciprocal_rank  # noqa: E402

WEIGHTS = {
    "semantic": 0.35,
    "topology": 0.25,
    "learner": 0.25,
    "grounding": 0.15,
}

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokens(text: str) -> set[str]:
    return {match.group(0).lower() for match in TOKEN_RE.finditer(text)}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def lexical_score(query: str, content: str) -> float:
    q = tokens(query)
    c = tokens(content)
    if not q or not c:
        return 0.0
    return len(q & c) / len(q)


def learner_concepts(learner_hash: str, events: list[dict[str, str]]) -> set[str]:
    return {row["concept_id"] for row in events if row["learner_hash"] == learner_hash and row["concept_id"]}


def rank_for_query(query: dict, evidence: list[dict[str, str]], events: list[dict[str, str]]) -> list[tuple[str, float]]:
    learner_related = learner_concepts(query["learner_hash"], events)
    target_concepts = set(query.get("target_concepts", []))
    rows = []
    for item in evidence:
        semantic = lexical_score(query["query"], item["content"] + " " + item["label"])
        topology = 1.0 if item["concept_id"] in target_concepts else 0.25
        learner = 1.0 if item["concept_id"] in learner_related else 0.25
        grounding = float(item["private_grounding"])
        score = (
            WEIGHTS["semantic"] * semantic
            + WEIGHTS["topology"] * topology
            + WEIGHTS["learner"] * learner
            + WEIGHTS["grounding"] * grounding
        )
        rows.append((item["evidence_id"], round(score, 6)))
    return sorted(rows, key=lambda row: (-row[1], row[0]))


def main() -> None:
    evidence = read_csv(ROOT / "synthetic_examples" / "evidence_units.csv")
    events = read_csv(ROOT / "synthetic_examples" / "learner_events.csv")
    queries = read_jsonl(ROOT / "synthetic_examples" / "queries.jsonl")

    output_rows = []
    metric_rows = []
    for query in queries:
        ranked = rank_for_query(query, evidence, events)
        ranked_ids = [item_id for item_id, _ in ranked]
        relevant = query["relevant_evidence_ids"]
        metric_rows.append(
            {
                "query_id": query["query_id"],
                "recall_at_8": recall_at_k(ranked_ids, relevant, k=8),
                "mrr": reciprocal_rank(ranked_ids, relevant),
                "ndcg_at_8": ndcg_at_k(ranked_ids, relevant, k=8),
            }
        )
        for rank, (evidence_id, score) in enumerate(ranked[:8], start=1):
            output_rows.append(
                {
                    "query_id": query["query_id"],
                    "rank": rank,
                    "evidence_id": evidence_id,
                    "score": score,
                    "is_relevant": int(evidence_id in relevant),
                }
            )

    BUILD.mkdir(parents=True, exist_ok=True)
    result_path = BUILD / "synthetic_retrieval_results.csv"
    with result_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query_id", "rank", "evidence_id", "score", "is_relevant"])
        writer.writeheader()
        writer.writerows(output_rows)

    metrics_path = BUILD / "synthetic_retrieval_metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query_id", "recall_at_8", "mrr", "ndcg_at_8"])
        writer.writeheader()
        writer.writerows(metric_rows)

    print(f"Wrote {result_path.relative_to(ROOT)}")
    print(f"Wrote {metrics_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
