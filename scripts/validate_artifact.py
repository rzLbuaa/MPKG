"""Validate public artifact structure and synthetic data files.

The script checks file presence, parses CSV/JSONL files, validates selected
schema constraints, and scans synthetic examples for simple personal-data
patterns. It does not access private course data.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "README.md",
    "MANIFEST.md",
    "CITATION.cff",
    "LICENSE",
    "requirements.txt",
    "schema/graph_schema.json",
    "schema/node_types.yaml",
    "schema/edge_types.yaml",
    "schema/ontology_terms.csv",
    "configs/inference_settings.yaml",
    "configs/baseline_settings.yaml",
    "configs/reranking_weights.yaml",
    "prompts/qa_generation_prompt.txt",
    "prompts/debugging_hint_prompt.txt",
    "prompts/unsupported_answer_check_prompt.txt",
    "prompts/reranker_feature_template.json",
    "synthetic_examples/evidence_units.csv",
    "synthetic_examples/graph_edges.csv",
    "synthetic_examples/learner_events.csv",
    "synthetic_examples/queries.jsonl",
    "synthetic_examples/debugging_cases.jsonl",
    "aggregate_tables/graph_inventory.csv",
    "aggregate_tables/intrinsic_graph_audit.csv",
    "aggregate_tables/retrieval_results.csv",
    "aggregate_tables/agentic_rag_baselines.csv",
    "aggregate_tables/qa_human_eval.csv",
    "aggregate_tables/debugging_results.csv",
    "aggregate_tables/deployment_effect_sizes.csv",
    "aggregate_tables/sensitivity_analysis.csv",
    "docs/data_governance.md",
    "docs/reproducibility_scope.md",
]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\-\s]{7,}\d)(?!\d)")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return records


def check_required_files() -> None:
    missing = [file for file in REQUIRED_FILES if not (ROOT / file).exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def check_parseable_files() -> None:
    for path in (ROOT / "synthetic_examples").glob("*.csv"):
        rows = read_csv(path)
        if not rows:
            raise ValueError(f"CSV file has no rows: {path}")
    for path in (ROOT / "aggregate_tables").glob("*.csv"):
        rows = read_csv(path)
        if not rows:
            raise ValueError(f"CSV file has no rows: {path}")
    for path in (ROOT / "synthetic_examples").glob("*.jsonl"):
        rows = read_jsonl(path)
        if not rows:
            raise ValueError(f"JSONL file has no records: {path}")
    json.loads((ROOT / "schema/graph_schema.json").read_text(encoding="utf-8"))
    json.loads((ROOT / "prompts/reranker_feature_template.json").read_text(encoding="utf-8"))


def check_graph_inventory() -> None:
    rows = read_csv(ROOT / "aggregate_tables/graph_inventory.csv")
    counts = {row["category"]: int(row["count"]) for row in rows}
    node_parts = [
        "concept_nodes",
        "resource_or_evidence_nodes",
        "private_document_nodes",
        "learner_state_nodes",
        "task_or_question_nodes",
        "error_pattern_nodes",
    ]
    expected_total = sum(counts[key] for key in node_parts)
    if counts.get("total_nodes") != expected_total:
        raise ValueError(f"Node total mismatch: {counts.get('total_nodes')} != {expected_total}")


def scan_for_private_identifiers() -> None:
    paths = list((ROOT / "synthetic_examples").glob("*")) + list((ROOT / "aggregate_tables").glob("*"))
    for path in paths:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            if EMAIL_RE.search(text):
                raise ValueError(f"Potential email address found in public data file: {path}")
            if PHONE_RE.search(text):
                raise ValueError(f"Potential phone-like identifier found in public data file: {path}")


def main() -> None:
    check_required_files()
    check_parseable_files()
    check_graph_inventory()
    scan_for_private_identifiers()
    print("Artifact validation passed.")


if __name__ == "__main__":
    main()
