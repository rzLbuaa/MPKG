"""Build a small synthetic graph JSON file from public synthetic examples."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "synthetic_graph.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    evidence = read_csv(ROOT / "synthetic_examples" / "evidence_units.csv")
    ontology = read_csv(ROOT / "schema" / "ontology_terms.csv")
    edges = read_csv(ROOT / "synthetic_examples" / "graph_edges.csv")

    nodes = []
    for row in ontology:
        nodes.append(
            {
                "id": row["term_id"],
                "type": "Concept",
                "label": row["label"],
                "unit": row["unit"],
                "level": row["level"],
                "description": row["description"],
            }
        )
    nodes.append(
        {
            "id": "PD001",
            "type": "PrivateDocument",
            "label": "Synthetic lab note collection",
            "source_type": "synthetic_private_document",
            "access_level": "public_synthetic_placeholder",
            "provenance": "synthetic_examples",
        }
    )
    for row in evidence:
        nodes.append(
            {
                "id": row["evidence_id"],
                "type": row["node_type"],
                "label": row["label"],
                "modality": row["modality"],
                "source_type": row["source_type"],
                "concept_id": row["concept_id"],
                "private_grounding": int(row["private_grounding"]),
                "content": row["content"],
            }
        )

    graph = {"nodes": nodes, "edges": edges}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)} with {len(nodes)} nodes and {len(edges)} edges.")


if __name__ == "__main__":
    main()
