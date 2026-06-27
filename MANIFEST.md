# Artifact Manifest

| Path | Content |
|---|---|
| `schema/graph_schema.json` | Machine-readable node and edge schema. |
| `schema/node_types.yaml` | Node type definitions used by MPKG-EDU. |
| `schema/edge_types.yaml` | Edge type definitions and expected source-target pairs. |
| `schema/ontology_terms.csv` | Synthetic course ontology terms for workflow testing. |
| `configs/inference_settings.yaml` | Main inference and retrieval settings. |
| `configs/baseline_settings.yaml` | Baseline component coverage and budget controls. |
| `configs/reranking_weights.yaml` | Default reranking coefficients and budget-selection record. |
| `pseudocode/*.md` | Pseudocode for construction, retrieval, answer control, and incremental update. |
| `prompts/*.txt` | Prompt templates for course QA, debugging hints, and evidence checking. |
| `synthetic_examples/*` | Synthetic workflow examples without private content or learner identifiers. |
| `aggregate_tables/*` | De-identified aggregate tables corresponding to manuscript-level results. |
| `scripts/*.py` | Validation and synthetic workflow scripts. |
| `docs/data_governance.md` | Public data-governance note. |
| `docs/reproducibility_scope.md` | Reproducibility boundary statement. |
