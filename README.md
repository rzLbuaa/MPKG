# MPKG-EDU Artifact Package

This repository provides a public artifact package for the paper **MPKG-EDU: A private-domain knowledge-graph architecture for multimodal course support with learner-aware retrieval**.

The package contains schema files, pseudocode, prompt templates, baseline settings, evaluation scripts, synthetic workflow examples, and de-identified aggregate tables. It does not contain the raw course corpus, learner traces, programming submissions, platform logs, private instructional documents, model checkpoints, or production deployment credentials.

## Repository contents

```text
mpkg-edu-artifact/
├── README.md
├── MANIFEST.md
├── CITATION.cff
├── LICENSE
├── requirements.txt
├── configs/
│   ├── baseline_settings.yaml
│   ├── inference_settings.yaml
│   └── reranking_weights.yaml
├── schema/
│   ├── graph_schema.json
│   ├── node_types.yaml
│   ├── edge_types.yaml
│   └── ontology_terms.csv
├── pseudocode/
│   ├── graph_construction.md
│   ├── learner_aware_retrieval.md
│   ├── unsupported_answer_control.md
│   └── incremental_update.md
├── prompts/
│   ├── qa_generation_prompt.txt
│   ├── debugging_hint_prompt.txt
│   ├── unsupported_answer_check_prompt.txt
│   └── reranker_feature_template.json
├── scripts/
│   ├── metrics.py
│   ├── validate_artifact.py
│   ├── build_synthetic_graph.py
│   ├── run_synthetic_retrieval.py
│   └── reproduce_aggregate_tables.py
├── synthetic_examples/
│   ├── evidence_units.csv
│   ├── graph_edges.csv
│   ├── learner_events.csv
│   ├── queries.jsonl
│   └── debugging_cases.jsonl
├── aggregate_tables/
│   ├── graph_inventory.csv
│   ├── intrinsic_graph_audit.csv
│   ├── retrieval_results.csv
│   ├── agentic_rag_baselines.csv
│   ├── qa_human_eval.csv
│   ├── debugging_results.csv
│   ├── deployment_effect_sizes.csv
│   └── sensitivity_analysis.csv
└── docs/
    ├── data_governance.md
    └── reproducibility_scope.md
```

## Reproducibility scope

This package supports public inspection of the reported experimental protocol and artifact structure. It provides:

- typed graph schema and ontology terms;
- reranking and evidence-budget settings;
- baseline configuration sheets;
- prompt and response-control templates;
- synthetic examples with the same workflow structure as the private deployment;
- aggregate tables reported without learner-level records;
- scripts for validating the package and running the synthetic retrieval workflow.

The package is not a release of the production course system. 

## Quick start

Use Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/validate_artifact.py
python scripts/build_synthetic_graph.py
python scripts/run_synthetic_retrieval.py
python scripts/reproduce_aggregate_tables.py
```

Expected generated files:

```text
build/synthetic_graph.json
build/synthetic_retrieval_results.csv
build/aggregate_summary.json
```

## Data access statement

The raw course corpus, learner traces, programming submissions, platform logs, and production deployment files are not publicly released because they contain private instructional materials and potentially re-identifiable learner information. Requests for additional de-identified aggregate materials, controlled access, or full implementation details should be directed to the corresponding author listed in the paper and are subject to institutional approval and data-use restrictions.


## Notes on aggregate tables

The CSV files in `aggregate_tables/` contain manuscript-level aggregate values and figure-table values without learner-level records. They are provided for inspection of reported quantities and file formats. Raw records and private materials are excluded.
