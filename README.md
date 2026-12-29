# MPKG-EDU

Experiment code for **MPKG-EDU: A private-domain knowledge-graph architecture for multimodal course support with learner-aware retrieval**.

The retriever ranks authorized course evidence for a learner. The generator reads a complementary subset of that ranking and a separate set of typed paths. A second model call checks each claim before release. The benchmark separates changes to ranking, evidence selection, path visibility and claim suppression.

This repository contains Python source, experiment settings, documentation and tests. Course content, embeddings, trained weights, submissions, ratings, credentials and experiment outputs stay outside the repository.

## Installation

Use Python 3.11 or 3.12. Run the following from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m mpkg plan
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The plan and tests run without access to course services. Install `python -m pip install ".[neo4j]"` for the optional database export.

## Full experiment

Keep the input directory and run directory separate. Configure the private endpoints and the tokenizer described in [Runtime](docs/runtime.md). The [input specification](docs/inputs.md) covers course resources, benchmark splits and debugging records. Use a private copy of [paper.toml](mpkg/paper.toml) when the deployment requires different model identifiers or grading settings.

```bash
python -m mpkg all --data /srv/course/input --out /srv/course/runs/main
```

The command builds the graph, runs retrieval and generation, grades repairs, exports blind review packs and runs the full validation grid. Repeat the command with the same paths to resume completed checkpoints. The full grid evaluates **1,771 settings on 250 validation queries**, equivalent to 442,750 timed requests with separate generation and verification. The fixed-weight test benchmark and the validation search are independent. The grid reports its selected weights without overwriting the published test configuration.

Record independent ratings, adjudications and validation annotations using the [scoring guide](docs/evaluation.md). The following command computes the final statistics and figures without invoking a model.

```bash
python -m mpkg summarize --data /srv/course/input --out /srv/course/runs/main
```

Append `--config /srv/course/local.toml` to each invocation when using a private configuration. A run keeps a configuration and input fingerprint. Use a separate run directory for a different protocol or model deployment.

## Experiment map

| Stage | Computation | Paper |
| --- | --- | --- |
| `build` | Segmentation, encoding, entity and relation decisions, prerequisite affinity, cross-modal alignment, versioned graph and vector index | Eqs. 2–5, 12–13 |
| `prepare` | Build, chronological partition, duplicate and family checks, snapshot timing | Sections 4.2–4.3 |
| `rank` | Nine retrieval methods, five initializations, component and parameter sweeps, paired query statistics | Eqs. 6–8, Tables 4–6, 9 |
| `qa` | Controlled generation, claim verification, online costs, four component comparisons and three post-ranking interventions | Eqs. 9–10, Tables 7–8 |
| `debug` | Interpreter, graph-free LLM, trace RAG, structured tutor and MPKG-EDU on the same held-out cases | Section 5.2.3 |
| `blind` | Randomized QA and debugging review packs with a separate private key | Table 11 |
| `tune` | Full four-weight simplex search with an observed latency penalty | Eq. 11 |
| `summarize` | Graph audit, ranking tests, ratings, path fidelity, debugging, failures, classroom comparisons and plots | Sections 4.4–4.6, 5 |

The ranking stage scores each distinct source location once, before any generation budget is applied. The QA stage keeps the same ranking for the three mechanism comparisons. The path-free generator receives a length-preserving neutral token slot. The verifier sees the original paths in both conditions. The suppression comparison reuses one draft and one verification response. All conditions enforce disclosure checks.

## Run artifacts

The output directory is private. It contains the run manifest, local checkpoints, per-request records, validation database, review packs, `summary.json` and the empirical figures. The report includes coverage and pending annotation counts. Missing ratings remain pending. Audit, snapshot and classroom analyses use the corresponding external records when supplied. Only de-identified review packs are intended for distribution to authorized raters.

## Implementation notes

- [Graph construction](docs/build.md) describes the ontology, classifier arrays, modality projections, timestamps and optional Neo4j export.
- [Retrieval](docs/retrieval.md) specifies history estimation, access rules, all comparators, reranking, graph traversal and sensitivity settings.
- [Runtime](docs/runtime.md) specifies the token-ID interface, model calls, timing and grading backends.
- [Inputs](docs/inputs.md) and [evaluation](docs/evaluation.md) define the data and annotation contracts.

The code implements the published algorithms and experiment protocol. Course-specific encoder checkpoints, the institution-hosted instruction model, its rendering template and the grading environment are deployment inputs. Parameters left open by the paper, including the practice estimator, tracing coefficients, classifier thresholds, decoding seed and endpoint names, are configurable. The default debugging mode regrades recorded repair sources. Model-generated repairs are a separate experimental mode.
