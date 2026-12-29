# Retrieval and learner history

## Inputs

`Engine(bundle, events, embed, config, seed)` uses the materialized graph, prior learner events, a text encoder callable and the retrieval configuration. Each request requires `id`, `text` and a numeric `time` in the same units as all graph and event timestamps. Supply a de-identified `learner` key to use history. A query can supply a shared-space `vector`, `roles`, `error_type` and assignment `constraints`. Agentic subqueries use the text encoder when they differ from the original question. Search planning and checking receive only the question ID, text, constraints and error type.

A unit with an empty or absent `roles` array is available to the entire course. Any restricted unit needs at least one role in common with the query. The `private` flag marks a private course document for the grounding ablation. Its role list governs access. A missing query role list grants no restricted access. Resolve roles from the trusted course identity service before calling the engine.

The index and graph apply the same eligibility mask. Query time bounds unit releases, concept tags, typed links and logged revisions. The optional `cutoff` further restricts the graph to the earlier of the two times. Both sides of the snapshot comparison use this bound. The frozen arm keeps each link's original weight, including for links first introduced after the initial build. The updated arm takes the latest effective weight at or before the bound. Both arms compute learner state immediately before the query.

### Learner events

Each record in `events.jsonl` describes one interaction. The engine groups events by learner, orders by time and ignores all events with timestamps equal to or later than the query.

| Field | Type | Interpretation |
| --- | --- | --- |
| `learner` | string | Required de-identified learner key |
| `time` | number | Required event timestamp |
| `concepts` | string array | Concepts touched in this event |
| `kind` | string | Event category. The engine discards `assessment` and `grade` rows |
| `correct` | Boolean | Outcome of a practice opportunity only |
| `error` | Boolean | Error flag, useful for ungraded attempts |
| `mastery` | object | Map from concept IDs to mastery scores in [0, 1] |
| `difficulty` | number | Updated target difficulty in [0, 1] |
| `progress` | number | Updated course position in [0, 1] |

Use pre-query mastery estimates from the course platform when available. A supplied estimate replaces the score for that concept on the event. For practice records without an estimate, the ordinary learner model uses the smoothed fraction of correct practice attempts, `(1 + successes) / (2 + attempts)`. KT-Graph Tutor uses Bayesian knowledge tracing with initial mastery 0.5. Each practice response updates the posterior with guess and slip probabilities and then applies the learning transition. An incorrect practice response or explicit error contributes one event to the recent-error window. A concept's error fraction is the share of events in that window tagged with the concept. Empty history gives neutral 0.5 components. Coverage counts interactions per concept.

## Candidate rankings

Normalize all vectors to unit length. Each run permutes index insertion order and uses the same seeded permutation for score ties. FAISS uses HNSW and inner product, with a selector for eligible rows. If a selective mask leaves too few ANN hits, the engine takes the exact top candidates from the authorized subset. The NumPy backend uses exact cosine throughout. For repeatable single-threaded HNSW builds set `OMP_NUM_THREADS=1` before starting Python.

| Method | Evidence index | Ranking and generation context |
| --- | --- | --- |
| `text` | Text | Cosine order |
| `private` | Private vector | Cosine order |
| `multimodal` | All modalities | Cosine order |
| `graph` | All modalities | Similarity, topology and instructor approval. Neutral anchor need |
| `learner` | Private vector | Similarity and learner fit on dense hits |
| `kt` | All modalities | Graph expansion and tracing-based fit with need equal to one minus traced mastery. Ranked units only |
| `agent_private`, `agent_multimodal` | Private vector or all modalities | Plan once, retrieve and check at most twice. Merge by highest cosine, best within-step rank and provenance ID |
| `full` | All modalities | Four-feature ranking, complementary units, typed paths and a separate claim check |

The text index defaults to `text`. The private vector index admits `text`, `code`, `slide`, `transcript`, `trace` and `audio`. Set `text_modalities` and `private_modalities` to change these memberships. Per-unit Boolean fields `text_index` and `private_index` take precedence. Every index obeys the same access checks.

Graph expansion begins with concepts on authorized seeds. Each anchor score averages normalized query–concept similarity, the largest normalized similarity among its seeds and its need. The traverser enumerates simple paths whose internal nodes are concepts or errors. Prerequisite links follow their documented source-to-target direction. A repair link requires a matching error type. Other links may be traversed in reverse. The returned edge records always preserve the stored direction. A path has support equal to the product of clipped edge confidences divided by its length.

The evaluation list deduplicates the pair `(source, location)` after scoring and retains the best representation. `engine.canonical` maps unit IDs to the lexicographically first ID at that location for matching references. Generation receives the selected representation's own ID and text. Complementary selection subtracts the maximum normalized similarity to a previously selected unit times the redundancy penalty. Connector selection prioritizes uncovered units, uncovered anchors, the product of ranking and path scores, then shorter paths. Final tie breaks use source and edge identifiers.

## Retrieval configuration

| Keys | Values and use |
| --- | --- |
| `backend`, `M`, `ef_search` | `faiss` for HNSW, `numpy` for exact search. HNSW defaults to 32 neighbors and search breadth 128 |
| `k0`, `anchors`, `hops` | 12 seed units, 5 anchors, 2 hops |
| `alignment` | 0.60 minimum score for links with a cross-modal alignment score |
| `weights` | [0.35, 0.25, 0.25, 0.15] in semantic, topological, learner-fit and grounding order |
| `budget`, `connectors`, `rho` | 8 evidence units, 4 paths, 0.10 redundancy penalty |
| `recent_errors` | 20 error events |
| `bkt` | Configurable `learn`, `guess` and `slip` probabilities, defaulting to 0.10, 0.20 and 0.10 |
| `cutoff` | Optional upper bound for graph eligibility and weight revisions |

Index membership, the practice estimator, BKT parameters, recent-error window and the following ablation conventions are implementation choices. `no_alignment` removes links and associated dynamic tags scored by cross-modal alignment. `no_private` excludes private units and zeros the approval term. `no_learner` zeros the learner-fit term while preserving anchor selection and the learner summary supplied to generation. `frozen` ignores logged weight revisions. Feature ablations retain the other coefficients.

## Paired experiments and timing

Call `engine.warmup()` before timing requests. `engine.index_s` accumulates index construction time. `engine.index_bytes(method)` measures serialized FAISS storage or the equivalent dense matrix bytes in exact mode. The graph query counter records one logical batched expansion over a materialized adjacency list. `vector_s` covers the search including query encoding when needed. `graph_s` covers graph feature construction, ranking and selection for graph methods. End-to-end latency additionally includes model calls and response controls.

`prepared = engine.prepare(query, "full")` retains candidates, features and path support for one query. `engine.rerank(prepared, overrides)` reuses them for weights, evidence or connector budgets, redundancy penalties and `induction`. Setting `induction` to false selects the first distinct ranked units and recomputes connectors. Changing anchor count, graph depth, snapshot or alignment threshold requires a fresh preparation. Generator path visibility and suppression act downstream of retrieval. The two comparisons reuse the same ranking and selected context.
