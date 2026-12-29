# Constructing the course graph

The builder accepts segmented units, source-level records, or both. Input files are UTF-8 JSON Lines under the experiment's input directory. IDs are nonempty strings. Use a common epoch in seconds for release times and revisions. Omitted release times default to zero. Clip times and subtitle offsets are seconds from the start of a recording.

## Input contracts

| File | Fields and behavior |
| --- | --- |
| `concepts.jsonl` | `id`, `text`, optional `time`, `vector` and `graph_vector`. The concept embedding serves as the graph embedding when no separate graph embedding is given. |
| `errors.jsonl` | Error patterns with `id`, `text` and optional `time`. |
| `nodes.jsonl` | Optional auxiliary nodes with `id`, `type` (`task` or `learner`), optional `text` and `time`. Use pseudonymous node IDs. Auxiliary nodes contribute to inventory counts and never enter the evidence index. |
| `units.jsonl` | `id`, `text`, `source`, `location`, `modality`, `concepts` (static concept ID array), `difficulty` in [0,1], `private`, `approved`, optional `time`, `roles`, `vector`, `features`, `align_to` and `midpoint`. |
| `sources.jsonl` | An unsegmented source uses its own `id`, plus metadata shared with units and the modality-specific fields below. Generated unit IDs have the form `source#location`. |
| `edges.jsonl` | `id`, `src`, `dst`, `kind`, `weight`, optional `time`, `alignment`, `error_type`, `documented` and `revisions`. Endpoints refer to node IDs or individual unit IDs. |
| `revisions.jsonl` | One event per row with `edge`, `time`, `weight` and optional pseudonymous `interaction`. Alternatively attach a list of `time`, `weight` objects to the edge as `revisions`. Each edge has at most one revision at a given time. |
| `snapshots.jsonl` | One inclusive `time` per snapshot, strictly increasing through the last release and revision. Use the four recorded cutoffs for the growth experiment. |

Unit, concept, error and auxiliary IDs occupy a single namespace. The pair `(source, location)` identifies duplicate presentations of a passage. If omitted, source and location default to the unit ID and `whole`. The defaults for modality, difficulty, concepts, approval and private grounding are `text`, 0.5, the empty list, false and false. Access restrictions use `roles`. Set these explicitly for restricted material. The private flag distinguishes the grounding condition in the ablation. Roles and approval have separate effects on eligibility and ranking.

### Segmentation

| Modality | Fields | Locations |
| --- | --- | --- |
| `text`, `audio`, `transcript` | `text` containing the body or transcription, encoded by the configured tokenizer | `tokens-start-stop`, zero-based with exclusive stop |
| `code` | Python source in `text`. Top-level functions and classes retain decorators. Incomplete programs use line blocks. | `lines-start-end`, one-based inclusive |
| `slide` | `pages` is an ordered array of strings or objects with `text` and optional `features`, `vector`, `align_to`, `concepts`, `difficulty` | `page-index`, one-based |
| `video` | `duration`, `cues` with `start`, `end`, `text`, and `frames` with `time`, `vector`. Each clip uses overlapping transcript cues and the mean of its frame features. | `clip-index`, one-based, with `start`, `end` and `midpoint` retained |
| `image`, `keyframe`, `trace` | `text` containing the caption, OCR or execution trace, plus any visual features | `whole` |

Token windows share 40 tokens. Windows, long code blocks and clips are balanced to avoid short tails, targeting 180–260 tokens, 25–80 lines and 30–45 seconds respectively. Short sources and indivisible remainders retain all content. For an externally segmented course, use the original locations directly in `units.jsonl`.

### Encoders and alignment

A `vector` is the final shared-space representation. The builder normalizes it. A `features` object maps modality names to encoder vectors. For missing textual or code features, the builder calls the configured text or code endpoint when a final vector is absent. Audio transcription, OCR and visual feature extraction occur on the course infrastructure before ingestion.

For Eq. 12, optional `model.npz` arrays `<modality>_W` and `<modality>_b` have shapes `(dimension, input_width)` and `(dimension,)`. Without a projection the input width must already equal `dimension` (768 by default). Query embeddings must use that same output space. In the absence of a final vector, the builder normalizes the weighted sum of projected unit vectors. The optional `fusion_weights` map assigns a coefficient to each modality, defaulting to 1.

`align_to` selects candidate concepts by ID. It accepts an array or a mapping from concept ID to subtitle anchor time. Visual, audio and multi-feature units default to all concepts. An empty array disables automatic alignment for that unit, useful when importing scored links. Eq. 13 uses each projected vector's cosine with the concept and adds the temporal term when both `midpoint` and anchor time exist. The resulting `demonstrates` edge has ID `align:conceptID:unitID`. The unrounded score is kept for all threshold experiments. Only links passing the configured threshold enter the default inventory and Neo4j materialization. Keep alignment-derived tags out of the static `concepts` array so the no-alignment condition removes them.

## Entity and relation inference

For inference from candidate mentions, supply `mentions.jsonl` and classifier arrays in `model.npz`. All arrays load without pickle. Each row binds the following fields to an evidence unit at its release time.

- `unit` is the unit ID. Optional `contextual` has shape `(tokens, hidden_width)`. When omitted, the contextual endpoint returns the token states from Eq. 2.
- `entities` contains candidate objects with unique `id`, zero-based head `token` index, and the linked course `node` ID. Use the contextual encoder's token indexing.
- `relations` contains directed candidates with unique `id`, mention IDs `src` and `dst`, and optional `phi`. When `phi` is absent, the builder concatenates normalized signed token separation with the optional numeric `syntax` array. An optional `kind` identifies the relation being audited. It does not enter the classifier. For a predicted repair relation, provide `error_type`.

For each head name `entity` or `relation`, provide `<name>_labels` as a Unicode class array, `<name>_W` with one row per class and `<name>_b` with one element per class. Entity input width is the hidden width. Relation input width is twice the hidden width plus the length of the pair features. The softmax classifiers implement Eqs. 3–4. Entity labels must match their linked node types. A triple requires both accepted entities, a relation above threshold and admissible endpoints. A null class outside the ontology represents a negative decision.

The default ontology includes `prerequisite`, `explains`, `demonstrates`, `grounds`, `exhibits` and `repair-suggests`. The build setting `ontology` maps a relation name to two arrays of allowed source and destination types. Evidence nodes have types `resource` or `private_document`. Other types are `concept`, `error`, `task` and `learner`. A repair edge requires `error_type`. Explicit concept tags supply an `explains` edge unless one of the direct explanatory links already exists. Set `tag_edges` to false for a complete edge export.

### Prerequisites and audit

`prerequisites.jsonl` contains directed course candidates with `id`, `src`, `dst`, optional `time` and Boolean `rule`. The candidate direction is the permissible traversal direction. Eq. 5 uses the embeddings, the Jaccard overlap of undirected neighborhoods available at the candidate time, and the rule bonus. Equal-time candidates are scored together before any new edge is admitted. Edge confidence is clipped to [0,1].

`audit.jsonl` contains `task`, candidate `id`, binary `gold` and optional independent binary `ratings`. Use tasks `entity`, `relation`, `alignment` and `prerequisite`. The builder matches IDs against all accepted and rejected candidates. For externally computed audits a supplied binary `pred` is accepted when no local candidate exists. Local inference takes precedence. Audit labels never enter graph construction.

## Versioning, timing and storage

The builder adds newly available units, classifies linked mentions, induces relations and appends effective-dated weight revisions. A frozen run reads initial weights. An updated run uses the latest eligible revision. The resource inventory counts unique source documents per type. The index counts individual units. Snapshot `update_s` measures processing of the new batch, excluding ANN construction, one-time setup and optional database export. `build_s` includes input preparation and database export. The optional `interaction` key groups revisions by local refresh. `local_revision_median_s` measures the median accumulated in-memory weight update time per tagged interaction. Online requests traverse the in-memory version.

The following build settings are adjustable implementation defaults where course-specific coefficients are needed. Use the course calibration for each deployment.

| Setting | Default |
| --- | --- |
| `entity_threshold`, `relation_threshold` | 0.5 each |
| `prerequisite_threshold`, `affinity_mix`, `rule_bonus` | 0.6, 0.5, 0.1 |
| `tag_edges`, `tag_weight` | true, 1.0 |
| `modality_weights` | Equal weights over present modalities |
| `time_weight`, `time_decay` | 0.1, 30 seconds |
| `alignment_threshold` | 0.60 |
| `batch_size` | 32 |

The optional `neo4j` build section accepts `uri`, `graph_id`, `user` and `database`. The latter two default to `neo4j`. Supply the password through `MPKG_NEO4J_PASSWORD`. Use a fresh graph ID for each export. A uniqueness constraint on graph and node ID protects each namespace. Export writes unit-level `MPKGNode` records and directed `COURSE_RELATION` edges with original types and revision histories in a single transaction.
