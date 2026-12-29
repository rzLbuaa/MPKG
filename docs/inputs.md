# External inputs

The experiment reads UTF-8 JSON Lines and CSV. Each JSONL line is an object. All identifiers are case-sensitive strings. Use one numerical time base in seconds throughout the study. Use de-identified learner codes, stable source locations and a trusted mapping of course roles. Keep credentials and all data outside the checkout.

## Input directory

| File | Purpose |
| --- | --- |
| `concepts.jsonl` and `units.jsonl` or `sources.jsonl` | Concepts plus segmented evidence or source records |
| `edges.jsonl`, `errors.jsonl`, `nodes.jsonl` | Typed links, error vocabulary and auxiliary graph nodes |
| `model.npz`, `mentions.jsonl`, `prerequisites.jsonl` | Projection and extraction parameters and candidate records when inferring graph links |
| `audit.jsonl` | Instructor decisions on entity, relation, alignment and prerequisite candidates |
| `snapshots.jsonl`, `revisions.jsonl` | Chronological cutoffs and link-weight changes. Revisions can also be nested under edges |
| `events.jsonl` | Prior activity, practice outcomes and learner state |
| `queries.jsonl` | Questions, source relevance judgments, family identifiers and times |
| `debug.jsonl` or `submissions.jsonl` | Held-out cases or the submission stream used for chain selection |
| `repairs.jsonl` | Method-specific repair source code for recorded replay |
| `tests.jsonl` | Local input/output test suites for Docker grading |
| `classroom.csv` | One row per student, including prior achievement and semester outcomes |

[Graph construction](build.md) defines the resource and audit fields. [Retrieval](retrieval.md) defines the learner events. [Evaluation](evaluation.md) defines classroom inputs and all annotation files. An experiment without an audit, update history or class records cannot estimate the corresponding comparison. The coverage block in the summary identifies these inputs. For a full paper run include all four audit tasks, logged revisions, four snapshot times, histories and classroom records. Final review files belong in the run directory.

## Retrieval and course QA

Required fields in `queries.jsonl` are `id`, `time`, `text`, `family` and `relevant`.

| Field | Definition |
| --- | --- |
| `family` | Assignment-release paraphrase group. Give a standalone query its own family |
| `relevant` | Array of relevant unit IDs. Different representations of one source location share one retrieval hit |
| `learner`, `roles` | Learner code and authorized role array. Omitted history uses neutral components |
| `week`, `split` | Optional course week in 3–12 and an existing label from `dev`, `validation`, `test` checked against the chronological partition |
| `vector` | Optional vector already projected into the common space for duplicate checks and offline ranking |
| `qa`, `stratum` | Boolean membership in the fixed test QA subset or the stratum used for sampling |
| `constraints`, `error_type` | Assignment instructions and the error label used to admit repair paths |
| `allow_code`, `blocked_patterns` | Boolean allowing code syntax and an array of instructor-defined Python regular expressions for content that must be suppressed |
| `insufficient` | Optional localized response to use when no admissible claim remains |

The splitter sorts by time and ID, retains the earliest representative at cosine similarity ≥ 0.92 and checks that assignment families stay inside one partition. The paper sizes are 748, 250 and 250 after filtering. A conflicting family or split size raises an error before retrieval. The QA subset comprises the 120 marked test questions or a seeded proportional sample using largest-remainder allocation by stratum. Without stratum labels the test set constitutes a single stratum. Relevance judgments and split indicators are excluded from model prompts.

The ranking experiment evaluates all test queries over five seeded index builds. The generation experiment uses the initial build and a common decoding seed. Timed QA, validation and snapshot requests re-encode the question at admission. The separately cached offline vectors are for split checks and ranking metrics.

The four sensitivity groups perturb one coefficient by ±0.10 before renormalization, vary alignment over 0.55, 0.60, 0.65, vary the number of anchors over 3, 5, 7 and vary the graph radius over 1, 2, 3. The evidence-budget sweep uses 4, 6, 8, 10, 12 with four connectors. The default point is shared by the sweeps. The 34 evaluated conditions consist of nine main configurations, four component changes, three fixed-ranking comparisons, fourteen sensitivity alternatives and four alternative evidence budgets. A separate single-call deployment condition contributes cost measurements only.

## Debugging

Each case has `id`, `time`, `task`, `learner`, `text` (task statement), `code` (initial submission) and `trace` (diagnostic text). Include `error_type`, `roles`, `constraints` and disclosure fields where applicable. For the case composition panel, `error_group` can distinguish syntax, logic, runtime and boundary errors while `error_type` selects the exact repair path. The panel uses `error_type` if no group is supplied. The held-out file takes precedence when both case files exist.

- For `debug.jsonl`, use one initially failing program per chain. An optional `chain` identifies repeated submissions. Explicit task membership is checked when `protocol.heldout_tasks` is populated.
- For `submissions.jsonl`, also supply `chain` and Boolean `correct`. List held-out task IDs in `protocol.heldout_tasks`. The first failing submission by time in each task–learner–chain group becomes eligible. Sampling is proportional by `stratum` or task. Set `protocol.debug_size` to the controlled case count.
- In recorded mode, `repairs.jsonl` contains `id` (case ID), `method`, `attempt` (1 or 2) and `code`. Methods are `interpreter`, `llm`, `trace`, `structured` and `full`. Supply the second program after each unsuccessful first attempt. The grader determines pass status on every run. A saved pass flag is never a grading input.
- For Docker, each `tests.jsonl` row contains `task` and a nonempty `tests` array. Each test has strings `stdin`, `stdout` and optional public `feedback`. The comparator strips trailing whitespace. Use the course grader for function-level tests or a different comparison policy.

In recorded mode, outcomes measure the archived revisions associated with each method. Freshly generated hints supply the blind usefulness evaluation. In model mode a separate repair call uses the current hint and diagnostic to revise the program. A failed first revision produces a fresh diagnostic and another hint. Both modes stop immediately on a passing repair.
