# Evaluation and blind scoring

All review files stay in the local run directory. Section numbers and table numbers refer to the MPKG-EDU paper. Use UTF-8, one JSON object per line for JSONL files, and a header row for CSV.

## Offline review

1. The QA and debugging stages export randomized `blind/qa.jsonl` and `blind/debug.jsonl`. The `blind` stage can recreate the packs from completed responses. Only distribute the packs to authorized reviewers. The private `blind_key.jsonl` maps opaque identifiers to tasks, systems and items. Reusing the same run preserves those identifiers. Changes to reviewed content invalidate the mapping.
2. Collect independent ratings in `ratings.jsonl`. Each row identifies one reviewer and one response. The default panel has three reviewers. Set the panel size using `evaluation.raters` before starting a run. Use pseudonymous reviewer codes.
3. Run `summarize` to obtain `pending.jsonl`. It lists missing independent scores, unresolved dimensions with a range greater than one point, and missing step counts. An item can require both adjudication and step counts.
4. Record consensus decisions in `adjudication.jsonl`, using at most one row per `blind_id`. Re-run `summarize` after review. The same command also reads optional failure codes and validation ratings. No generation calls are made during scoring.

| File | Required fields per row | Scoring unit |
| --- | --- | --- |
| `ratings.jsonl`, QA | `blind_id`, `rater`, `correctness`, `groundedness`, `fit`, `coherence` | One answer per question, condition and reviewer |
| `ratings.jsonl`, debugging | `blind_id`, `rater`, `usefulness` | The initial hint, before the outcome of the repair is known |
| `adjudication.jsonl` | `blind_id`, each disputed dimension, and QA step counts `supported` and `inspected` when applicable | One consensus record per response |
| `failures.jsonl` | `blind_id`, `code` | One distinct failure category per record |
| `validation/ratings.jsonl` | `blind_id`, `fit`, `supported`, `inspected` | Final assessment of a unique validation item from `validation/blind.jsonl` |

Give each independent or adjudicated dimension an integer from 1 through 5. A reviewer sees the question, learner context when present, answer, and the available units and paths. In the three mechanism comparisons, the additional `references` field supplies a common reference bank for the paired conditions. Resolve short citation identifiers against the individual response's `units` and `paths`. The solution and grader outputs for debugging remain outside the pack.

### Rating anchors

| Dimension | 1 | 3 | 5 |
| --- | --- | --- | --- |
| Correctness | Substantive factual error or an ineffective repair | Mostly correct with a missing condition | Complete and consistent with the requested concept or observed behavior |
| Groundedness | Unsupported major claims | Some claims have weak links to the cited material | Every major claim follows from the evidence or path |
| Pedagogical fit | Mismatched difficulty or excessive solution disclosure | Useful with limited adaptation to the learner | Appropriate scaffolding for the current misconception and attempt |
| Coherence | Disorganized or contradictory explanation | Understandable with gaps | Consistent, well-ordered reasoning |
| Hint usefulness | No actionable guidance | Suggests a plausible direction | Identifies a concrete next diagnostic or revision step |

Use 2 and 4 for intermediate judgments. `fit` represents pedagogical fit. For each dimension, average the independent scores when their range is at most one. Otherwise supply the adjudicated score. Reliability uses the original ratings. The implementation computes ordinal Krippendorff’s α by dimension and pools question–system–dimension items for the overall QA coefficient. A panel with no score variation has undefined α.

For concept-path fidelity (CPF), inspect each explanation step against the intended course path and the cited material. A step counts toward `supported` only if both support it. Record integer counts with `0 ≤ supported ≤ inspected`. A shared step annotation can also be included in `ratings.jsonl`. If the counts disagree, the adjudication record resolves them. CPF pools supported steps over all inspected steps. An empty denominator yields a missing value. QA means use one score per question. The report withholds means for incompletely scored conditions and tracks their coverage.

Post-hoc failure codes are `missing_evidence`, `wrong_concept`, `insufficient_specificity`, `general_explanation` and `state_mismatch`. Multiple distinct codes are allowed per item. The summary reports counts by task.

## Classroom input

Put `classroom.csv` in the input directory before initializing the run. Each row represents one student. Enter the course's official composite grade and aggregate platform activity over the study term.

| Column | Meaning |
| --- | --- |
| `id` | Unique de-identified study code |
| `group` | `access` or `comparison` |
| `entrance`, `grade` | Entrance achievement and final course grade in points |
| `clicks`, `hours` | Multimodal resource clicks and effective online study hours |
| `clarity`, `difficulty`, `support`, `interest` | Four separate five-point responses. Preserve the original direction of perceived difficulty. |
| `graph_visits`, `assistant_calls` | Course-graph navigation and tutor requests |

Leave unobserved cells blank. Enter zero only for recorded zero counts. Analysis uses the available observations per item and reports both group sizes. Each outcome compares the access group with the comparison group. Entrance scores use the pooled-variance two-sample t test. Semester outcomes use Welch tests. The two Holm families include the seven shared measures and all nine semester measures, respectively. An adjustment requires data for every member of its family. Group summaries remain available for interface measures recorded in just one section.

Hedges’ g uses the pooled sample SD, ν = n₁ + n₂ − 2 and correction 1 − 3/(4ν − 1). Its 95% interval uses 1.96 × √(1/n₁ + 1/n₂ + g²/(2ν)). Scores with no within-group variation have no standardized effect estimate.

## Report fields

| Key in `summary.json` | Calculation |
| --- | --- |
| `audit` | Binary confusion counts, precision, recall and F1 by construction task. Fleiss’ κ uses equal-sized panels of independent nominal labels. |
| `retrieval.methods` | Recall@10 and binary nDCG@10 over distinct source locations. MRR uses the complete ranking. Empty reference sets score zero. Reported SD is the sample SD across run means. |
| `retrieval.tests` | First average over initializations within each query. Pair by query across methods, then compute full minus baseline, pointwise t intervals and two-sided paired tests. Holm adjustment requires all nine tests across KT-Graph Tutor and both agentic variants. |
| `cost` | Mean calls, prompt tokens, searches, graph operations and stage times. End-to-end latency uses the median. `deploy` is the single-call service configuration. |
| `ratings`, `qa_differences` | Independent agreement, adjudicated ratings, CPF and full-minus-comparator differences for matched question sets |
| `mechanisms`, `sensitivity` | Post-ranking controls and separate sweeps over weights, alignment, anchors, hops and unit budget. Ranges include the default. |
| `debug` | First-attempt, additional and cumulative pass counts. A successful first repair ends the case. Paired differences use cases and percentage points. Error categories count each case once. |
| `graph`, `snapshots`, `classroom`, `failures` | Construction, chronological performance, section contrasts and blinded failure coding |
| `validation` | Validation grid coverage, pending annotations and the Eq. (11) optimum once all trials and ratings are complete |

For zero-variance paired differences the t statistic is undefined. The code reports the limiting two-sided probability, 1 for identical scores and 0 for a constant nonzero difference. Confidence intervals collapse to the observed difference. For a single run, sample SD is undefined. Undefined values are JSON null.

With `evaluation.plots` enabled, `figures/` contains vector PDFs for the empirical panels of Figures 3–9 and 11 as their inputs become available. The figure list in the current summary records generated panels. Figures 1, 2 and 10 are conceptual diagrams.
