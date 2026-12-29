# Runtime and service contracts

## Private services

Use the same authorized model, tokenizer and hardware for all benchmark configurations. The client reads base URLs and optional bearer tokens from the process environment. It does not follow redirects, use ambient proxy settings or access public search services. A base URL includes any API prefix such as `/v1`. The client appends the route shown below. Keep endpoint secrets out of TOML files and command history.

| Variable | Purpose |
| --- | --- |
| `MPKG_LM_URL`, `MPKG_LM_KEY` | Instruction-tuned 14B response and verification service |
| `MPKG_ENCODER_URL`, `MPKG_ENCODER_KEY` | Text and code embeddings, optional contextual token states |
| `MPKG_TOKENIZER` | Absolute path of the local Hugging Face `tokenizer.json` for the response model |
| `MPKG_JUDGE_URL`, `MPKG_JUDGE_KEY` | Grading service if `debug.judge = "http"` |
| `MPKG_NEO4J_PASSWORD` | Database password if the optional graph export is enabled |

| POST route | Request | Response |
| --- | --- | --- |
| `/embeddings` | `model` and `input` array of strings | `data` array with zero-based `index` and numeric `embedding` on every row |
| `/contextual` | `input` string | `states`, one hidden vector per token in the mention index space |
| `/completions` | `model`, single `prompt` array of integer token IDs, `seed`, `temperature`, `top_p`, `max_tokens` | `choices[0].text` containing the JSON response. If present, `usage.prompt_tokens` must match the sent length |
| `/grade` | `task` and `code` strings | Boolean `passed` and a learner-visible `trace` string |

The encoder is expected to return 768-dimensional common-space vectors unless a corresponding projection matrix is supplied. When `text_W` and `text_b` are present, both text evidence and freshly encoded queries use the text projection. The embedding service must also encode new questions from the planner and program diagnostics. Precomputed source vectors alone cannot supply these embeddings.

## Model interface

In the private configuration set `model.model` to the served identifier and `model.encoders` to the names of the text and code encoders. `model.prefix` and `model.suffix` hold the deployed instruction delimiters, including any required start token. The client encodes these strings once per request without implicit special tokens. The server must accept the token IDs verbatim with normal causal attention. Disable automatic chat formatting, prefix insertion and truncation on this route.

The selected evidence and learner state precede the path slot. The control replaces each path token with one neutral token while retaining the prefix, suffix, positions and overall length. If a space encodes to multiple tokens, set `model.neutral_token_id` to an ordinary one-token filler from the same vocabulary. The verifier always receives the original paths. The draft and verification prompts are in [tutor.py](../mpkg/tutor.py).

Each response must contain one JSON object. For services supporting JSON-constrained decoding, set `model.json_mode = true` to request a JSON object. The default uses plain completions. The planner emits one or two search questions. The checker emits the covered constraints and its next query or STOP. The tutor emits atomic claims with evidence IDs. Verification emits a decision per zero-based claim index with support status, source IDs, action, disclosure flag and any narrowed wording. Unsupported claims, invalid references and ambiguous support decisions are withheld. The suppression control bypasses support filtering while retaining disclosure rules. The local rules check configured patterns, common contact identifiers and restricted code forms. Assignment-specific policies belong in the external records.

Timing starts at online request admission and ends after the final release checks. The token counter includes every prompt on every call, including repeated evidence. Prompt lengths and elapsed times are measured for the configured deployment. Indexed materials and model identifiers remain fixed within a run. ANN construction, batch graph updates, grader time and offline review are outside the online request timer. One graph query denotes a batched operation on the local adjacency structure. The optional Neo4j export is timed separately.

## Grading

`debug.judge = "docker"` starts an isolated Linux container for each input/output test. The configured image must already be available locally and include Python 3.11. The process has a read-only root, non-root user, temporary workspace, disabled networking and bounded resources. Expected answers stay in the parent process. Use a dedicated execution host approved for the submitted code. The benchmark never executes learner submissions directly in the experiment process.

`debug.judge = "http"` delegates each complete submission to the institution's grading service. The service owns the test suites and execution isolation. Return only diagnostics that may be disclosed to the learner. Transport and infrastructure failures stop a run instead of counting as failed repairs.

In `debug.repair = "model"` mode, `model.repair_model` optionally selects a separate served repair model compatible with the same tokenizer. The default uses the response model. The repair process has no access to hidden test expectations. Policy, prompt and seed are common across all five tutoring conditions.

## Long runs

The packaged configuration uses the fixed paper weights for held-out evaluation. `tune` assesses every simplex point on the validation set only. It shuffles configuration order within query, measures each complete request and commits each completed trial to a local SQLite database. Identical reviewer items for the same question share a blind ID. Distinct trials retain separate retrieval scores and measured latencies. The objective combines mean Recall@10, pooled CPF, mean fit rescaled to [0,1] and the excess median latency relative to the fixed default. Ties favor lower latency and then lexicographically smaller weights.

For an independent validation-only run use `python -m mpkg tune --data /srv/course/input --out /srv/course/runs/validation`. For an existing fixed-weight deployment, setting `tuning.enabled = false` omits the grid from `all`. Explicit `tune` still runs the grid. Scoring requires no endpoint calls.

Use one process per output directory. The graph, filtered questions, per-query ranking runs, QA groups and debugging cases are checkpointed. Retrying the original command skips committed work. Avoid changing models behind service aliases during a run. Keep the output area on institution-controlled storage. Cached text, responses, annotations and the private blind key are research records.
