# History

Early results, kept for the record. They are **not current**: they predate corpus v1 (100 papers), paragraph chunking and prompts v6 to v8. Current results are in the [README](../README.md#results).

## Iterations (7-question smoke test)

| Iteration | Main change | Answers graded bad (7 questions, one graded run) |
|---|---|---|
| 1 | Cross-encoder reranker, refusal threshold, citation validator, curated papers (`llama3.2:3b`) | not scored on these questions |
| 2 | Section labels, contextual headers, per-paper caps, allowed-ID list (`llama3.2:3b`, prompt v1) | 3 / 7 |
| 3 | Generic LLM client, `gpt-oss-120b`, prompt v2 | 0 / 7 |

Seven questions is a smoke test, not a benchmark. These numbers show progress on the same questions, not general accuracy.

## Graded answers by model and prompt

Each claim in the 7 answers was graded by an LLM (Claude) against the passages the model saw, and each answer rated good, ok or bad. For `gpt-oss-120b` with v2 I checked all 7 grades and agreed; the rest were spot-checked (5 grades, agreed). These grades are from the earlier 23-paper library.

| Model | Prompt | Good | Ok | Bad |
|---|---|---|---|---|
| `llama3.2:3b` | v1 | 0 | 4 | 3 |
| `llama3.2:3b` | v2 | 0 | 2 | 5 |
| `gpt-oss-120b` | v1 | 3 | 4 | 0 |
| `gpt-oss-120b` | v2 | 3 | 4 | 0 |

- Retrieval was identical across all four, one graded run each.
- With v1, `gpt-oss-120b` first passed 4 of 9 on the auto-check because it wrote `【id】` instead of `[id]`; the validator now normalises that.
- Prompts v3 to v5 stayed opt-in: v3 and v4 read more easily but combined numbers from passages (v4: 3 good, 3 ok, 1 bad); v5 marked second-hand evidence but still presented one narrative review as a finding.

Saved answers from these runs: [evals/archive/](../evals/archive/README.md).
