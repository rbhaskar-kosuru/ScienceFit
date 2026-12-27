# Models

Which model does which job, and how each one scored on fixed labelled sets. Each `python -m src.model_bench` run adds one row.

| Role | Model | Where |
|---|---|---|
| Answers | `openai/gpt-oss-120b` (Groq), prompt v9 | `LLM_MODEL`, `LLM_PROMPT_VERSION` |
| Claim check | `openai/gpt-oss-20b` (Groq) | `CLAIM_CHECK_MODEL` ([claim check](configuration.md)) |
| Judge (offline evals only) | `qwen/qwen3.8-27b` (Groq, preview model), prompt j3 | `JUDGE_MODEL`, `JUDGE_PROMPT_VERSION` ([answer eval](answer-eval.md)) |

## Bench

Sets are small and already seen: they compare models, they don't measure accuracy.

- **checker**: the v8 baseline answers with claim-check annotations (PR #35): 7 problem sentences in 4 answers, plus answers labelled fine. An LLM marked the 7 problem sentences; they were never confirmed by hand. A catch is a problem sentence removed. A false alarm is any sentence removed from an answer labelled fine (PR #35 reported its reading of those removals as "clear false removals": 0 for gpt-oss-20b, 2 for qwen; that was a reading, not a count).
- **judge**: the stored inputs of the judge's locked half (13 answers, already scored once). A catch is a labelled error type failed. A false alarm is a type failed that the label doesn't name.

Latency and tokens are per call, measured when the reply was cached (a rerun costs nothing). Groq limits come from the `x-ratelimit-*` headers (requests/day, tokens/min). The cost estimate is 1,000 calls at the median tokens per call, at Groq's published paid prices (console.groq.com/docs/models, read 2026-12-11; the page shows no date). The free tier costs $0.

qwen as checker: quote the Dec 11 row below (4 of 7 caught, 19 false alarms, 2 errors, p90 about 12 s, over the 10 s live timeout). The Dec 10 numbers in [configuration.md](configuration.md#claim-check) (2 of 7) come from a first run with other request settings. gpt-oss-20b stays the checker.

| Date | Role | Model | Set | Catches | Misses | False alarms | Latency p50 / p90 / max (ms) | Tokens in / out per call (median) | Calls | Errors | Timeouts | Groq limits (req/day, tokens/min) | Est. $ per 1,000 answers | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-11 | judge | `qwen/qwen3.8-27b` | locked half, 13 answers (seen) | 1 | 6 | 10 | 829 / 1574 / 2152 | 1201 / 106 | 0 new, 13 measured | 0 | 0 | 1000, 8000 | $1.38 ($0 free tier) | Groq preview model |
| 2026-12-11 | checker | `openai/gpt-oss-20b` | claim-check annotations, 22 answers (seen) | 1 | 6 | 7 | 638 / 1223 / 1859 | 1280 / 276 | 0 new, 22 measured | 0 | 0 | not seen (all cached) | $0.32 ($0 free tier) |  |
| 2026-12-11 | checker | `qwen/qwen3.8-27b` | claim-check annotations, 22 answers (seen) | 4 | 3 | 19 | 3219 / 11728 / 12776 | 1216 / 964 | 19 new, 20 measured | 2 | 0 | 1000, 8000 | $4.83 ($0 free tier) | Groq preview model; new calls (PR #35's cached replies didn't match), slow (p90 ~12 s, over the 10 s production timeout) |
| 2026-12-11 | judge | `openai/gpt-oss-120b` | locked half, 13 answers (seen) | 2 | 5 | 8 | 1790 / 2537 / 2561 | 1237 / 675 | 13 new, 13 measured | 0 | 0 | 1000, 8000 | $0.89 ($0 free tier) | reference only: it writes the answers |
<!-- bench rows end -->

The Groq limits in the table were measured on Dec 11; since Dec 14, 2026 the free plan allows 100 requests a day and 10 a minute per model.

## How to add a model

1. List Groq's models first (key in the header, print model ids only): `GET {LLM_BASE_URL}/models`.
2. If the model needs provider-only fields, add them to `MODEL_PARAMS` in `src/eval_claim_check.py` (checker). Add its paid price to `PRICES` in `src/model_bench.py`, with the source page and date.
3. Run `python -m src.model_bench --role checker --model <name>` and/or `--role judge --model <name>` (local Qdrant not needed; the judge needs `python -m src.eval_judge locked` to have run). One row is added here.
4. A daily 429 stops that model's run, and it is never retried. Errors keep the type and HTTP status only.
