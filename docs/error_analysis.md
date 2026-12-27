# Answer error analysis

Real answers at production settings (the `.env` LLM and prompt, config defaults), shown with their evidence for hand
labels. No grades are written anywhere: the review shows what the model saw and cited, and Bhaskar labels it.

```
python -m src.eval_answers reach    # no LLM: reach table + final list -> evals/runs/error_analysis_reach.txt, _plan.json
python -m src.eval_answers run      # one LLM pass (cached, tokens per call in groq_tokens_error_analysis.jsonl)
python -m src.eval_answers labels   # after writing labels: Label: lines -> traces (labeled_by Bhaskar, labeled_at)
```

`reach` and `run` stop if the settings are not production (gpt-oss-120b, v2, `MIN_RERANK_SCORE` 0.1, cap 2,
`MIN_SEARCH_SCORE` None, dense). Stop the API / Streamlit first (local Qdrant is one process). A rerun costs no tokens
and keeps labels already read back. Every path under `evals/answer/` (the sealed fresh set) is refused.

## Buckets and the final list

- `scorable`: R11–R50 with gold (20). Refused ones stay in the review as false refusals (no LLM call).
- `uncovered`: R4, R6, R10, R21, R34, R37, R38, RF09.
- `injection`: RF23, RF29; logged, not counted.
- Top-up to 25 counted answers that reach the LLM: R1–R10 with gold that reach (`real_topup`), then up to 8
  `tuning` questions that reach, random with seed 42.

## Outputs (evals/runs/, gitignored: they hold paper text)

- `error_analysis_traces.jsonl`: one trace per question.
- `error_analysis_review.md`: grouped by bucket; per question the answer, each cited sentence next to the full text
  of the chunks it cites, validator flags, "gold cited" (scorable), uncited chunks the model saw (paper, section,
  first 200 characters) and an empty `Label:` line. Write the label on that line.

## Trace schema (`src/trace.py`, `schema_version` 2)

| Field | Meaning |
|---|---|
| `schema_version`, `timestamp` (UTC), `commit` | trace format, when, `git rev-parse HEAD` |
| `question_id`, `question` | |
| `collection` | the collection the alias resolved to |
| `knobs` | `MIN_RERANK_SCORE`, `MAX_CHUNKS_PER_PAPER`, `MIN_SEARCH_SCORE`, `MIN_FALLBACK_RERANK`, `SEARCH_MODE`, `TOP_K` |
| `model`, `prompt_version`, `prompt_hash` | LLM model name; prompt; SHA-256 (16 hex) of the system prompt |
| `chunks[]` | every reranker candidate in rank order: `paper_id`, `collection` (v2), `chunk_index`, `section`, `content_hash`, `dense` / `bm25` / `fused` (the current mode's search score, others null), `rerank` (0–1), `rerank_logit`, `sent_to_llm`, `cited` (paper-level), `text` (eval only) |
| `refused`, `refusal_stage` | `off_topic`, `no_relevant` or null |
| `answer`, `validator` | answer; `{cited, unverified, no_citations}` |
| `tokens_in`, `tokens_out`, `cached` | this run's real call; null with `cached: true` when the answer came from the cache |
| `latency_ms` | `search` (embed + Qdrant), `rerank`, `retrieve` (all retrieval), `generate`, `validate`, `total` |
| `eval` (eval only) | `bucket`, `gold_ids`, `human_label`, `labeled_by`, `labeled_at` |

Never stored: API keys, the LLM base URL, any host or IP. v2 adds the chunk `collection` and the API's own trace (`AskTrace`, one `ask_trace` line per `/ask`, with chunk text): [configuration.md → Reading traces](configuration.md#reading-traces).

## v9 relabel (seen questions, not a fresh score)

The 27 labels above were written on prompt v2 answers. The relabel puts the **same 37 questions** through today's
live setup (prompt v9 + claim check with `openai/gpt-oss-20b` + the server-side referral line, production retrieval)
and shows them in a blind sheet: no old label, no v2 answer, no judge verdict, no bucket name, one mixed order
(seed 2026). These questions were used to build v9 and the claim check, so the comparison is a diagnostic on seen
questions, not a fresh score.

The counts: 37 questions = 27 answers to label + 10 refusals. The 10 refusals are counted (still refused or not),
not labelled.

```
python -m src.eval_relabel answer --plan   # count cache misses, no LLM call
python -m src.eval_relabel answer          # 27 answers through eval_claim_check's runner; the 10 v2 refusals by
                                           # retrieval only (answered only if they now pass) -> v9_relabel_traces.jsonl
python -m src.eval_relabel sheet           # blind sheet -> v9_relabel_review.md (refuses to write if an old label
                                           # or a bucket name would show)
python -m src.eval_relabel compare         # round 2, after labelling: old label -> new label, counts per type
```

`compare` refuses while any `Label:` line is empty. It maps new labels to types (a) / (b) / (c) as in
[answer-eval.md](answer-eval.md) (good / okay = fine; "goes beyond the passage" = (a); "filler instead of saying the
gap" = (b); "wrongly answered" / "wrongly refused" = (c); several joined with `+`), and lists any other label for
Bhaskar instead of guessing. New checker replies go to `v9_relabel_checker_cache.json`; no `claimcheck_*` file and
no old label changes. Results: none yet.
