# Chunking comparison: corpus v1

Paper-level retrieval, default knobs, no LLM. `baseline` = 800/150-character chunks (the default alias); `paraN` = paragraph chunks capped at N MiniLM tokens, header included (`src/chunking.py`). Metrics are reranked-stage means over questions with gold; tokens count the contextual header. Rerun: `python -m src.eval_chunks` (see its docstring).

Scorable questions: tuning 60, v1 6, v2 26 (R11–R50: 20).

| chunks | count | mean tok | max tok | ingest s | peak RAM MB | tuning r@5 | tuning r@10 | tuning r@20 | tuning MRR | tuning nDCG@10 | tuning final recall | refused | v1 r@5 / MRR | v2 r@5 / MRR | v2 R11–R50 r@5 / MRR | v2 final recall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 6,227 | 219.3 | 551 | 998 (2026-11-29 log) | 1908 (2026-11-29 log, footprint) | 0.833 | 0.900 | 0.900 | 0.667 | 0.723 | 0.683 | 6 | 0.412 / 0.889 | 0.431 / 0.698 | 0.437 / 0.641 | 0.182 |
| para200 | 6,850 | 192.6 | 450 | 1109 | 1108.1 | 0.883 | 0.917 | 0.917 | 0.656 | 0.721 | 0.717 | 7 | 0.402 / 0.806 | 0.461 / 0.630 | 0.479 / 0.578 | 0.170 |
| para250 | 5,430 | 230.8 | 450 | 1036 | 1143.4 | 0.817 | 0.883 | 0.883 | 0.605 | 0.673 | 0.683 | 7 | 0.436 / 0.694 | 0.450 / 0.546 | 0.455 / 0.502 | 0.180 |
| para350 | 4,037 | 290.3 | 450 | 1031 | 1155.9 | 0.867 | 0.917 | 0.917 | 0.651 | 0.716 | 0.667 | 8 | 0.347 / 0.639 | 0.460 / 0.593 | 0.494 / 0.579 | 0.160 |
| para450 | 3,350 | 337.7 | 450 | 1049 | 1185.2 | 0.867 | 0.917 | 0.917 | 0.629 | 0.699 | 0.650 | 9 | 0.323 / 0.688 | 0.446 / 0.646 | 0.483 / 0.634 | 0.181 |

**Winner (recall@5 + MRR on the 60 tuning questions; v2 has 26 scorable (< 35): reported, not counted): para200.**
Flagged (beats baseline on the 60, trails it on v2 by ≥ 0.1 recall@5 + MRR): none.

## heldout_v2 (20 questions, run once)

| chunks | n | r@5 | r@10 | MRR | nDCG@10 | final recall | refused |
|---|---|---|---|---|---|---|---|
| baseline | 20 | 0.700 | 0.900 | 0.493 | 0.590 | 0.550 | 3 |
| para200 | 20 | 0.750 | 0.850 | 0.563 | 0.631 | 0.550 | 3 |
