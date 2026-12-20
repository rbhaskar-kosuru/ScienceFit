# Archived smoke-eval answers

These are saved answers from earlier runs of `evals/run_smoke.py`. They hold answers only, with no paper excerpts, and are kept for the record. They are not current results.

**PASS / FAIL here is the old auto-check, not a grade.** PASS means the answer cited an expected paper (or refused when it had to). It does not mean the answer is correct. Graded results are in [docs/history.md → Iterations](../../docs/history.md#iterations-7-question-smoke-test).

| File | Saved | Iteration | Model | Prompt | What it records |
|---|---|---|---|---|---|
| `baseline.txt` | 2026-10-30 (`3b1797d`) | 1 | `llama3.2:3b` | original (later named v1) | Answers from before section labels, logit ranking, the per-paper cap and temperature 0. The header has the Oct 28 manual review: 2/7 fully correct. |
| `after2.txt` | 2026-10-30 (`8657dcc`) | 2 | `llama3.2:3b` | original (later named v1) | A run saved with the allowed-ID list and case-insensitive citation IDs. |
| `after3.txt` | 2026-10-30 (`8657dcc`) | 2 | `llama3.2:3b` | original (later named v1) | A second run saved with the same commit. Every answer is PASS under the old, too-lenient auto-check; that is not a correctness result. |
| `a_3b_v1.txt` | 2026-11-24 (`84731fb`) | 3 | `llama3.2:3b` | v1 | Run A of the generic LLM client: auto-check 8/9. The index is from before the section-label fix. |
| `a_gptoss_v1.txt` | 2026-11-24 (`84731fb`) | 3 | `openai/gpt-oss-120b` | v1 | Run A, same index: auto-check 4/9. The FAILs come from `【id】` brackets in place of `[id]`. The validator normalises these now, and the same answers re-checked pass 9/9. |

The records don't say what changed between `after2.txt` and `after3.txt` beyond their shared commit.
