# evals/answer

Sealed: Bhaskar's 30 fresh questions, written Dec 5 before any answer review. Do not run, retrieve or tune on them until `feature/answer-eval`. No gold. Check: SHA-256 of the 30 questions joined with `\n`.

- File: `fresh_questions.jsonl` (`id`, `question`, `written_at`)
- Expected SHA-256 (UTF-8): `f0cd4186215357eb5126539b35a83c9e3de7698f0cfb9285882e114000cf160d`
- `tests/test_error_analysis.py` checks the count, ids and hash without running anything.
- `src/eval_answers.py` refuses any path under `evals/answer/`.
