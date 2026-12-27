# Search changes vs wrong refusals (Dec 22, 2026, corpus v1)

A test only: no setting changed, 0 LLM calls (rewrites came from an existing cache).

## Question

Can a search change answer more of 19 known wrong refusals without letting uncovered questions through? The 19 are
9 sealed questions (already seen: 5 near misses, 4 wording mismatches, see [coverage_results.md](coverage_results.md))
and 10 wrong refusals from the [error analysis](../../docs/error_analysis.md).

## Pass rules, set before the test

- RF set refused ≥ 27/30 and uncovered questions refused ≥ 17/24 (today's numbers).
- Tuning recall@5 ≥ 0.883 and final recall ≥ 0.717 (today's numbers).
- Fits in 3 GB, and adds about 1 s or less per question.

The cutoff for each variant is the lowest one on a fixed grid (0.9 to 0.001) that meets the first two rules. It is
chosen on the tuning, RF and uncovered sets only, not on the 19. When no cutoff meets them, the table shows the
lowest cutoff that still keeps the refusals (27/30 and 17/24), to show what fails.

## Variants and results

- **A**: score the passages against the original question and a reworded one (cached LLM rewrites); keep the higher score.
- **B**: a wording clean-up without a model: drop filler words, add research terms for gym words; keep the higher score.
- **Other rerankers** in place of today's MiniLM-L-6: MiniLM-L-12, jina turbo, bge-reranker-base.

| Variant | Cutoff | RF refused | Uncovered refused | Recall@5 | Final recall | Gained of 19 | Passes |
|---|---|---|---|---|---|---|---|
| today (MiniLM-L-6) | 0.1 | 27/30 | 17/24 | 0.883 | 0.717 | 0 | (baseline) |
| A: reworded question | 0.1 | **23/30** | **4/24** | **0.867** | 0.800 | 19 | no |
| B: wording clean-up | 0.5 | 29/30 | 17/24 | 0.900 | **0.667** | 8 | no |
| MiniLM-L-12 | 0.15 | 28/30 | 17/24 | 0.900 | **0.700** | 2 | no |
| jina turbo | 0.3 | 29/30 | 17/24 | **0.867** | 0.750 | 6 | no |
| bge-reranker-base | 0.6 | 27/30 | 17/24 | **0.867** | **0.517** | 6 | no |

Bold marks the rules each row fails. A meets the refusal rules at no cutoff. jina's recall@5 is 0.867 at every cutoff,
because recall@5 doesn't depend on the cutoff. bge also fails the time rule (about 3.0 s of reranking per question,
against 0.4 s today). Every variant fits in 3 GB (peak 1.5–2.0 GB for the whole eval process).

## Result

Nothing passed, so search is unchanged.

## Also found

- **Full swaps lose answers.** Of the 27 error-analysis questions answered today, jina at 0.3 refuses 6 and B at
  0.5 refuses 4.
- **B as a second try only.** Run B only when today's search refuses (cutoff 0.1 first, then B at 0.7). That meets
  every search rule (RF 27/30, uncovered 17/24, recall@5 0.883, final 0.717), keeps all 27 answered questions and
  gains 6 (F06, F18, F22, R16, R20, R50). But only 2 of those 6 passages partly answer the question: F06 (leg rep
  ranges, through a table) and R20 (women and "bulky"). The other 4 are word confusions (F18 "midback", F22
  "isolation"), a wrong meaning (R16, range of motion as flexibility) or a stated gap (R50). 1 of the 11 sealed
  questions on missing topics also gets through. Not built: it is the first thing to retest with a bigger library
  (corpus v2).

## Limits

- The 19 were already seen, so this is tuning, not a score.
- One reader looked only at the top one or two passages per gained question; the "partly" readings are that
  reader's view, not confirmed by hand.
- The scripts and raw rows are not in the repo, because they hold paper text.
