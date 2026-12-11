# Corpus v2: topics missing from the library

From the `fix/coverage` diagnosis (Dec 11): refused questions that no paper among the 100 covers, judged from the
titles and the top papers' abstracts. Topics only. Seen sets: the sealed 30 (used once in `feature/answer-eval`)
and 3b's 10 false refusals; the rule and the per-question table are in
[`evals/retrieval/coverage_results.md`](../evals/retrieval/coverage_results.md).

None of 3b's 10 false refusals is here: each has a gold paper in the library (they are wording mismatches or near
misses). 11 of the 26 refused sealed questions are; 6 more were off-topic and are correct refusals.

## Missing, in scope (`CURATE_SCOPE`)

| Topic | Questions | Curate query idea |
|---|---|---|
| Exercise choice for one muscle or region (deltoid heads in overhead press, chest regions in push-ups, trapezius in lateral raises) | 3 | `regional hypertrophy exercise selection`, `muscle activation exercise variation` |
| Deadlift variations (Romanian vs stiff-leg) | 1 | `deadlift variation muscle activation` |
| Bodyweight training for calves and other small muscles | 1 | `bodyweight calisthenics hypertrophy`, `calf training` |
| Detraining: muscle and strength loss after stopping | 1 | `detraining muscle mass strength` |
| Posture and pelvic tilt | 2 | `resistance training posture` (check the scope gate first: much of it is clinical) |
| Diet quality (sugar, carbohydrate type) during training | 1 | `carbohydrate intake resistance training body composition` |

## Thin, not missing

Covered by the library, but only inside broader papers, so questions score low (near misses):

- Single-joint (isolation) vs multi-joint exercises for hypertrophy (3 questions).

## Missing, and should stay refused

- Exercise for low back pain: clinical, out of scope under `CURATE_SCOPE`.
- Sexual orientation and muscle gain: not a research variable; no paper would answer it.
