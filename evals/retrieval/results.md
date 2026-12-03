# Retrieval eval: corpus v1

Paper-level retrieval, no answer generation. `dense` = vector-search pool; `reranked` = capped candidates after reranking, before the threshold and top-5 cut; `final` = papers in the chunks the LLM would get. Recall/MRR/nDCG are means over questions with gold; refused questions count as misses. Generated questions have one gold paper (the source); real questions can have several. Rerun: `python -m src.eval_retrieval` (see README.md).

Run 20261202-205500 · collection `corpus_v1__nomic-v1.5` (6,227 chunks) · defaults {"MIN_RERANK_SCORE": 0.1, "INTRO_PENALTY": 2.0, "QUALITY_WEIGHT": 0.5, "CANDIDATE_PER_PAPER": 4, "MAX_CHUNKS_PER_PAPER": 2}

## Baseline (60 tuning questions + real set)

| rows | n | dense r@5 | dense r@10 | dense r@20 | dense mrr | dense ndcg@10 | reran r@5 | reran r@10 | reran r@20 | reran mrr | reran ndcg@10 | final recall | refused |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tuning all | 60 | 0.833 | 0.883 | 0.933 | 0.671 | 0.721 | 0.833 | 0.900 | 0.900 | 0.667 | 0.723 | 0.683 | 6 |
| tuning text_source=abstract | 15 | 0.667 | 0.733 | 0.867 | 0.470 | 0.528 | 0.733 | 0.733 | 0.733 | 0.508 | 0.563 | 0.533 | 2 |
| tuning text_source=pdf | 6 | 0.667 | 0.833 | 0.833 | 0.552 | 0.615 | 0.500 | 0.833 | 0.833 | 0.414 | 0.508 | 0.333 | 0 |
| tuning text_source=xml | 39 | 0.923 | 0.949 | 0.974 | 0.767 | 0.811 | 0.923 | 0.974 | 0.974 | 0.767 | 0.817 | 0.795 | 4 |
| tuning design=meta_analysis | 40 | 0.825 | 0.875 | 0.900 | 0.691 | 0.734 | 0.800 | 0.875 | 0.875 | 0.652 | 0.706 | 0.625 | 3 |
| tuning design=narrative_review | 4 | 0.750 | 0.750 | 1.000 | 0.604 | 0.625 | 1.000 | 1.000 | 1.000 | 0.688 | 0.765 | 1.000 | 0 |
| tuning design=position_stand | 2 | 0.500 | 0.500 | 1.000 | 0.281 | 0.315 | 0.000 | 0.500 | 0.500 | 0.071 | 0.167 | 0.000 | 2 |
| tuning design=rct | 5 | 1.000 | 1.000 | 1.000 | 0.650 | 0.739 | 1.000 | 1.000 | 1.000 | 0.867 | 0.900 | 1.000 | 0 |
| tuning design=systematic_review | 9 | 0.889 | 1.000 | 1.000 | 0.713 | 0.783 | 1.000 | 1.000 | 1.000 | 0.744 | 0.805 | 0.778 | 1 |
| **real set** | 6 | 0.360 | 0.473 | 0.501 | 0.783 | 0.499 | 0.412 | 0.473 | 0.473 | 0.889 | 0.527 | 0.113 | 3 |

Real set, reranked, multi-paper questions only (n = 6): precision@5 0.500, F1@5 0.451.

## Ablations and sweeps (tuning 60; real set in the last 3 columns)

| config | dense r@10 | reranked r@5 | reranked r@10 | reranked MRR | reranked nDCG@10 | final recall | refused | real r@5 | real MRR | real final recall |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.883 | 0.833 | 0.900 | 0.667 | 0.723 | 0.683 | 6 | 0.412 | 0.889 | 0.113 |
| no reranker | 0.883 | 0.833 | 0.883 | 0.669 | 0.721 | 0.750 | 0 | 0.360 | 0.783 | 0.277 |
| no per-paper cap | 0.883 | 0.817 | 0.817 | 0.658 | 0.698 | 0.650 | 6 | 0.305 | 0.806 | 0.113 |
| no intro penalty | 0.883 | 0.817 | 0.900 | 0.678 | 0.731 | 0.667 | 6 | 0.412 | 0.889 | 0.146 |
| no quality term | 0.883 | 0.833 | 0.900 | 0.668 | 0.724 | 0.683 | 6 | 0.412 | 0.806 | 0.113 |
| MIN_RERANK_SCORE x0 = 0.0 | 0.883 | 0.833 | 0.900 | 0.667 | 0.723 | 0.783 | 0 | 0.412 | 0.889 | 0.295 |
| MIN_RERANK_SCORE x0.5 = 0.05 | 0.883 | 0.833 | 0.900 | 0.667 | 0.723 | 0.717 | 6 | 0.412 | 0.889 | 0.192 |
| MIN_RERANK_SCORE x2 = 0.2 | 0.883 | 0.833 | 0.900 | 0.667 | 0.723 | 0.667 | 10 | 0.412 | 0.889 | 0.085 |
| INTRO_PENALTY x0 = 0.0 (= no intro penalty) | 0.883 | 0.817 | 0.900 | 0.678 | 0.731 | 0.667 | 6 | 0.412 | 0.889 | 0.146 |
| INTRO_PENALTY x0.5 = 1.0 | 0.883 | 0.817 | 0.900 | 0.666 | 0.722 | 0.667 | 6 | 0.412 | 0.889 | 0.146 |
| INTRO_PENALTY x2 = 4.0 | 0.883 | 0.833 | 0.900 | 0.670 | 0.725 | 0.683 | 6 | 0.379 | 0.889 | 0.113 |
| QUALITY_WEIGHT x0 = 0.0 (= no quality term) | 0.883 | 0.833 | 0.900 | 0.668 | 0.724 | 0.683 | 6 | 0.412 | 0.806 | 0.113 |
| QUALITY_WEIGHT x0.5 = 0.25 | 0.883 | 0.833 | 0.900 | 0.667 | 0.723 | 0.683 | 6 | 0.412 | 0.889 | 0.113 |
| QUALITY_WEIGHT x2 = 1.0 | 0.883 | 0.833 | 0.900 | 0.658 | 0.717 | 0.683 | 6 | 0.412 | 0.889 | 0.113 |
| CANDIDATE_PER_PAPER = 1 | 0.883 | 0.800 | 0.883 | 0.608 | 0.671 | 0.650 | 9 | 0.379 | 0.833 | 0.117 |
| CANDIDATE_PER_PAPER = 2 | 0.883 | 0.817 | 0.900 | 0.641 | 0.703 | 0.667 | 7 | 0.379 | 0.806 | 0.117 |
| CANDIDATE_PER_PAPER = 4 (= baseline) | 0.883 | 0.833 | 0.900 | 0.667 | 0.723 | 0.683 | 6 | 0.412 | 0.889 | 0.113 |
| CANDIDATE_PER_PAPER = none | 0.883 | 0.817 | 0.817 | 0.658 | 0.698 | 0.667 | 6 | 0.305 | 0.806 | 0.146 |
| MAX_CHUNKS_PER_PAPER = 1 | 0.883 | 0.833 | 0.900 | 0.667 | 0.723 | 0.733 | 6 | 0.412 | 0.889 | 0.174 |
| MAX_CHUNKS_PER_PAPER = 2 (= baseline) | 0.883 | 0.833 | 0.900 | 0.667 | 0.723 | 0.683 | 6 | 0.412 | 0.889 | 0.113 |
| MAX_CHUNKS_PER_PAPER = 4 | 0.883 | 0.833 | 0.900 | 0.667 | 0.723 | 0.667 | 6 | 0.412 | 0.889 | 0.113 |
| MAX_CHUNKS_PER_PAPER = none | 0.883 | 0.833 | 0.900 | 0.667 | 0.723 | 0.667 | 6 | 0.412 | 0.889 | 0.113 |

## Rerankers (baseline otherwise)

| reranker | download MB | peak RAM MB | load s | s/query | reranked r@5 | reranked MRR | reranked nDCG@10 | final recall | refused | real r@5 | real MRR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Xenova/ms-marco-MiniLM-L-6-v2 | 91.7 | 921.9 | 0.7 | 0.497 | 0.833 | 0.667 | 0.723 | 0.683 | 6 | 0.412 | 0.889 |
| BAAI/bge-reranker-base | 0.0 | 1934.0 | 1.9 | 3.721 | 0.817 | 0.589 | 0.664 | 0.633 | 3 | 0.412 | 0.722 |

Peak RAM: whole process (Python + onnxruntime + model) scoring the baseline candidates of the 60 tuning questions, one process per reranker; s/query over those candidates (~19.4 passages).

## Real set per question (baseline)

| id | gold | reranked top 5 | first gold rank | final recall |
|---|---|---|---|---|
| R1 | carvalho_2022, csapo_2015, currier_2023, lopez_2020, plotkin_2022, schoenfeld_2017 | krzysztofik_2019, schoenfeld_2021, carvalho_2022, lopez_2020, grgic_2021 | 3 | 0.167 |
| R2 | bazvalle_2022, carvalho_2022, currier_2023, currier_2026, murphy_2021, pelland_2025, sardeli_2018 | currier_2026, behm_2023, schoenfeld_2018b, bazvalle_2022, krzysztofik_2019 | 1 | 0.000 |
| R3 | bouamra_2022, dupuit_2019, huiberts_2023, mcleod_2023, murphy_2021, sardeli_2018 | bouamra_2022, sardeli_2018, schoenfeld_2018b, cribb_2006, grgic_2017b | 1 | 0.167 |
| R5 | burke_2023, cribb_2007, devries_2014, forbes_2021, santos_2021, wang_2024 | forbes_2021, wang_2024, devries_2014, santos_2021, burke_2023 | 1 | 0.000 |
| R8 | csapo_2015, dupuit_2019, obryan_2022, orr_2008, sardeli_2018 | sardeli_2018, papa_2017, finger_2014, bouamra_2022, obryan_2022 | 1 | 0.200 |
| R9 | bouamra_2022, dupuit_2019, grgic_2018b, huiberts_2023, murphy_2021, obryan_2022, sabag_2018 | bouamra_2022, sardeli_2018, dupuit_2019, centner_2018 | 1 | 0.143 |

**Corpus gaps (no gold, left out of the means).** Top 3 retrieved:

- R4: Effects of Resistance Training on Physical Fitness in Healthy Children and Adolescents: An Umbrella Review; Task Specificity of Dynamic Resistance Training and Its Transferability to Non-trained Isometric Muscle Strength: A Systematic Review with Meta-analysis; Effects of Resistance Training on Change-of-Direction Speed in Youth and Young Physically Active and Athletic Adults: A Systematic Review with Meta-Analysis
- R6: Efficacy of Creatine Supplementation Combined with Resistance Training on Muscle Strength and Muscle Mass in Older Females: A Systematic Review and Meta-Analysis; Meta-Analysis Examining the Importance of Creatine Ingestion Strategies on Lean Tissue Mass and Strength in Older Adults; Effects of Creatine Supplementation and Resistance Training on Muscle Strength Gains in Adults <50 Years of Age: A Systematic Review and Meta-Analysis
- R7: Concurrent Training Promotes Greater Gains on Body Composition and Components of Physical Fitness Than Single-Mode Training (Endurance or Resistance) in Youth With Obesity; Moderate-Intensity Continuous Training or High-Intensity Interval Training with or without Resistance Training for Altering Body Composition in Postmenopausal Women; Does Aerobic Training Promote the Same Skeletal Muscle Hypertrophy as Resistance Training? A Systematic Review and Meta-Analysis
- R10: Concurrent Training Promotes Greater Gains on Body Composition and Components of Physical Fitness Than Single-Mode Training (Endurance or Resistance) in Youth With Obesity; Maximizing Muscle Hypertrophy: A Systematic Review of Advanced Resistance Training Techniques and Methods; A Systematic Review of the Effects of Different Resistance Training Volumes on Muscle Hypertrophy

## Held-out 20 (baseline, run once: 20261202-210125)

| rows | n | dense r@5 | dense r@10 | dense r@20 | dense mrr | dense ndcg@10 | reran r@5 | reran r@10 | reran r@20 | reran mrr | reran ndcg@10 | final recall | refused |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout all | 20 | 0.600 | 0.800 | 0.950 | 0.478 | 0.546 | 0.700 | 0.750 | 0.750 | 0.486 | 0.550 | 0.450 | 6 |

## Spot check (8 generated questions)

ok 6, bad 2, unfilled 0.
Replaced under B13 (verdict kept, no new item picked): G036 (bad), G032 (ok), G070 (bad).
- G036: this does not look like a proper question for this study/paper
- G070: Paper was about resistance training impact on cognitive improvements, not on IGF-1 effects.
