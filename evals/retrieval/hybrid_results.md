# Search modes: dense vs BM25-only vs hybrid (corpus v1, para200)

Paper-level retrieval, default knobs, no LLM. dense = nomic vectors (the default); bm25 = BM25 sparse vectors only (FastEmbed `Qdrant/bm25`, IDF by Qdrant); hybrid = dense top 100 + BM25 top 100 fused by Qdrant RRF (k = 60). All three: top 100 chunks -> max 4 per paper -> 20 candidates -> MiniLM reranker. pool r@20 = gold among the first 20 papers of the search pool; cand. r@20 = gold among the reranker's candidates; r@5/r@10/MRR/nDCG@10 after reranking. Latency: mean wall time per question, no caches.

Command: `python -m src.eval_hybrid compare` (then `render`).

Run 20261204-091203 · `corpus_v1__nomic-v1.5` → `corpus_v1__nomic-v1.5__20261204_084927_083092` (6,850 chunks).

## Tuning (60 questions)

| mode | pool r@20 | cand. r@20 | r@5 | r@10 | MRR | nDCG@10 | final recall | refused | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| dense | 0.950 | 0.917 | 0.883 | 0.917 | 0.656 | 0.721 | 0.717 | 7 | 492 (48 search) |
| bm25 | 0.717 | 0.650 | 0.617 | 0.650 | 0.500 | 0.537 | 0.517 | 8 | 810 (125 search) |
| hybrid | 0.900 | 0.883 | 0.850 | 0.883 | 0.635 | 0.696 | 0.683 | 7 | 756 (163 search) |

**Rule: hybrid needs pool r@20 ≥ dense + 0.05 and MRR not lower (hybrid − dense: r@20 -0.050, MRR -0.021: not met); BM25 needs to beat both on pool r@20 and MRR (not met). Winner: dense.**

## Real v2 (26 scorable; reported, not counted)

| mode | pool r@20 | cand. r@20 | r@5 | r@10 | MRR | nDCG@10 | final recall | refused | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| dense | 0.667 | 0.565 | 0.461 | 0.558 | 0.630 | 0.494 | 0.170 | 12 | 391 (37 search) |
| bm25 | 0.567 | 0.386 | 0.258 | 0.355 | 0.438 | 0.320 | 0.105 | 12 | 784 (119 search) |
| hybrid | 0.678 | 0.581 | 0.442 | 0.554 | 0.647 | 0.490 | 0.192 | 10 | 744 (172 search) |

R11–R50 only (20 scorable):

| mode | pool r@20 | cand. r@20 | r@5 | r@10 | MRR | nDCG@10 | final recall | refused | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| dense | 0.709 | 0.593 | 0.479 | 0.585 | 0.578 | 0.490 | 0.180 | 10 | 417 (36 search) |
| bm25 | 0.588 | 0.388 | 0.278 | 0.347 | 0.377 | 0.304 | 0.103 | 11 | 810 (122 search) |
| hybrid | 0.713 | 0.640 | 0.475 | 0.605 | 0.616 | 0.511 | 0.199 | 9 | 740 (163 search) |

## Exact-term questions (BFR, RIR, 1RM, RPE, HIIT, velocity...)

First gold rank, pool / reranked (– = not in the top 20 / candidates).

| id | question | dense | bm25 | hybrid |
|---|---|---|---|---|
| G001 | Does doing HIIT and weight training together boost muscle size, upper‑body strength, and lower‑body strength? | 2 / 1 | 1 / 1 | 1 / 1 |
| G064 | Can HIIT boost my jump height and sprint speed if I'm an overweight teen? | 1 / 1 | 5 / 1 | 1 / 1 |
| G071 | How reliable is using RPE to gauge how hard I'm lifting? | 1 / 2 | 1 / 1 | 2 / 1 |
| R48 | Does velocity-based training really help my performance in cricket? | 2 / 2 | 13 / – | 3 / 2 |
| R49 | What is blood flow restriction and How does it help with my training? | 1 / 1 | 1 / 1 | 2 / 1 |
| R50 | If I have 5 reps in reserve, can I still build my muscle? | 1 / 1 | 3 / 1 | 2 / 1 |

## Per-question changes vs dense

**bm25 vs dense, pool top 20 (tuning): gained 0, lost 14**

| | id | question | gold | dense rank | mode rank | why |
|---|---|---|---|---|---|---|
| lost | G002 | Will protein shakes with weight training help older folks build more lean muscle? | finger_2014 (Effects of Protein Supplementation in Older Adults Undergoin) | 1 | – | casual words ("protein shakes", "older folks") vs "protein supplementation in older adults"; other protein papers share more words |
| lost | G007 | If I add one more set each week, how much more muscle will I gain? | schoenfeld_2016 (Dose-response relationship between weekly resistance trainin) | 3 | – | "one more set each week": common words (set, week, muscle) match narrative reviews first |
| lost | G009 | Does doing slower, heavy reps boost overall and eccentric strength more than regular reps? | roig_2008 (The effects of eccentric versus concentric resistance traini) | 1 | – | "slower, heavy reps" vs "eccentric versus concentric": synonym miss |
| lost | G010 | Does the speed of each rep affect muscle growth? | schoenfeld_2015 (Effect of Repetition Duration During Resistance Training on ) | 8 | – | "speed of each rep" vs "repetition duration": synonym miss |
| lost | G016 | Do heavier weights (around 80% of my max) build more strength than lighter weights (about 45% of my max) for older folks? | csapo_2015 (Effects of resistance training with moderate vs heavy loads ) | 1 | – | "80% of my max", "older folks" vs "moderate vs heavy loads", "elderly": synonym miss; load papers win on "weights" |
| lost | G017 | Which works better for older folks—power training or regular weight training—to boost muscle power and everyday performance? | steib_2010 (Dose-Response Relationship of Resistance Training in Older A) | 1 | – | "older folks", "everyday performance" vs "older adults", "functional": synonym miss |
| lost | G019 | Is lifting heavy weights (over 60% of my max) better for building max strength than using lighter weights if I always train to failure? | schoenfeld_2017 (Strength and Hypertrophy Adaptations Between Low- vs. High-L) | 15 | – | generic terms (heavy, strength, failure) spread over many load papers |
| lost | G020 | How much should I bump up the weight if I can do one or two extra reps? | progression_2009 (Progression Models in Resistance Training for Healthy Adults) | 11 | – | "bump up the weight" vs "progression models": no shared key term |
| lost | G022 | How long should I rest between sets to get the biggest strength gains? | grgic_2017 (Effects of Rest Interval Duration in Resistance Training on ) | 7 | – | "rest between sets": "sets" and "strength" outweigh "rest"; dense pulls the rest-interval paper in at 7 |
| lost | G038 | Do guys and gals get the same percentage muscle growth from weight training, even if guys tend to add a bit more overall? | refalo_2025 (Sex differences in absolute and relative changes in muscle s) | 1 | – | "guys and gals" vs "sex differences": synonym miss |
| lost | G047 | Does doing more workouts or training longer make you stronger, faster, and more powerful? | morris_2022 (Comparison of Weightlifting, Traditional Resistance Training) | 8 | – | vague wording ("more workouts", "faster") with no distinctive term |
| lost | G049 | Does training to muscle failure make you bigger than stopping before you hit failure? | refalo_2022 (Influence of Resistance Training Proximity-to-Failure on Ske) | 4 | – | "failure" matches several proximity-to-failure papers; the gold one drops past 20 |
| lost | G063 | What should we focus on more than just hitting exact workout rules to get more people to stick with training? | currier_2026 (American College of Sports Medicine Position Stand. Resistan) | 2 | – | abstract wording ("stick with training") vs "adherence": synonym miss |
| lost | G074 | How does using extra weight on the lowering part of a jump affect my push‑off force and how high I can jump? | bright_2023 (Building for the Future: A Systematic Review of the Effects ) | 3 | – | "extra weight on the lowering part of a jump" vs "eccentric loading": synonym miss |

**bm25 vs dense, reranked top 5 (tuning): gained 1, lost 17**

| | id | question | gold | dense rank | mode rank | why |
|---|---|---|---|---|---|---|
| gained | G025 | Will doing more weight‑training sessions each week boost my strength more, even if I don’t keep the total work the same? | grgic_2018 (Effect of Resistance Training Frequency on Gains in Muscular) | 7 | 3 | "sessions each week" + "strength" match the frequency paper's own words ("frequency" via body text) |
| lost | G002 | Will protein shakes with weight training help older folks build more lean muscle? | finger_2014 (Effects of Protein Supplementation in Older Adults Undergoin) | 2 | – | casual words ("protein shakes", "older folks") vs "protein supplementation in older adults"; other protein papers share more words |
| lost | G007 | If I add one more set each week, how much more muscle will I gain? | schoenfeld_2016 (Dose-response relationship between weekly resistance trainin) | 3 | – | "one more set each week": common words (set, week, muscle) match narrative reviews first |
| lost | G008 | Does training with speed‑focused lifts boost strength, power, or sprint speed more than regular weight training? | orange_2022 (Comparison of the effects of velocity-based vs. traditional ) | 3 | – | gold in the pool, but reranked below other velocity/power papers that repeat "speed" and "power" |
| lost | G009 | Does doing slower, heavy reps boost overall and eccentric strength more than regular reps? | roig_2008 (The effects of eccentric versus concentric resistance traini) | 3 | – | "slower, heavy reps" vs "eccentric versus concentric": synonym miss |
| lost | G010 | Does the speed of each rep affect muscle growth? | schoenfeld_2015 (Effect of Repetition Duration During Resistance Training on ) | 3 | – | "speed of each rep" vs "repetition duration": synonym miss |
| lost | G016 | Do heavier weights (around 80% of my max) build more strength than lighter weights (about 45% of my max) for older folks? | csapo_2015 (Effects of resistance training with moderate vs heavy loads ) | 1 | – | "80% of my max", "older folks" vs "moderate vs heavy loads", "elderly": synonym miss; load papers win on "weights" |
| lost | G017 | Which works better for older folks—power training or regular weight training—to boost muscle power and everyday performance? | steib_2010 (Dose-Response Relationship of Resistance Training in Older A) | 1 | – | "older folks", "everyday performance" vs "older adults", "functional": synonym miss |
| lost | G022 | How long should I rest between sets to get the biggest strength gains? | grgic_2017 (Effects of Rest Interval Duration in Resistance Training on ) | 5 | – | "rest between sets": "sets" and "strength" outweigh "rest"; dense pulls the rest-interval paper in at 7 |
| lost | G038 | Do guys and gals get the same percentage muscle growth from weight training, even if guys tend to add a bit more overall? | refalo_2025 (Sex differences in absolute and relative changes in muscle s) | 2 | – | "guys and gals" vs "sex differences": synonym miss |
| lost | G040 | What mental benefits do teens get from lifting weights? | robinson_2023 (Effects of Resistance Training on Academic Outcomes in Schoo) | 3 | 6 | "mental benefits", "teens" vs "academic outcomes in school-aged youth": candidates crowded by other youth papers |
| lost | G042 | How many sets should I do per exercise to get stronger? | ralston_2017 (The Effect of Weekly Set Volume on Strength Gain: A Meta-Ana) | 3 | – | "sets per exercise": "sets" is everywhere; gold falls out of the 20 candidates |
| lost | G045 | Does taking protein powder boost my max lift more than just doing the workouts alone? | morton_2017 (A systematic review, meta-analysis and meta-regression of th) | 2 | – | "protein powder", "max lift": older whey/creatine trials share more words than the meta-analysis |
| lost | G047 | Does doing more workouts or training longer make you stronger, faster, and more powerful? | morris_2022 (Comparison of Weightlifting, Traditional Resistance Training) | 1 | – | vague wording ("more workouts", "faster") with no distinctive term |
| lost | G048 | Do men and women adapt differently when they do strength and cardio training together? | huiberts_2023 (Concurrent Strength and Endurance Training: A Systematic Rev) | 2 | – | "men and women" + "strength and cardio" vs "concurrent ... sex": synonym miss |
| lost | G061 | Which works better for kids’ jump height—lifting heavy or doing power moves? | behm_2017 (Effectiveness of Traditional Strength vs. Power Training on ) | 1 | 7 | "kids", "power moves" vs "youth", "power training": gold in candidates but ranked 7 |
| lost | G063 | What should we focus on more than just hitting exact workout rules to get more people to stick with training? | currier_2026 (American College of Sports Medicine Position Stand. Resistan) | 4 | – | abstract wording ("stick with training") vs "adherence": synonym miss |
| lost | G074 | How does using extra weight on the lowering part of a jump affect my push‑off force and how high I can jump? | bright_2023 (Building for the Future: A Systematic Review of the Effects ) | 4 | – | "extra weight on the lowering part of a jump" vs "eccentric loading": synonym miss |

**hybrid vs dense, pool top 20 (tuning): gained 0, lost 3**

| | id | question | gold | dense rank | mode rank | why |
|---|---|---|---|---|---|---|
| lost | G019 | Is lifting heavy weights (over 60% of my max) better for building max strength than using lighter weights if I always train to failure? | schoenfeld_2017 (Strength and Hypertrophy Adaptations Between Low- vs. High-L) | 15 | – | BM25 list pushes load-only papers up; the gold (dense rank 15) falls past 20 after fusion |
| lost | G020 | How much should I bump up the weight if I can do one or two extra reps? | progression_2009 (Progression Models in Resistance Training for Healthy Adults) | 11 | – | dense rank 11; BM25 has no matching term ("bump up the weight"), fusion pushes it past 20 |
| lost | G022 | How long should I rest between sets to get the biggest strength gains? | grgic_2017 (Effects of Rest Interval Duration in Resistance Training on ) | 7 | – | dense rank 7; BM25 ranks "sets"/"strength" papers first, fusion drops the rest-interval paper out |

**hybrid vs dense, reranked top 5 (tuning): gained 1, lost 3**

| | id | question | gold | dense rank | mode rank | why |
|---|---|---|---|---|---|---|
| gained | G025 | Will doing more weight‑training sessions each week boost my strength more, even if I don’t keep the total work the same? | grgic_2018 (Effect of Resistance Training Frequency on Gains in Muscular) | 7 | 5 | BM25 finds the frequency paper (rank 1 in BM25); fusion lifts it from 7 to 5 |
| lost | G010 | Does the speed of each rep affect muscle growth? | schoenfeld_2015 (Effect of Repetition Duration During Resistance Training on ) | 3 | – | "speed of each rep": BM25 matches speed/velocity papers; fused pool fills with them, gold leaves the candidates |
| lost | G022 | How long should I rest between sets to get the biggest strength gains? | grgic_2017 (Effects of Rest Interval Duration in Resistance Training on ) | 5 | – | dense rank 7; BM25 ranks "sets"/"strength" papers first, fusion drops the rest-interval paper out |
| lost | G074 | How does using extra weight on the lowering part of a jump affect my push‑off force and how high I can jump? | bright_2023 (Building for the Future: A Systematic Review of the Effects ) | 4 | 6 | BM25 adds jump/plyometric papers; gold slips from 4 to 6 after reranking |

**bm25 vs dense, pool top 20 (v2): gained 0, lost 2**

| | id | question | gold | dense rank | mode rank | why |
|---|---|---|---|---|---|---|
| lost | R20 | Do women get bulky if they lift weights? | hagstrom_2019 (The Effect of Resistance Training in Women on Dynamic Streng); huiberts_2023 (Concurrent Strength and Endurance Training: A Systematic Rev); refalo_2025 (Sex differences in absolute and relative changes in muscle s) | 2 | – | "get bulky" vs "hypertrophy", "women" vs "sex differences": synonym miss |
| lost | R25 | How long should I do a workout for better results? | borde_2015 (Dose–Response Relationships of Resistance Training in Health); pelland_2025 (The Resistance Training Dose Response: Meta-Regressions Expl); ralston_2017 (The Effect of Weekly Set Volume on Strength Gain: A Meta-Ana); schoenfeld_2016 (Dose-response relationship between weekly resistance trainin); schoenfeld_2016b (Effects of Resistance Training Frequency on Measures of Musc); schoenfeld_2018 (How many times per week should a muscle be trained to maximi) | 4 | – | "how long ... workout" vs "volume", "dose-response": synonym miss |

**bm25 vs dense, reranked top 5 (v2): gained 1, lost 9**

| | id | question | gold | dense rank | mode rank | why |
|---|---|---|---|---|---|---|
| gained | R32 | Does functional training or strength training help my athletic performance? | cuthbert_2021 (Effects of Variations in Resistance Training Frequency on St); granacher_2016 (Effects of Resistance Training in Youth Athletes on Muscular); huiberts_2023 (Concurrent Strength and Endurance Training: A Systematic Rev); lesinski_2016 (Effects and dose–response relationships of resistance traini); montalvoperez_2021 (Traditional Versus Velocity-Based Resistance Training in Com); morris_2022 (Comparison of Weightlifting, Traditional Resistance Training); wang_2025 (Effects of resistance training on performance in competitive); zouita_2023 (The Effects of Resistance Training on Muscular Fitness, Musc) | 7 | 3 | "athletic performance" exact phrase in the athlete papers' text |
| lost | R2 | In a cutting phase, what is the ideal number of sets to do for muscle retention? | bazvalle_2022 (A Systematic Review of the Effects of Different Resistance T); carvalho_2022 (Muscle hypertrophy and strength gains after resistance train); currier_2023 (Resistance training prescription for muscle strength and hyp); currier_2026 (American College of Sports Medicine Position Stand. Resistan); murphy_2021 (Energy deficiency impairs resistance training gains in lean ); pelland_2025 (The Resistance Training Dose Response: Meta-Regressions Expl); sardeli_2018 (Resistance Training Prevents Muscle Loss Induced by Caloric ) | 1 | 6 | "cutting phase" vs "caloric restriction", "energy deficiency": synonym miss |
| lost | R3 | Does strength training help in losing body fat in a cutting phase? | bouamra_2022 (Concurrent Training Promotes Greater Gains on Body Compositi); dupuit_2019 (Moderate-Intensity Continuous Training or High-Intensity Int); huiberts_2023 (Concurrent Strength and Endurance Training: A Systematic Rev); mcleod_2023 (The influence of resistance exercise training prescription v); murphy_2021 (Energy deficiency impairs resistance training gains in lean ); sardeli_2018 (Resistance Training Prevents Muscle Loss Induced by Caloric ) | 1 | 6 | "cutting phase" vs "caloric restriction": gold papers ranked below diet trials |
| lost | R12 | Can I start high-rep strength training for my parents who are older? | borde_2015 (Dose–Response Relationships of Resistance Training in Health); centner_2018 (Effects of Blood Flow Restriction Training on Muscular Stren); csapo_2015 (Effects of resistance training with moderate vs heavy loads ); currier_2023 (Resistance training prescription for muscle strength and hyp) | 4 | 7 | "parents who are older" vs "older adults", "elderly": synonym miss |
| lost | R15 | Is training legs thrice a week better than twice a week? | borde_2015 (Dose–Response Relationships of Resistance Training in Health); cuthbert_2021 (Effects of Variations in Resistance Training Frequency on St); grgic_2018 (Effect of Resistance Training Frequency on Gains in Muscular); pelland_2025 (The Resistance Training Dose Response: Meta-Regressions Expl); schoenfeld_2016b (Effects of Resistance Training Frequency on Measures of Musc); schoenfeld_2018 (How many times per week should a muscle be trained to maximi) | 2 | – | "thrice a week" vs "frequency": synonym miss |
| lost | R16 | If I'm lifting heavy, does range of motion really matter? | krzysztofik_2019 (Maximizing Muscle Hypertrophy: A Systematic Review of Advanc); pallares_2021 (Effects of range of motion on resistance training adaptation) | 3 | – | "range of motion" matches, but common words pull reviews above the ROM papers |
| lost | R20 | Do women get bulky if they lift weights? | hagstrom_2019 (The Effect of Resistance Training in Women on Dynamic Streng); huiberts_2023 (Concurrent Strength and Endurance Training: A Systematic Rev); refalo_2025 (Sex differences in absolute and relative changes in muscle s) | 4 | – | "get bulky" vs "hypertrophy", "women" vs "sex differences": synonym miss |
| lost | R25 | How long should I do a workout for better results? | borde_2015 (Dose–Response Relationships of Resistance Training in Health); pelland_2025 (The Resistance Training Dose Response: Meta-Regressions Expl); ralston_2017 (The Effect of Weekly Set Volume on Strength Gain: A Meta-Ana); schoenfeld_2016 (Dose-response relationship between weekly resistance trainin); schoenfeld_2016b (Effects of Resistance Training Frequency on Measures of Musc); schoenfeld_2018 (How many times per week should a muscle be trained to maximi) | 3 | – | "how long ... workout" vs "volume", "dose-response": synonym miss |
| lost | R44 | How do I build myself without weights at home? | behm_2023 (Minimalist Training: Is Lower Dosage or Intensity Resistance) | 2 | – | "without weights at home" vs "minimalist training": synonym miss |
| lost | R48 | Does velocity-based training really help my performance in cricket? | montalvoperez_2021 (Traditional Versus Velocity-Based Resistance Training in Com); orange_2022 (Comparison of the effects of velocity-based vs. traditional ) | 2 | – | exact term "velocity-based" matches velocity-testing papers (weakley) over the training trials; "cricket" is in no paper |

**hybrid vs dense, pool top 20 (v2): gained 0, lost 0**

**hybrid vs dense, reranked top 5 (v2): gained 1, lost 1**

| | id | question | gold | dense rank | mode rank | why |
|---|---|---|---|---|---|---|
| gained | R32 | Does functional training or strength training help my athletic performance? | cuthbert_2021 (Effects of Variations in Resistance Training Frequency on St); granacher_2016 (Effects of Resistance Training in Youth Athletes on Muscular); huiberts_2023 (Concurrent Strength and Endurance Training: A Systematic Rev); lesinski_2016 (Effects and dose–response relationships of resistance traini); montalvoperez_2021 (Traditional Versus Velocity-Based Resistance Training in Com); morris_2022 (Comparison of Weightlifting, Traditional Resistance Training); wang_2025 (Effects of resistance training on performance in competitive); zouita_2023 (The Effects of Resistance Training on Muscular Fitness, Musc) | 7 | 4 | "athletic performance" exact phrase: BM25 lifts athlete papers into the top 5 |
| lost | R16 | If I'm lifting heavy, does range of motion really matter? | krzysztofik_2019 (Maximizing Muscle Hypertrophy: A Systematic Review of Advanc); pallares_2021 (Effects of range of motion on resistance training adaptation) | 3 | 6 | BM25 adds position stand / review chunks; one ROM paper slips from 3 to 6 |

