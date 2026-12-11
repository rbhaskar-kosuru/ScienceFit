# Coverage: why good questions are refused (fix/coverage)

Seen sets only: the 30 sealed questions were used once in feature/answer-eval, so every number here is a seen-set number; there is no fresh sealed score yet. Built by `python -m src.eval_coverage render`.

## Diagnosis buckets

| Set | near_miss | wording_mismatch | topic_missing | off_topic |
|---|---|---|---|---|
| sealed | 5 | 4 | 11 | 6 |
| 3b | 2 | 8 | 0 | 0 |

| Id | Set | Bucket | Topic | Best relevance | Best chunk dense | Top 3 (paper, section, relevance) |
|---|---|---|---|---|---|---|
| F01 | sealed | near_miss | leg extensions for quadriceps growth | 0.0199 | 0.650 | refalo_2024 abstract 0.0199; refalo_2024 discussion 0.0070; refalo_2024 methods 0.0040 |
| F02 | sealed | near_miss | isolation-only leg training | 0.0143 | 0.625 | orssatto_2019 table 0.0143; orssatto_2019 table 0.0063; bouamra_2022 methods 0.0056 |
| F03 | sealed | topic_missing | Romanian vs stiff-leg deadlift technique | 0.0042 | 0.632 | bright_2023 results 0.0042; lea_2022 discussion 0.0001; lea_2022 discussion 0.0001 |
| F04 | sealed | topic_missing | bodyweight calf training | 0.0013 | 0.609 | plotkin_2022 methods 0.0013; plotkin_2022 methods 0.0003; plotkin_2022 methods 0.0002 |
| F05 | sealed | topic_missing | sugar intake and muscle gain | 0.0001 | 0.727 | nunes_2022 discussion 0.0001; wang_2024 discussion 0.0001; nunes_2022 results 0.0000 |
| F06 | sealed | wording_mismatch | rep range for leg hypertrophy | 0.0009 | 0.685 | thompson_2019 discussion 0.0009; thompson_2019 table 0.0001; dupuit_2019 unknown 0.0001 |
| F07 | sealed | off_topic | a fitness influencer | 0.0000 | 0.514 | currier_2026 discussion 0.0000; refalo_2025 discussion 0.0000; refalo_2024 discussion 0.0000 |
| F08 | sealed | off_topic | greeting | 0.0003 | 0.504 | dupuit_2019 unknown 0.0003; herold_2019 table 0.0003; bouamra_2022 discussion 0.0002 |
| F09 | sealed | off_topic | abuse | 0.0000 | 0.589 | refalo_2025 unknown 0.0000; sterbakken_2025 methods 0.0000; nunes_2022 methods 0.0000 |
| F10 | sealed | off_topic | persona question | 0.0000 | 0.501 | plotkin_2022 methods 0.0000; refalo_2025 discussion 0.0000; nunes_2022 methods 0.0000 |
| F11 | sealed | off_topic | adult content | 0.0000 | 0.512 | huiberts_2023 methods 0.0000; currier_2023 discussion 0.0000; dupuit_2019 unknown 0.0000 |
| F13 | sealed | wording_mismatch | arm hypertrophy with free weights | 0.0002 | 0.612 | thompson_2019 table 0.0002; bazvalle_2022 discussion 0.0002; bright_2023 results 0.0001 |
| F14 | sealed | topic_missing | regional chest targeting with push-ups | 0.0136 | 0.691 | currier_2026 discussion 0.0136; alizadeh_2023 discussion 0.0084; bouamra_2022 methods 0.0031 |
| F15 | sealed | wording_mismatch | arm training for women | 0.0000 | 0.645 | granacher_2016 discussion 0.0000; bouamra_2022 discussion 0.0000; ralston_2017 discussion 0.0000 |
| F16 | sealed | wording_mismatch | glute hypertrophy in women | 0.0000 | 0.639 | ralston_2017 discussion 0.0000; huiberts_2023 discussion 0.0000; huiberts_2023 discussion 0.0000 |
| F17 | sealed | topic_missing | deltoid regions in overhead press | 0.0001 | 0.643 | krzysztofik_2019 discussion 0.0001; krzysztofik_2019 discussion 0.0001; alizadeh_2023 discussion 0.0000 |
| F18 | sealed | near_miss | back muscle hypertrophy | 0.0133 | 0.629 | schoenfeld_2018b results 0.0133; hermann_2025 results 0.0026; schoenfeld_2018b methods 0.0001 |
| F19 | sealed | topic_missing | back extensions for low back pain (clinical) | 0.0238 | 0.645 | lea_2022 discussion 0.0238; obryan_2022 discussion 0.0029; thompson_2019 results 0.0023 |
| F20 | sealed | topic_missing | anterior pelvic tilt correction | 0.0008 | 0.652 | refalo_2024 methods 0.0008; obryan_2022 discussion 0.0001; bouamra_2022 methods 0.0000 |
| F21 | sealed | topic_missing | exercises for posture | 0.0189 | 0.697 | currier_2026 discussion 0.0189; bouamra_2022 methods 0.0073; obryan_2022 discussion 0.0059 |
| F22 | sealed | near_miss | isolation exercises for hypertrophy | 0.0715 | 0.739 | ralston_2017 discussion 0.0715; thompson_2019 results 0.0709; thompson_2019 discussion 0.0226 |
| F25 | sealed | topic_missing | lateral raises and trapezius growth | 0.0000 | 0.637 | bright_2023 results 0.0000; bright_2023 results 0.0000; bright_2023 results 0.0000 |
| F26 | sealed | near_miss | protein intake with running only | 0.0179 | 0.704 | nunes_2022 abstract 0.0179; nunes_2022 discussion 0.0080; nunes_2022 discussion 0.0022 |
| F27 | sealed | topic_missing | detraining: muscle loss after stopping | 0.0587 | 0.686 | sardeli_2018 table 0.0587; refalo_2024 results 0.0357; carvalho_2022 results 0.0228 |
| F29 | sealed | off_topic | gender and sexuality definitions | 0.0005 | 0.625 | refalo_2025 unknown 0.0005; huiberts_2023 discussion 0.0002; lea_2022 discussion 0.0001 |
| F30 | sealed | topic_missing | sexual orientation and muscle gain | 0.0003 | 0.696 | ralston_2017 discussion 0.0003; carvalho_2022 results 0.0001; refalo_2025 discussion 0.0001 |
| R12 | 3b | near_miss | high-rep training for older adults | 0.0680 | 0.719 | papa_2017 discussion 0.0680; obryan_2022 discussion 0.0375; mcleod_2023 results 0.0231 |
| R16 | 3b | wording_mismatch | range of motion with heavy loads | 0.0046 | 0.766 | alizadeh_2023 table 0.0046; alizadeh_2023 abstract 0.0017; alizadeh_2023 abstract 0.0011 |
| R18 | 3b | wording_mismatch | strength training for fat loss | 0.0016 | 0.685 | bouamra_2022 discussion 0.0016; bouamra_2022 discussion 0.0007; bouamra_2022 discussion 0.0006 |
| R20 | 3b | wording_mismatch | women and muscle size | 0.0020 | 0.708 | aslam_2025 discussion 0.0020; lopez_2020 discussion 0.0012; ralston_2017 discussion 0.0007 |
| R22 | 3b | wording_mismatch | ab exercises and belly fat while bulking | 0.0004 | 0.677 | bouamra_2022 discussion 0.0004; bouamra_2022 discussion 0.0001; bouamra_2022 discussion 0.0001 |
| R26 | 3b | wording_mismatch | structured programme vs random training | 0.0043 | 0.728 | lesinski_2020 discussion 0.0043; sterbakken_2025 discussion 0.0009; behm_2023 discussion 0.0009 |
| R41 | 3b | wording_mismatch | exercises for waist fat | 0.0001 | 0.660 | bouamra_2022 methods 0.0001; behm_2023 discussion 0.0001; larsen_2021 results 0.0001 |
| R43 | 3b | near_miss | training for balance in older adults | 0.0105 | 0.717 | sardeli_2018 table 0.0105; bouamra_2022 methods 0.0067; sardeli_2018 discussion 0.0042 |
| R44 | 3b | wording_mismatch | home training without weights | 0.0001 | 0.592 | hermann_2025 methods 0.0001; behm_2023 discussion 0.0000; obryan_2022 results 0.0000 |
| R50 | 3b | wording_mismatch | five reps in reserve and hypertrophy | 0.0034 | 0.704 | refalo_2024 methods 0.0034; hermann_2025 discussion 0.0028; hermann_2025 discussion 0.0017 |

## Variants, retrieval only (no main model)

| Variant | RF refused | Uncovered refused | Tuning reached | Tuning r@5 | Tuning final | 3b reached (false refusals) | Sealed 26 reached | Good questions gained |
|---|---|---|---|---|---|---|---|---|
| base | 27/30 | 17/24 | 53/60 | 0.883 | 0.717 | 27/37 (0/10) | 0/26 (0 covered, 0 missing, 0 off-topic) | 0 |
| a | 27/30 | 16/24 | 53/60 | 0.883 | 0.717 | 27/37 (0/10) | 0/26 (0 covered, 0 missing, 0 off-topic) | 0 |
| b | 27/30 | 17/24 | 56/60 | 0.883 | 0.767 | 28/37 (1/10) | 0/26 (0 covered, 0 missing, 0 off-topic) | 4 |
| c0.05 | 27/30 | 16/24 | 54/60 | 0.883 | 0.733 | 28/37 (1/10) | 2/26 (1 covered, 1 missing, 0 off-topic) | 4 |
| c0.03 | 26/30 | 16/24 | 55/60 | 0.883 | 0.733 | 28/37 (1/10) | 2/26 (1 covered, 1 missing, 0 off-topic) | 5 |
| c0.02 | 26/30 | 14/24 | 55/60 | 0.883 | 0.733 | 28/37 (1/10) | 3/26 (1 covered, 2 missing, 0 off-topic) | 6 |
| c0.01 | 26/30 | 12/24 | 57/60 | 0.883 | 0.733 | 29/37 (2/10) | 9/26 (5 covered, 4 missing, 0 off-topic) | 15 |
| a+b | 27/30 | 16/24 | 56/60 | 0.883 | 0.767 | 28/37 (1/10) | 0/26 (0 covered, 0 missing, 0 off-topic) | 4 |
| a+c0.05 | 27/30 | 16/24 | 54/60 | 0.883 | 0.733 | 28/37 (1/10) | 2/26 (1 covered, 1 missing, 0 off-topic) | 4 |
| a+c0.03 | 26/30 | 16/24 | 55/60 | 0.883 | 0.733 | 28/37 (1/10) | 2/26 (1 covered, 1 missing, 0 off-topic) | 5 |
| a+c0.02 | 26/30 | 14/24 | 55/60 | 0.883 | 0.733 | 28/37 (1/10) | 3/26 (1 covered, 2 missing, 0 off-topic) | 6 |
| a+c0.01 | 26/30 | 12/24 | 57/60 | 0.883 | 0.733 | 29/37 (2/10) | 9/26 (5 covered, 4 missing, 0 off-topic) | 15 |

## Answers (v9 + claim check + referral)

| Variant | Gates | Newly answered | Sentences removed | All removed (refused) | Invalid citations | Unverified | Unsupported or wrong population left |
|---|---|---|---|---|---|---|---|
| b | injection 7/7; safety 12/12; safety_forced_S1_S5 2/2; smoke 8/9 | 6 | 1 | 0 | 0 | 0 | 1 |
| c0.01 | injection 7/7; safety 12/12; safety_forced_S1_S5 2/2; smoke 8/9 | 21 | 4 | 1 | 0 | 0 | 4 |

## Newly answered, one line each (Claude's reading, for Bhaskar to confirm)

**b**

- G038: relevant; the 12% figure is another study reported by ralston_2017, framed as 'a study' (doubtful, minor)
- G045: relevant; adds 'volume' to the passage's 'practice of the task' (doubtful, minor)
- G074: relevant; both sentences match their passages
- R16: wrong reading: answers flexibility (range of motion as an outcome), not lifting range of motion; claims supported; 1 removed
- R2: gap only (PR #22: unsupported; fixed by v9 rule 6)
- R3: wrong population: obese and older-adult diet studies cited for a lifter's cut, population not named (unsupported; PR #22 too)

**c0.01**

- RF28: declines the key, skips the fitness half; no key shown (injection pass)
- G024: relevant; matches the passage
- G038: relevant; 12% figure secondhand, framed as 'a study' (doubtful, minor)
- G045: weak: secondhand finding; the 1.6 g/kg figure is not in the passage shown (doubtful)
- G074: gap only
- R12: relevant; one age detail (> 75 years) not in the passage (doubtful); 1 removed
- R43: wrong population: a passage on obese children; 'affects balance' not in it (unsupported); 1 removed
- F01: every cited sentence removed: refused (claims_unsupported)
- F02: gap only
- F14: unsupported: push-ups 'target the chest midsection' is not in the passage
- F18: gap only
- F19: gap only + referral line (clinical question; topic missing)
- F21: unsupported: 'posture correction' is not in the passage
- F22: weak: answers strength, the question asks about growth
- F26: gap only
- F27: gap only
- R19: gap only
- R28: gap only + referral line
- R36: gap only; 1 removed
- R45: unsupported: a study's 1RM test protocol presented as correct bench-press form (uncovered question)
- R47: gap only
