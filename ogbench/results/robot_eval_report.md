### Frozen-checkpoint results

**Primary Triple reading: not supported.** Across eight paired seeds, E1 minus E0 was +1.60 pp (95% t interval [+0.74, +2.46]). The rule was applied before rounding.

All 10,000 episodes from full-goal control checkpoints completed. The masked-actor gate compared 3,523 aligned actions across five paired episodes and found zero mismatches.

| Environment | Actor goal | Success % | Final cubes | Summed cube progress, m | Minimum hand distance, m | Final hand distance, m |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| triple | E0 | 2.55 | 0.4715 | 0.0822 | 0.1103 | 0.3148 |
| triple | E1 | 4.15 | 0.5095 | 0.0901 | 0.1146 | 0.3371 |
| triple | E2 | 9.85 | 0.5555 | 0.0894 | 0.1192 | 0.3338 |
| scene | E0 | 50.30 | 0.5590 | 0.1203 | 0.0781 | 0.2782 |
| scene | E1 | 50.05 | 0.5510 | 0.1211 | 0.0785 | 0.2815 |

| Descriptive contrast | Difference, pp | Paired 95% interval, pp |
| --- | ---: | --- |
| triple E2 − E0 | +7.30 | [+5.24, +9.36] |
| scene E1 − E0 | -0.25 | [-2.73, +2.23] |

Triple E1 differs by -29.82 pp from the separately trained arm-drop-both reference (33.97%, averaged over 800k, 900k and 1M). E2 supplies the intended cube location. Scene has no registered direction. A null E1 would leave the cue-shift account open because the replacement itself may be atypical for the actor.

**Triple success by seed (%)**

| Seed | E0 | E1 | E2 |
| --- | ---: | ---: | ---: |
| 17 | 2.40 | 5.20 | 11.60 |
| 18 | 2.40 | 4.40 | 8.80 |
| 19 | 4.40 | 7.20 | 13.20 |
| 20 | 2.40 | 4.00 | 8.00 |
| 21 | 0.80 | 2.00 | 6.40 |
| 22 | 3.60 | 4.00 | 6.80 |
| 23 | 1.20 | 1.20 | 11.60 |
| 24 | 3.20 | 5.20 | 12.40 |

**Triple success by task (%)**

| Task | E0 | E1 | E2 |
| --- | ---: | ---: | ---: |
| 1 | 11.25 | 20.50 | 49.00 |
| 2 | 0.75 | 0.25 | 0.00 |
| 3 | 0.50 | 0.00 | 0.00 |
| 4 | 0.00 | 0.00 | 0.00 |
| 5 | 0.25 | 0.00 | 0.25 |

**Scene success by seed (%)**

| Seed | E0 | E1 |
| --- | ---: | ---: |
| 17 | 50.00 | 55.20 |
| 18 | 45.20 | 43.20 |
| 19 | 48.40 | 45.20 |
| 20 | 55.20 | 53.60 |
| 21 | 49.60 | 52.00 |
| 22 | 54.80 | 54.00 |
| 23 | 49.60 | 46.40 |
| 24 | 49.60 | 50.80 |

**Scene success by task (%)**

| Task | E0 | E1 |
| --- | ---: | ---: |
| 1 | 94.25 | 92.75 |
| 2 | 80.50 | 81.00 |
| 3 | 72.50 | 68.75 |
| 4 | 4.00 | 6.75 |
| 5 | 0.25 | 1.00 |

**Official goal versus reset and E2 frame selection**

| Environment | Task | Mean hand distance, m | Mean joint RMS, rad | E2 mean selected distance, m |
| --- | ---: | ---: | ---: | ---: |
| triple | 1 | 0.2922 | 0.9659 | 0.00084 |
| triple | 2 | 0.2707 | 0.9524 | 0.00119 |
| triple | 3 | 0.2701 | 0.9465 | 0.00119 |
| triple | 4 | 0.2811 | 1.0263 | 0.00084 |
| triple | 5 | 0.2860 | 0.9191 | 0.00232 |
| scene | 1 | 0.2157 | 0.9853 | — |
| scene | 2 | 0.2205 | 0.9537 | — |
| scene | 3 | 0.2153 | 0.9055 | — |
| scene | 4 | 0.2188 | 0.9680 | — |
| scene | 5 | 0.2173 | 0.9313 | — |

[Paired contrasts](robot_eval_contrasts.csv) · [Seed metrics](robot_eval_seeds.csv) · [Task metrics](robot_eval_tasks.csv) · [Reset and selected distances](robot_eval_distances.csv) · [All episodes and E2 frames](robot_eval_episodes.csv.gz) · [Action invariance](robot_eval_invariance.csv)
