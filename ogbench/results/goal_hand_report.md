### Goal-hand relevance results

- validation Scene minus Triple 10 cm proximity: -17.16 pp [-19.08, -15.26]. Direction: opposite.
- Triple first minus last distance: 12.81 cm [12.27, 13.33]. A2 direction supported; estimate reaches the 4 cm cube tolerance.
- validation within_10cm ranking: scene, puzzle-4x4, cube-triple, cube-double (rank correlation -0.40).
- validation objects ranking: puzzle-4x4, scene, cube-triple, cube-double (rank correlation 0.00).
- validation A3: neither ranking matched.
- official Scene minus Triple 10 cm proximity: +3.00 pp [+0.00, +7.00]. Direction: inconclusive.
- official within_10cm ranking: cube-triple, cube-double, scene, puzzle-4x4 (rank correlation 0.21).
- official objects ranking: puzzle-4x4, cube-triple, scene, cube-double (rank correlation 0.60).
- official A3: neither ranking matched.

| Source | Environment | Changed objects | Hand within 5 cm | Hand within 10 cm | Nearest changed object (cm) | First / last (cm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| validation | cube-double | 1.39 [1.36, 1.41] | 59.94 [58.73, 61.12] | 66.88 [65.64, 68.14] | 7.55 [7.22, 7.89] | 18.68 [17.75, 19.66] / 7.14 [6.68, 7.62] |
| validation | cube-triple | 1.62 [1.59, 1.64] | 57.22 [56.48, 57.94] | 64.53 [63.85, 65.20] | 8.05 [7.88, 8.21] | 20.41 [19.89, 20.94] / 7.60 [7.34, 7.87] |
| validation | scene | 1.91 [1.84, 1.97] | 38.11 [36.22, 40.06] | 47.38 [45.58, 49.20] | 12.04 [11.51, 12.58] | 23.03 [22.15, 23.86] / 13.45 [12.83, 14.09] |
| validation | puzzle-4x4 | 6.79 [6.70, 6.88] | 19.42 [18.50, 20.34] | 59.50 [58.20, 60.83] | 9.01 [8.88, 9.15] | 19.89 [19.65, 20.14] / 15.03 [14.82, 15.24] |
| official | cube-double | 1.80 [1.80, 1.80] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 31.29 [30.01, 32.61] | unobserved |
| official | cube-triple | 2.60 [2.60, 2.60] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 29.87 [28.56, 31.23] | unobserved |
| official | scene | 2.40 [2.40, 2.40] | 0.00 [0.00, 0.00] | 3.00 [0.00, 7.00] | 23.91 [22.48, 25.28] | unobserved |
| official | puzzle-4x4 | 8.60 [8.60, 8.60] | 3.00 [0.00, 7.00] | 31.00 [23.00, 40.00] | 12.24 [11.53, 12.92] | unobserved |

Proximity columns are percentages of all pairs. Distances condition on a changed object; temporal order requires at least two. Official endpoints do not identify order. Intervals resample episodes. The four-environment ranking is descriptive. The summary includes individual official tasks, change-conditional fractions, simultaneous extrema, and eligible denominators.

[Summary and per-task intervals](results/goal_hand_summary.csv) · [Per-pair measurements](results/goal_hand_pairs.csv.gz)
