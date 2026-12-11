### Archived-checkpoint results

**Primary validation reading.** Raw P1 was opposite, reference-normalised P1 was inconclusive, and P2 was opposite. P1 is unresolved. The primary and reference-normalised readings did not jointly establish a direction.

Ratios below are geometric means of eight seed-paired ratios. Intervals are two-sided 95% t intervals in natural-log units. Every official-set comparison is descriptive. Its direction labels apply the validation rule for reference.

| Set | Log contrast | Mean | 95% interval | Geometric ratio | Direction |
| --- | --- | ---: | --- | ---: | --- |
| validation | P1 | 0.0639 | [0.0382, 0.0896] | 1.0660 | opposite |
| validation | P1_normalized | 0.0076 | [-0.0243, 0.0395] | 1.0076 | inconclusive |
| validation | P2 | -0.3650 | [-0.3836, -0.3464] | 0.6942 | opposite |
| validation | value_over_control | 0.0356 | [-0.0027, 0.0739] | 1.0362 | descriptive |
| validation | value_over_both | 0.0995 | [0.0681, 0.1309] | 1.1046 | descriptive |
| official | P1 | 0.1418 | [-0.0557, 0.3394] | 1.1524 | inconclusive |
| official | P1_normalized | -0.2968 | [-0.4429, -0.1507] | 0.7432 | supported |
| official | P2 | -0.1438 | [-0.2261, -0.0615] | 0.8661 | opposite |
| official | value_over_control | -0.0197 | [-0.1871, 0.1477] | 0.9805 | descriptive |
| official | value_over_both | 0.1221 | [-0.0460, 0.2903] | 1.1299 | descriptive |

P1 compares cube sensitivity in control to arm-drop-both. P1_normalized first divides each cube sensitivity by its own full-goal replacement sensitivity. P2 compares hand to cube within control. The two value-only contrasts use cube sensitivity.

| Input set | Actor condition | Mean D cube | Mean D hand | Mean D reference | Cube XY cosine | Hand XY cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| validation | control | 0.0374 | 0.0260 | 0.0980 | 0.0021 | 0.2436 |
| validation | arm-drop-value | 0.0388 | 0.0077 | 0.0995 | 0.1145 | 0.1355 |
| validation | arm-drop-both | 0.0351 | 0.0000 | 0.0927 | 0.1434 | undefined |
| official | control | 0.0126 | 0.0109 | 0.1755 | -0.1680 | 0.1936 |
| official | arm-drop-value | 0.0124 | 0.0075 | 0.1558 | -0.1464 | 0.1300 |
| official | arm-drop-both | 0.0111 | 0.0000 | 0.1133 | -0.1613 | undefined |

The means in this table weight checkpoints equally. A positive cosine indicates that the translation response points along the applied shift. All five action dimensions were exactly invariant to the hand shift for every retained pair and every arm-drop-both checkpoint. The corresponding hand cosine has a zero denominator.

| Set | Lag (validation) or task (official) | Retained | Total | Coverage |
| --- | --- | ---: | ---: | ---: |
| validation | all | 20726 | 24000 | 86.36% |
| validation | 10 | 2191 | 4800 | 45.65% |
| validation | 50 | 4265 | 4800 | 88.85% |
| validation | 100 | 4712 | 4800 | 98.17% |
| validation | 200 | 4760 | 4800 | 99.17% |
| validation | 400 | 4798 | 4800 | 99.96% |
| official | all | 100 | 100 | 100.00% |
| official | 1 | 20 | 20 | 100.00% |
| official | 2 | 20 | 20 | 100.00% |
| official | 3 | 20 | 20 | 100.00% |
| official | 4 | 20 | 20 | 100.00% |
| official | 5 | 20 | 20 | 100.00% |

**Validation sensitivity by training seed**

| Seed | Condition | D cube | D hand | D reference | Cube cosine (n) | Hand cosine (n) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 17 | control | 0.0367 | 0.0243 | 0.0972 | 0.0084 (20715) | 0.2561 (20713) |
| 17 | arm-drop-value | 0.0384 | 0.0060 | 0.0993 | 0.1212 (20681) | 0.1173 (20680) |
| 17 | arm-drop-both | 0.0342 | 0.0000 | 0.0909 | 0.1331 (20716) | undefined (0) |
| 18 | control | 0.0371 | 0.0266 | 0.0965 | 0.0159 (20702) | 0.2387 (20703) |
| 18 | arm-drop-value | 0.0377 | 0.0087 | 0.0980 | 0.1358 (20690) | 0.0523 (20692) |
| 18 | arm-drop-both | 0.0347 | 0.0000 | 0.0930 | 0.1598 (20687) | undefined (0) |
| 19 | control | 0.0376 | 0.0259 | 0.0996 | -0.0036 (20697) | 0.2125 (20699) |
| 19 | arm-drop-value | 0.0399 | 0.0103 | 0.0991 | 0.1100 (20702) | 0.1798 (20701) |
| 19 | arm-drop-both | 0.0353 | 0.0000 | 0.0946 | 0.1397 (20711) | undefined (0) |
| 20 | control | 0.0375 | 0.0259 | 0.0978 | -0.0038 (20696) | 0.2691 (20694) |
| 20 | arm-drop-value | 0.0390 | 0.0065 | 0.0992 | 0.1301 (20707) | 0.1692 (20707) |
| 20 | arm-drop-both | 0.0373 | 0.0000 | 0.0928 | 0.1590 (20677) | undefined (0) |
| 21 | control | 0.0379 | 0.0264 | 0.0976 | 0.0068 (20707) | 0.2369 (20706) |
| 21 | arm-drop-value | 0.0383 | 0.0055 | 0.1007 | 0.0950 (20706) | 0.1517 (20706) |
| 21 | arm-drop-both | 0.0353 | 0.0000 | 0.0958 | 0.1233 (20712) | undefined (0) |
| 22 | control | 0.0366 | 0.0255 | 0.0963 | -0.0123 (20700) | 0.2352 (20700) |
| 22 | arm-drop-value | 0.0396 | 0.0089 | 0.1024 | 0.0980 (20699) | 0.1533 (20696) |
| 22 | arm-drop-both | 0.0339 | 0.0000 | 0.0937 | 0.1410 (20708) | undefined (0) |
| 23 | control | 0.0387 | 0.0272 | 0.0997 | -0.0162 (20706) | 0.2758 (20706) |
| 23 | arm-drop-value | 0.0366 | 0.0044 | 0.1000 | 0.1204 (20712) | 0.1521 (20711) |
| 23 | arm-drop-both | 0.0344 | 0.0000 | 0.0902 | 0.1420 (20709) | undefined (0) |
| 24 | control | 0.0372 | 0.0259 | 0.0994 | 0.0212 (20702) | 0.2246 (20704) |
| 24 | arm-drop-value | 0.0406 | 0.0113 | 0.0969 | 0.1051 (20696) | 0.1083 (20697) |
| 24 | arm-drop-both | 0.0356 | 0.0000 | 0.0904 | 0.1492 (20687) | undefined (0) |

**Official sensitivity by training seed**

| Seed | Condition | D cube | D hand | D reference | Cube cosine (n) | Hand cosine (n) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 17 | control | 0.0131 | 0.0102 | 0.1588 | -0.1759 (100) | 0.2375 (100) |
| 17 | arm-drop-value | 0.0110 | 0.0065 | 0.1812 | -0.1471 (100) | 0.2044 (100) |
| 17 | arm-drop-both | 0.0111 | 0.0000 | 0.1101 | -0.1665 (100) | undefined (0) |
| 18 | control | 0.0134 | 0.0108 | 0.1838 | -0.0735 (100) | 0.1753 (100) |
| 18 | arm-drop-value | 0.0106 | 0.0074 | 0.1398 | -0.2956 (100) | 0.1458 (100) |
| 18 | arm-drop-both | 0.0095 | 0.0000 | 0.1087 | -0.0740 (100) | undefined (0) |
| 19 | control | 0.0128 | 0.0109 | 0.1717 | -0.1564 (100) | 0.0589 (100) |
| 19 | arm-drop-value | 0.0131 | 0.0092 | 0.1314 | -0.1729 (100) | 0.0810 (100) |
| 19 | arm-drop-both | 0.0079 | 0.0000 | 0.0949 | -0.2444 (100) | undefined (0) |
| 20 | control | 0.0119 | 0.0092 | 0.1654 | -0.1712 (100) | 0.2178 (100) |
| 20 | arm-drop-value | 0.0134 | 0.0069 | 0.1388 | -0.0292 (100) | 0.1895 (100) |
| 20 | arm-drop-both | 0.0142 | 0.0000 | 0.1125 | -0.1711 (100) | undefined (0) |
| 21 | control | 0.0113 | 0.0100 | 0.1859 | -0.1652 (100) | 0.0938 (100) |
| 21 | arm-drop-value | 0.0138 | 0.0074 | 0.1816 | 0.0222 (100) | 0.1186 (100) |
| 21 | arm-drop-both | 0.0119 | 0.0000 | 0.1228 | -0.2012 (100) | undefined (0) |
| 22 | control | 0.0118 | 0.0119 | 0.1859 | -0.2005 (100) | 0.2379 (100) |
| 22 | arm-drop-value | 0.0155 | 0.0096 | 0.1712 | -0.2958 (100) | 0.0667 (100) |
| 22 | arm-drop-both | 0.0116 | 0.0000 | 0.1229 | -0.1104 (100) | undefined (0) |
| 23 | control | 0.0130 | 0.0115 | 0.1853 | -0.2041 (100) | 0.1265 (100) |
| 23 | arm-drop-value | 0.0101 | 0.0054 | 0.1595 | -0.0837 (100) | 0.1344 (100) |
| 23 | arm-drop-both | 0.0090 | 0.0000 | 0.1169 | -0.1365 (100) | undefined (0) |
| 24 | control | 0.0130 | 0.0127 | 0.1672 | -0.1976 (100) | 0.4014 (100) |
| 24 | arm-drop-value | 0.0118 | 0.0077 | 0.1431 | -0.1686 (100) | 0.0996 (100) |
| 24 | arm-drop-both | 0.0134 | 0.0000 | 0.1179 | -0.1859 (100) | undefined (0) |

The conditional action responses describe the archived policies. They do not establish which training signals caused these differences.

[Unrounded seed measurements](actor_sensitivity_seeds.csv) · [Seed log ratios](actor_sensitivity_paired_seeds.csv) · [Paired intervals](actor_sensitivity_contrasts.csv) · [Coverage](actor_sensitivity_coverage.csv) · [Shared perturbation schedule](actor_sensitivity_schedule.npz)
