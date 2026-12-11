# Robot-goal dropout development results

Seeds 9–12. Triple D = 25.67 pp. Required recovery = 12.83 pp.

| Variant | Triple gain (pp) | Triple wins | Scene gain (pp) | Pass |
|---|---:|---:|---:|---|
| robot-dropout-value | +8.40 | 4/4 | -7.17 | False |
| robot-dropout-both | +14.20 | 4/4 | -5.47 | False |

| Environment | Condition | Success % | vs. control (pp) | vs. arm-drop-both (pp) | T1 | T2 | T3 | T4 | T5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| triple | control | 3.23 | 0.00 | -25.67 | 14.33 | 1.00 | 0.83 | 0.00 | 0.00 |
| triple | arm-drop-both | 28.90 | 25.67 | 0.00 | 86.33 | 35.50 | 12.00 | 3.17 | 7.50 |
| triple | robot-dropout-value | 11.63 | 8.40 | -17.27 | 47.00 | 5.67 | 3.50 | 0.17 | 1.83 |
| triple | robot-dropout-both | 17.43 | 14.20 | -11.47 | 57.83 | 13.33 | 10.33 | 0.50 | 5.17 |
| triple | hand-drop-both | 5.13 | 1.90 | -23.77 | 22.83 | 1.17 | 1.00 | 0.00 | 0.67 |
| scene | control | 51.20 | 0.00 | 3.40 | 94.33 | 83.33 | 72.33 | 5.50 | 0.50 |
| scene | arm-drop-both | 47.80 | -3.40 | 0.00 | 90.67 | 76.33 | 66.83 | 3.83 | 1.33 |
| scene | robot-dropout-value | 44.03 | -7.17 | -3.77 | 84.17 | 66.33 | 65.33 | 2.50 | 1.83 |
| scene | robot-dropout-both | 45.73 | -5.47 | -2.07 | 87.67 | 71.00 | 61.67 | 8.00 | 0.33 |

Neither variant passed. The dropout compromise failed this development screen. Stop this line.
