"""Usage: python3 paired.py CONTROL_ARM TREATMENT_ARM CSV [CSV ...]

Prints, for every step where all eight seeds have both arms, the mean overall success of each arm and the
treatment-minus-control difference paired by training seed, with a 95% paired t interval.
"""
import csv
import math
import statistics
import sys

T_CRITICAL_SEVEN_DEGREES = 2.365
control_arm, treatment_arm = sys.argv[1:3]
success = {}
for path in sys.argv[3:]:
    with open(path) as stream:
        for row in csv.DictReader(stream):
            success[(row['arm'], int(row['seed']), int(row['step']))] = 100 * float(row['evaluation/overall_success'])

seeds = range(1, 9)
for step in sorted({step for _, _, step in success}):
    if any((arm, seed, step) not in success for arm in (control_arm, treatment_arm) for seed in seeds):
        continue
    control = [success[(control_arm, seed, step)] for seed in seeds]
    treatment = [success[(treatment_arm, seed, step)] for seed in seeds]
    differences = [treated - untreated for untreated, treated in zip(control, treatment)]
    mean_difference = statistics.mean(differences)
    half_width = T_CRITICAL_SEVEN_DEGREES * statistics.stdev(differences) / math.sqrt(len(differences))
    wins = sum(difference > 0 for difference in differences)
    losses = sum(difference < 0 for difference in differences)
    print(f'{step:>7} {control_arm} {statistics.mean(control):5.2f} {treatment_arm} {statistics.mean(treatment):5.2f} '
          f'difference {mean_difference:+.2f} ({mean_difference - half_width:+.2f}, {mean_difference + half_width:+.2f}) '
          f'wins/ties/losses {wins}/{len(differences) - wins - losses}/{losses}')
