"""Report the latest OGBench evaluation and the three-checkpoint score when available."""
import csv
import sys
from statistics import mean

final_steps = (800000, 900000, 1000000)
for path in sys.argv[1:]:
    with open(path) as stream:
        scores = {int(row['step']): float(row['evaluation/overall_success']) for row in csv.DictReader(stream)}
    if not scores:
        print(path, 'awaiting evaluation')
        continue
    latest = max(scores)
    print(path, f'step {latest:,}, current success {scores[latest]:.2%}')
    if all(step in scores for step in final_steps):
        print(f'Last three evaluations, mean success {mean(scores[step] for step in final_steps):.2%}')
