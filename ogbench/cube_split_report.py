"""Collect the two preregistered arrays and render the paired development decision."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev, covariance
import sys

SEEDS = range(9, 13)
STEPS = (100000, 800000, 900000, 1000000)
ARMS = ("control", "arm-xyz-value", "arm-drop-value", "orient-drop-value")
SOURCES = {
    "double": (590346, ["arm_confirm_575186", "double_580914", "double_585075"]),
    "triple": (590348, ["triple_580921", "triple_586073"]),
}
CRITICAL = 3.182446305


def collect(runs, output):
    for task, (job, _) in SOURCES.items():
        records = []
        for seed in SEEDS:
            for arm in ARMS[2:]:
                root = runs / f"confirm-{job}" / f"seed-{seed}" / arm
                path, = root.glob(f"dummy/{task}/*/eval.csv")
                flags = json.loads(path.with_name("flags.json").read_text())
                assert flags["seed"] == seed and flags["train_steps"] == 1000000
                assert flags["env_name"] == f"cube-{task}-play-v0" and flags["eval_episodes"] == 50
                assert flags["agent"]["agent_name"] == "gciql" and flags["agent"]["alpha"] == 1
                assert flags["agent"]["expectile"] == .9 and flags["agent"]["batch_size"] == 1024
                assert f"ARM_MODE = '{arm}'" in (root / "gciql_arm.py").read_text()
                assert path.with_name("params_1000000.pkl").stat().st_size > 0
                with path.open() as stream:
                    rows = list(csv.DictReader(stream))
                assert tuple(int(row["step"]) for row in rows) == STEPS
                for row in rows:
                    values = [float(v) for k,v in row.items() if k.startswith("evaluation/task")]
                    assert len(values) == 5 and all(0 <= x <= 1 for x in values)
                    assert math.isclose(mean(values), float(row["evaluation/overall_success"]), abs_tol=1e-8)
                    records.append(dict(seed=str(seed), arm=arm, **row))
        destination = output / f"{task}_split_{job}.csv"
        if destination.exists():
            with destination.open() as stream:
                assert list(csv.DictReader(stream)) == records
        else:
            with destination.open("x") as stream:
                writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)


def interval(values, scale=1):
    center = mean(values) * scale
    margin = CRITICAL * stdev(values) * scale / math.sqrt(len(values))
    return f"{center:.2f} [{center-margin:.2f}, {center+margin:.2f}]"


def recovery(delta, gains):
    # Invert the paired t test of E[delta - fraction * gain] = 0 (Fieller).
    factor = CRITICAL ** 2 / len(gains)
    coefficient = mean(gains)**2 - factor * stdev(gains)**2
    cross = mean(gains)*mean(delta) - factor * covariance(gains, delta)
    constant = mean(delta)**2 - factor * stdev(delta)**2
    assert coefficient > 0
    radius = math.sqrt(max(0, cross**2 - coefficient*constant))
    return f"{mean(delta)/mean(gains):.2%} [{100*(cross-radius)/coefficient:.2f}, {100*(cross+radius)/coefficient:.2f}]"


def report(results):
    lines = ["## Cube screen decision", "",
             "The preregistered statistic is the ratio of mean paired gains. Each seed score averages five tasks at 800k, 900k and 1M. The 100k diagnostic is excluded. Percentages below use the same four development seeds in every cell.", "",
             "| Environment | Seed | Control | XYZ value | Arm removed | Orientation removed | G (pp) | Arm recovery | Orientation recovery |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    summary = []
    fractions = []
    for task, (job, sources) in SOURCES.items():
        scores = {}
        for source in sources + [f"{task}_split_{job}"]:
            with (results / f"{source}.csv").open() as stream:
                for row in csv.DictReader(stream):
                    if row["arm"] in ARMS and int(row["seed"]) in SEEDS:
                        scores[row["arm"], int(row["seed"]), int(row["step"])] = float(row["evaluation/overall_success"])
        assert len(scores) == len(SEEDS)*len(ARMS)*len(STEPS)
        cells = [[mean(scores[arm, seed, step] for step in STEPS[1:]) for arm in ARMS] for seed in SEEDS]
        gains = [row[1]-row[0] for row in cells]
        assert min(gains) > 0
        label = f"[{task.title()}](results/{task}_split_{job}.csv)"
        for seed, row in zip([*SEEDS, "Mean"], cells + [list(map(mean, zip(*cells)))]):
            gain = row[1]-row[0]
            numbers = " | ".join(f"{x:.2%}" for x in row)
            lines.append(f"| {label} | {seed} | {numbers} | {100*gain:.2f} | {(row[2]-row[0])/gain:.2%} | {(row[3]-row[0])/gain:.2%} |")
        ratios = []
        for index, description in [(2, "Arm"), (3, "Orientation")]:
            delta = [row[index]-row[0] for row in cells]
            ratios.append(mean(delta)/mean(gains))
            per_seed = [change/gain for change, gain in zip(delta, gains)]
            versus_xyz = [row[index]-row[1] for row in cells]
            summary.append(f"| {task.title()} | {description} | {interval(delta,100)} | {interval(versus_xyz,100)} | {recovery(delta,gains)} | {interval(per_seed,100)} |")
        fractions.append(ratios)
    lines += ["", "Paired 95% t intervals use three degrees of freedom. The recovery column in each mean row divides the mean improvement by mean G. Its interval in the next table inverts the paired t test (Fieller). The final column averages individual seed ratios and gives their paired t interval. These exploratory intervals are unadjusted. Recovery can exceed 100% or be negative.", "",
              "| Environment | Removed | Gain vs control (pp) | Gain vs XYZ (pp) | Ratio of means (%) | Mean of ratios (%) |",
              "| --- | --- | ---: | ---: | ---: | ---: |", *summary, ""]
    if all(arm >= .75 for arm, orientation in fractions):
        decision = "Arm removal recovered at least 75% in both environments. Proprioception-free critic goals qualify for consideration in a future confirmation."
    elif all(orientation > .5 and orientation > arm for arm, orientation in fractions):
        decision = "Arm removal missed the gate. Orientation removal recovered most of the gain in both environments. Stop the persistence-based selection route on Cube."
    else:
        decision = "Arm removal missed the two-environment gate. Orientation removal did not consistently explain most of the gain instead. No automatic-selection method advances."
    lines += [f"**Decision.** {decision} No fresh-seed confirmation was launched. These marginal effects can interact and are not additive shares.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    results = Path(sys.argv[1])
    if len(sys.argv) == 3:
        collect(Path(sys.argv[2]), results)
    print(report(results))
