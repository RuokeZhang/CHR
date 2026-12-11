"""Audit published pairings, intervals, Holm decisions and task-averaged gains with the standard library."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parent / "results"


def read(filename):
    with (RESULTS / filename).open() as stream:
        return list(csv.DictReader(stream))


def two_sided_probability(statistic, degrees):
    # Substitution t = sqrt(df) * cot(angle) avoids subtracting tiny tails from one.
    def integrate(limit):
        divisions = 2048
        step = limit / divisions
        values = [math.sin(index * step) ** (degrees - 1) for index in range(divisions + 1)]
        return step / 3 * (values[0] + values[-1] + 4 * sum(values[1:-1:2]) + 2 * sum(values[2:-1:2]))
    limit = math.atan2(math.sqrt(degrees), abs(statistic))
    return integrate(limit) / integrate(math.pi / 2)


def check_close(actual, expected):
    assert math.isclose(float(actual), expected, rel_tol=1e-8, abs_tol=2e-12), (actual, expected)


def check_contrasts():
    values = {(int(row["seed"]), row["condition"]): row for row in read("directed_response_triple.csv")}
    for group, seeds, critical in (("Triple confirmation", range(33, 41), 2.3646242515927844),
                                   ("Triple development", range(9, 13), 3.182446305284263)):
        contrasts = [r for r in read("directed_response_contrasts.csv") if r["group"] == group]
        assert {r["measure"] for r in contrasts} == {"A", "C"} and len(contrasts) == 2
        probabilities = []
        for row in contrasts:
            metric = row["measure"]
            gaps = [float(values[s, "arm-drop-both"][metric]) - float(values[s, "control"][metric]) for s in seeds]
            gap, error = mean(gaps), stdev(gaps) / math.sqrt(len(seeds))
            probability = two_sided_probability(gap / error, len(seeds) - 1)
            for name, expected in (("mean", gap), ("low", gap-critical*error), ("high", gap+critical*error), ("p", probability)):
                check_close(row[name], expected)
            probabilities.append(probability)
        for row, probability in zip(contrasts, probabilities):
            adjusted = min(1., max(2 * min(probabilities), probability))
            check_close(row["holm_p"], adjusted)
            supported = float(row["mean"]) >= .05 and float(row["low"]) > 0 and adjusted < .05
            reading = "supported" if supported else "opposite" if float(row["high"]) < 0 else "inconclusive"
            assert row["reading"] == reading


def check_success():
    for row in read("directed_response_environments.csv"):
        environment = row["environment"]
        start, end = map(int, row["seeds"].split("-"))
        files = RESULTS.glob(("refined_v1" if start == 33 else "confirm_v1") + "_tier*_evaluations.csv")
        scores = {}
        for file in files:
            for item in read(file.name):
                if (item["agent"] == "gciql" and item["environment"] == environment and
                    item["condition"] in ("arm-drop-both", "control") and start <= int(item["seed"]) <= end and
                    int(item["step"]) in (800000, 900000, 1000000)):
                    key = (int(item["seed"]), int(item["step"]), item["condition"])
                    assert key not in scores
                    scores[key] = mean(float(item[f"task{task}"]) for task in range(1, 6))
        differences = [scores[s, step, "arm-drop-both"] - scores[s, step, "control"]
                       for s in range(start, end + 1) for step in (800000, 900000, 1000000)]
        check_close(row["success_gain_pp"], 100 * mean(differences))


if __name__ == "__main__":
    check_contrasts()
    check_success()
    print("Verified paired intervals, both Holm families, readings and all four archived success gaps.")
