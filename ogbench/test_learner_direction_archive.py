"""Independently check the registered margin tests using only the standard library."""
import math
from statistics import mean, stdev

from test_directed_response_archive import check_close, read, two_sided_probability


def check_tests():
    values = {(int(r["seed"]), r["condition"]): float(r["C"]) for r in read("learner_direction_crl_triple.csv")}
    rows = {r["test"]: r for r in read("learner_direction_tests.csv")}
    probabilities = {}
    for label, margin in (("H3", .09), ("H4", .0875)):
        control = [values[s, "control"] for s in range(41, 49)]
        scores = control if label == "H3" else [values[s, "arm-drop-both"] - values[s, "control"] for s in range(41, 49)]
        average, error = mean(scores), stdev(scores) / math.sqrt(8)
        low, high = average - 2.3646242515927844 * error, average + 2.3646242515927844 * error
        statistic = (average - margin) / error
        tail = two_sided_probability(statistic, 7) / 2
        probability = tail if (statistic >= 0) == (label == "H3") else 1 - tail
        rule = (average >= .09 and low > 0) if label == "H3" else high < .0875
        assert (rows[label]["interval_pass"] == "True") == rule
        for field, expected in (("mean", average), ("low", low), ("high", high), ("threshold", margin), ("p", probability)):
            check_close(rows[label][field], expected)
        probabilities[label] = probability
    for label, probability in probabilities.items():
        adjusted = min(1., max(2*min(probabilities.values()), probability))
        check_close(rows[label]["holm_p"], adjusted)
        assert (rows[label]["reading"] == "supported") == (rows[label]["interval_pass"] == "True" and adjusted < .05)


if __name__ == "__main__":
    check_tests()
    print("Verified seed pairing, margins, both one-sided tests, intervals and Holm adjustment.")
