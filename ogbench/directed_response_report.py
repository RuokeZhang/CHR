"""Rebuild the registered paired tests and descriptive tables from archived measurements."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import t, ttest_rel

from confirm_report import read_csv, require, write_once

RESULTS = Path("results")
CONDITIONS = ("control", "arm-drop-value", "arm-drop-both")
GROUPS = (
    ("Triple confirmation", "triple", range(33, 41)),
    ("Triple development", "triple", range(9, 13)),
    ("Double", "double", range(17, 25)),
    ("Scene", "scene", range(17, 25)),
    ("Puzzle 4×4", "puzzle-4x4", range(17, 25)),
)


def paired(values, environment, seeds, measure, left, right):
    first, second = [np.array([float(values[environment, seed, condition][measure]) for seed in seeds])
                     for condition in (left, right)]
    deltas = first - second
    gap = deltas.mean()
    half = t.ppf(.975, len(seeds) - 1) * deltas.std(ddof=1) / np.sqrt(len(seeds))
    return dict(mean=gap, low=gap-half, high=gap+half, p=float(ttest_rel(first, second).pvalue))


def tests(values, environment, seeds):
    contrasts = {metric: paired(values, environment, seeds, metric, "arm-drop-both", "control") for metric in ("A", "C")}
    smaller, larger = sorted(contrasts.values(), key=lambda row: row["p"])
    smaller["holm_p"] = min(1., 2 * smaller["p"])
    larger["holm_p"] = max(smaller["holm_p"], larger["p"])
    for row in contrasts.values():
        if row["mean"] >= .05 and row["low"] > 0 and row["holm_p"] < .05:
            row["reading"] = "supported"
        elif row["high"] < 0:
            row["reading"] = "opposite"
        else:
            row["reading"] = "inconclusive"
    return contrasts


def gains(inventory):
    matched = defaultdict(dict)
    files = [*RESULTS.glob("refined_v1_tier*_evaluations.csv"), *RESULTS.glob("confirm_v1_tier*_evaluations.csv")]
    for path in files:
        for row in read_csv(path):
            key = row["environment"], int(row["seed"]), row["condition"]
            step = int(row["step"])
            if key in inventory and row["agent"] == "gciql" and row["job"] == inventory[key]["job"] and step in (800000, 900000, 1000000):
                require(step not in matched[key], key)
                matched[key][step] = float(row["overall"])
    for key, entries in matched.items():
        require(len(entries) == 3, key)
    return {key: 100 * mean(entries.values()) for key, entries in matched.items()}


def build():
    def key(row):
        return row["environment"], int(row["seed"]), row["condition"]
    inventory = {key(r): r for r in read_csv(RESULTS / "directed_response_inventory.csv") if r["status"] == "verified"}
    rows = [r for env in ("triple", "double", "scene", "puzzle-4x4") for r in read_csv(RESULTS / f"directed_response_{env}.csv")]
    values = {key(r): r for r in rows}
    require(values.keys() == inventory.keys() and len(values) == len(rows) == 100, "checkpoint completeness")
    for k, r in values.items():
        require(r["sha256"] == inventory[k]["sha256"], k)
        for metric in ("A", "C"):
            require(abs(float(r[metric])) <= 1 and 0 < int(r[metric+"_nonzero"]) <= int(r["eligible"]) <= int(r["total"]), k)
    success = gains(inventory)
    stat_rows, decisions = [], {}
    text = ["### Independent direction results", "",
            "| Triple set | Measure (both minus control) | Paired mean | 95% paired t interval | Two-sided p | Holm p | Reading |",
            "|---|---|---:|---:|---:|---:|---|"]
    for group, env, seeds in GROUPS[:2]:
        contrast = tests(values, env, seeds)
        for metric, r in contrast.items():
            stat_rows.append(dict(group=group, measure=metric, pairs=len(seeds), **r))
            text.append(f"| {group} | {metric} | {r['mean']:+.4f} | [{r['low']:+.4f}, {r['high']:+.4f}] | {r['p']:.4g} | {r['holm_p']:.4g} | {r['reading']} |")
        decisions[group] = tuple(r["reading"] == "supported" for r in contrast.values())
    write_once(RESULTS / "directed_response_contrasts.csv", stat_rows)
    readings = {(True, True): "H1 and H2 are supported. Masking the arm goal during training is associated with more directed responses to the cube shift in both the actor and the critic’s local action gradient.",
                (True, False): "Only H1 is supported. The actor-side direction pattern replicates without critic-side support.",
                (False, True): "Only H2 is supported. The critic’s direction pattern meets the registered criterion. The actor-side pattern fails to replicate under that criterion.",
                (False, False): "Neither H1 nor H2 is supported. The direction pattern selected on Triple 17–24 fails to replicate under the registered criteria."}
    text[2:2] = [readings[decisions[GROUPS[0][0]]], ""]
    text += ["", "A and C are mean cosines. Positive values indicate alignment with the perturbation. The seed is the unit of inference. Development results use a separate two-test Holm family. These comparisons cannot establish a training mechanism.", "",
             "#### Cross-environment comparison", "",
             "| Environment | Seeds | Control A | Both A | A gap | Control C | Both C | C gap | Confirmed success gain (pp) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    descriptive = []
    for group, env, seeds in GROUPS:
        if group == "Triple development":
            continue
        series = {m: [mean(float(values[env, s, c][m]) for s in seeds) for c in ("control", "arm-drop-both")] for m in ("A", "C")}
        gain = mean(success[env, s, "arm-drop-both"] - success[env, s, "control"] for s in seeds)
        actor, critic = series["A"], series["C"]
        descriptive.append(dict(environment=env, seeds=f"{seeds.start}-{seeds.stop-1}", A_control=actor[0], A_both=actor[1], A_gap=actor[1]-actor[0],
                                C_control=critic[0], C_both=critic[1], C_gap=critic[1]-critic[0], success_gain_pp=gain))
        text.append(f"| {group} | {seeds.start}–{seeds.stop-1} | {actor[0]:.4f} | {actor[1]:.4f} | {actor[1]-actor[0]:+.4f} | {critic[0]:.4f} | {critic[1]:.4f} | {critic[1]-critic[0]:+.4f} | {gain:+.2f} |")
    write_once(RESULTS/"directed_response_environments.csv", descriptive)
    text += ["", "The success differences use archived evaluations on the listed seed pairs. Puzzle uses the direction from the hand to a toggled button. The other environments use a translated cube goal. These four comparisons are descriptive.", "",
             "#### Value-only contrasts", "", "Paired mean differences on the available seed sets. The first two columns compare value-only with control. The last two compare value-only with both.", "",
             "| Set | A vs control | C vs control | A vs both | C vs both |", "|---|---:|---:|---:|---:|"]
    for group, env, seeds in GROUPS:
        if (env, seeds.start, "arm-drop-value") in values:
            gaps = [paired(values, env, seeds, m, "arm-drop-value", c)["mean"] for c in ("control", "arm-drop-both") for m in ("A", "C")]
            text.append(f"| {group} | " + " | ".join(f"{v:+.4f}" for v in gaps) + " |")
        else:
            text.append(f"| {group} | — | — | — | — |")
    text += ["", "The eight primary Triple value-only checkpoints were unavailable.", "", "#### Anchor coverage", "",
             "Nonzero counts are ranges across checkpoints. Each reported cosine averages only the anchors with a defined XY direction.", "",
             "| Set | Eligible / total | Nonzero actor change | Nonzero critic change |",
             "|---|---:|---:|---:|"]
    for group, env, seeds in GROUPS:
        group_rows = [r for (e, s, _), r in values.items() if e == env and s in seeds]
        (coverage,) = {(r["eligible"], r["total"]) for r in group_rows}
        counts = [[int(r[m+"_nonzero"]) for r in group_rows] for m in ("A", "C")]
        text.append(f"| {group} | {coverage[0]} / {coverage[1]} | " + " | ".join(f"{min(c)}–{max(c)}" for c in counts) + " |")
    text += ["", "#### Per-seed direction measures", "", "Each entry gives A / C. Full-precision measures, eligible and nonzero counts, and checkpoint hashes are in the linked seed tables."]
    for group, env, seeds in GROUPS:
        text += ["", f"**{group}** · [Seed measurements](results/directed_response_{env}.csv)", "",
                 "| Seed | Control A / C | Value-only A / C | Both A / C |", "|---:|---:|---:|---:|"]
        for seed in seeds:
            cells = []
            for condition in CONDITIONS:
                row = values.get((env, seed, condition))
                cells.append(f"{float(row['A']):.4f} / {float(row['C']):.4f}" if row else "—")
            text.append(f"| {seed} | " + " | ".join(cells) + " |")
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    print(build(), end="")
