"""Rebuild the cross-learner direction tables from the frozen-checkpoint archive."""
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t, ttest_1samp

from confirm_report import read_csv, require, write_once

RESULTS = Path("results")
CONDITIONS = ("control", "arm-drop-value", "arm-drop-both")
GROUPS = (("crl", "triple"), ("crl", "scene"), ("gcivl", "triple"))


def estimate(values):
    average = mean(values)
    radius = t.ppf(.975, len(values) - 1) * stdev(values) / len(values)**.5
    return average, average-radius, average+radius


def primary(data):
    control = [float(data[s, "control"]["C"]) for s in range(41, 49)]
    gaps = [float(data[s, "arm-drop-both"]["C"]) - base for s, base in zip(range(41, 49), control)]
    tests = []
    for label, values, threshold, alternative in (("H3", control, .09, "greater"), ("H4", gaps, .0875, "less")):
        average, low, high = estimate(values)
        interval_pass = (average >= threshold and low > 0) if label == "H3" else high < threshold
        tests.append(dict(test=label, n=len(values), mean=average, low=low, high=high, threshold=threshold,
                          alternative=alternative, interval_pass=interval_pass,
                          p=float(ttest_1samp(values, threshold, alternative=alternative).pvalue)))
    first, second = sorted(tests, key=lambda r: r["p"])
    first["holm_p"] = min(1., 2 * first["p"])
    second["holm_p"] = max(first["holm_p"], second["p"])
    for row in tests:
        if row["interval_pass"] and row["holm_p"] < .05:
            row["reading"] = "supported"
        elif row["test"] == "H4" and row["low"] < row["threshold"]:
            row["reading"] = "inconclusive"
        elif row["test"] == "H3" and row["high"] >= row["threshold"]:
            row["reading"] = "inconclusive"
        else:
            row["reading"] = "not supported"
    return tests


def build():
    inventory = {(r["learner"], r["environment"], int(r["seed"]), r["condition"]): r["sha256"]
                 for r in read_csv(RESULTS / "learner_direction_inventory.csv") if r["status"] == "verified"}
    require(len(inventory) == len(set(inventory.values())) == 64, "verified files")
    data = {}
    stats = []
    for learner, env in GROUPS:
        conditions = CONDITIONS[:2] if learner == "gcivl" else CONDITIONS
        seeds = range(17, 25) if learner == "gcivl" else range(41, 49)
        rows = read_csv(RESULTS / f"learner_direction_{learner}_{env}.csv")
        group = {(int(r["seed"]), r["condition"]): r for r in rows}
        require(len(rows) == len(group) and set(group) == {(s, c) for s in seeds for c in conditions}, (learner, env))
        for (seed, condition), r in group.items():
            require(r["sha256"] == inventory[learner, env, seed, condition], r)
            require((int(r["total"]), int(r["eligible"])) == ((24000, 20726) if env == "triple" else (8000, 4674)), r)
            for metric in ("A", "C"):
                if metric == "C" and learner == "gcivl":
                    require(r["C"] == r["C_nonzero"] == "", r)
                else:
                    require(abs(float(r[metric])) <= 1. and 0 < int(r[metric+"_nonzero"]) <= int(r["eligible"]), r)
        data[learner, env] = group
        for condition in conditions:
            for metric in (("A",) if learner == "gcivl" else ("A", "C")):
                selected = [group[s, condition] for s in seeds]
                average, low, high = estimate([float(r[metric]) for r in selected])
                counts = [int(r[metric+"_nonzero"]) for r in selected]
                stats.append(dict(learner=learner, environment=env, condition=condition, measure=metric, n=len(selected),
                                  mean=average, low=low, high=high, eligible=int(selected[0]["eligible"]),
                                  nonzero_min=min(counts), nonzero_max=max(counts)))
    write_once(RESULTS/"learner_direction_means.csv", stats)
    tests = primary(data["crl", "triple"])
    write_once(RESULTS/"learner_direction_tests.csv", tests)
    lines = ["### Cross-learner direction results", "",
             "| CRL Triple test | Estimate | Two-sided 95% t interval | Estimate/interval rule | One-sided p | Holm p | Reading |",
             "|---|---:|---:|---|---:|---:|---|"]
    for row in tests:
        label = "H3, control C" if row["test"] == "H3" else "H4, paired C(both) − C(control)"
        rule = "passes" if row["interval_pass"] else "does not pass"
        lines.append(f"| {label} | {row['mean']:+.4f} | [{row['low']:+.4f}, {row['high']:+.4f}] | {rule} | {row['p']:.5g} | {row['holm_p']:.5g} | {row['reading']} |")
    lines += ["", "The tests use eight seed estimates on identical perturbations. The p values test the registered margins of 0.09 and 0.0875. C measures the local change in the critic’s action gradient when a cube goal moves.",
              "", "#### Descriptive comparisons", "",
              "| Environment | Learner | Seeds | Control A | Both A | A gap | Control C | Both C | C gap | Both − control success (pp) |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    context = {r["environment"]: r for r in read_csv(RESULTS/"directed_response_environments.csv")}
    success = {r["environment"]: float(r["mean_pp"])
               for name in ("primary", "secondary") for r in read_csv(RESULTS/f"crl_v1_tier1_{name}.csv")
               if r["reference"] == "control" and r["condition"] == "arm-drop-both"}
    for env in ("triple", "scene"):
        for learner in ("gciql", "crl"):
            if learner == "gciql":
                r = context[env]
                metrics = [float(r[field]) for field in ("A_control", "A_both", "A_gap", "C_control", "C_both", "C_gap")]
                seeds, gain = r["seeds"], float(r["success_gain_pp"])
            else:
                metrics = []
                for metric in ("A", "C"):
                    control, both = [mean(float(data[learner,env][s,c][metric]) for s in range(41,49))
                                     for c in ("control","arm-drop-both")]
                    metrics.extend((control, both, both-control))
                seeds, gain = "41–48", success[env]
            lines.append(f"| {env.title()} | {learner.upper()} | {seeds} | " + " | ".join(f"{v:+.4f}" for v in metrics) + f" | {gain:+.2f} |")
    lines += ["", "Success differences come from the archived task evaluations. GCIQL and CRL use different seed sets. Their comparison is unpaired. CRL Scene is descriptive.", "",
              "| Learner | Environment | Condition | Measure | Seed mean [95% t interval] | Nonzero anchors per seed / eligible |",
              "|---|---|---|---|---:|---:|"]
    for r in stats:
        lines.append(f"| {r['learner'].upper()} | {r['environment'].title()} | {r['condition']} | {r['measure']} | {r['mean']:.4f} [{r['low']:.4f}, {r['high']:.4f}] | {r['nonzero_min']}–{r['nonzero_max']} / {r['eligible']} |")
    lines += ["", "Triple retained 20,726 of 24,000 candidate anchors. Scene retained 4,674 of 8,000. GCIVL supplies A only. Its value-only actor continues to receive the full goal.", "", "#### Per-seed direction measures"]
    for learner, env in GROUPS:
        group = data[learner, env]
        conditions = CONDITIONS[:2] if learner == "gcivl" else CONDITIONS
        label = "A" if learner == "gcivl" else "A / C"
        lines += ["", f"**{learner.upper()} {env.title()}** · [Full precision and coverage](results/learner_direction_{learner}_{env}.csv)", "",
                  "| Seed | " + " | ".join(f"{c} ({label})" for c in conditions) + " |", "|---:|" + "---:|"*len(conditions)]
        for seed in sorted({s for s, _ in group}):
            cells = []
            for condition in conditions:
                r = group[seed, condition]
                cells.append(f"{float(r['A']):.4f}" + (f" / {float(r['C']):.4f}" if r["C"] else ""))
            lines.append(f"| {seed} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(build(), end="")
