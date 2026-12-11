"""Seed-paired inference and descriptive summaries for the actor-sensitivity registration."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from confirm_report import read_csv, require, write_once

SEEDS = range(17,25)
CONDITIONS = ("control","arm-drop-value","arm-drop-both")
SETS = ("validation","official")
RESULTS = Path("results")


def log_ratio(a,b):
    return math.log(a)-math.log(b) if a>0 and b>0 else None


def contrast(values, direction):
    if any(v is None for v in values):
        return dict(mean="",low="",high="",geometric_ratio="",reading="undefined")
    center = mean(values)
    half = t.ppf(.975,7)*stdev(values)/math.sqrt(8)
    low,high = center-half,center+half
    reading = "inconclusive"
    if direction=="descriptive":
        reading = "descriptive"
    elif (high<0 and direction=="below") or (low>0 and direction=="above"):
        reading = "supported"
    elif low>0 or high<0:
        reading = "opposite"
    return dict(mean=center,low=low,high=high,geometric_ratio=math.exp(center),reading=reading)


def format_number(value, precision=4):
    return f"{value:.{precision}f}" if value!="" else "undefined"


def summarize():
    rows = read_csv(RESULTS/"actor_sensitivity_seeds.csv")
    coverage = read_csv(RESULTS/"actor_sensitivity_coverage.csv")
    data = {(r["input_set"],r["condition"],int(r["seed"])):r for r in rows}
    require(len(data)==len(rows)==48,"24 checkpoints, two input sets")
    for name in SETS:
        total, = [r for r in coverage if r["input_set"]==name and r["group"]=="all"]
        parts = [r for r in coverage if r["input_set"]==name and r["group"]!="all"]
        require(sum(int(r["retained"]) for r in parts)==int(total["retained"])
                and sum(int(r["total"]) for r in parts)==int(total["total"]), "coverage")
        for condition in CONDITIONS:
            for seed in SEEDS:
                r = data[name,condition,seed]
                require(int(r["anchors"])==int(total["retained"]) and
                        all(float(r[f"d_{metric}"])>=0 and math.isfinite(float(r[f"d_{metric}"]))
                            for metric in ("cube","hand","reference")),r)
                require(r["checkpoint_sha256"]==data["validation",condition,seed]["checkpoint_sha256"],r)
                for cue in ("cube","hand"):
                    n = int(r[f"{cue}_cosine_n"])
                    v = r[f"{cue}_cosine"]
                    require(0<=n<=int(r["anchors"]) and ((n==0 and v=="") or
                            (n>0 and abs(float(v))<=1+1e-12)), r)
                if condition=="arm-drop-both":
                    require(float(r["d_hand"])==0 and int(r["hand_cosine_n"])==0,r)
    seed_contrasts,summary,means = [],[],[]
    for name in SETS:
        for condition in CONDITIONS:
            group = [data[name,condition,s] for s in SEEDS]
            info=dict(input_set=name,condition=condition)
            for metric in ("d_cube","d_hand","d_reference","cube_cosine","hand_cosine"):
                values=[float(r[metric]) for r in group if r[metric]!=""]
                info[metric]=mean(values) if values else ""
            means.append(info)
        for seed in SEEDS:
            ctrl,value,both = [data[name,c,seed] for c in CONDITIONS]
            cube_ctrl,cube_value,cube_both = [float(r["d_cube"]) for r in (ctrl,value,both)]
            raw=log_ratio(cube_ctrl,cube_both)
            ref=log_ratio(float(ctrl["d_reference"]),float(both["d_reference"]))
            seed_contrasts.append(dict(input_set=name,seed=seed,P1=raw,
                 P1_normalized=raw-ref if raw is not None and ref is not None else None,
                 P2=log_ratio(float(ctrl["d_hand"]),cube_ctrl),
                 value_over_control=log_ratio(cube_value,cube_ctrl),value_over_both=log_ratio(cube_value,cube_both)))
        for label,direction in (("P1","below"),("P1_normalized","below"),("P2","above"),
                                ("value_over_control","descriptive"),("value_over_both","descriptive")):
            values=[r[label] for r in seed_contrasts if r["input_set"]==name]
            summary.append(dict(input_set=name,contrast=label,**contrast(values,direction)))
    write_once(RESULTS/"actor_sensitivity_paired_seeds.csv",seed_contrasts)
    write_once(RESULTS/"actor_sensitivity_contrasts.csv",summary)
    write_once(RESULTS/"actor_sensitivity_means.csv",means)
    p1,robust,p2 = [r["reading"] for r in summary[:3]]
    if "undefined" in (p1,robust) or p1!=robust:
        conclusion="P1 is unresolved. The primary and reference-normalised readings did not jointly establish a direction."
    elif p1=="supported" and p2=="supported":
        conclusion="P1 and P2 together support the shortcut account on the registered validation pairs."
    elif p1=="supported":
        conclusion="P1 supports under-learning of cube goals in the full-goal actor. P2 did not establish hand substitution."
    elif p1=="opposite":
        conclusion="P1 points in the opposite direction, which counts against the shortcut account."
    elif p2=="supported":
        conclusion="Only P2 is supported. The control actor is more sensitive to the hand shift, while P1 leaves cube under-learning unresolved."
    else:
        conclusion="Neither prediction is supported, which counts against the registered shortcut account."
    lines=["### Archived-checkpoint results","",
           f"**Primary validation reading.** Raw P1 was {p1}, reference-normalised P1 was {robust}, and P2 was {p2}. {conclusion}",
           "", "Ratios below are geometric means of eight seed-paired ratios. Intervals are two-sided 95% t intervals in natural-log units. "
           "Every official-set comparison is descriptive. Its direction labels apply the validation rule for reference.",
           "", "| Set | Log contrast | Mean | 95% interval | Geometric ratio | Direction |","| --- | --- | ---: | --- | ---: | --- |"]
    for r in summary:
        lines.append(f'| {r["input_set"]} | {r["contrast"]} | {format_number(r["mean"])} | '
                     f'[{format_number(r["low"])}, {format_number(r["high"])}] | {format_number(r["geometric_ratio"])} | {r["reading"]} |')
    lines+=["","P1 compares cube sensitivity in control to arm-drop-both. P1_normalized first divides each cube sensitivity by its own full-goal replacement sensitivity. P2 compares hand to cube within control. The two value-only contrasts use cube sensitivity.",
            "", "| Input set | Actor condition | Mean D cube | Mean D hand | Mean D reference | Cube XY cosine | Hand XY cosine |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in means:
        lines.append("| "+r["input_set"]+" | "+r["condition"]+" | "+" | ".join(format_number(r[m]) for m in ("d_cube","d_hand","d_reference","cube_cosine","hand_cosine"))+" |")
    lines+=["","The means in this table weight checkpoints equally. A positive cosine indicates that the translation response points along the applied shift. All five action dimensions were exactly invariant to the hand shift for every retained pair and every arm-drop-both checkpoint. The corresponding hand cosine has a zero denominator.",
            "", "| Set | Lag (validation) or task (official) | Retained | Total | Coverage |","| --- | --- | ---: | ---: | ---: |"]
    for r in coverage:
        lines.append(f'| {r["input_set"]} | {r["group"]} | {r["retained"]} | {r["total"]} | {100*int(r["retained"])/int(r["total"]):.2f}% |')
    for name in SETS:
        lines+=["",f"**{name.capitalize()} sensitivity by training seed**","",
                "| Seed | Condition | D cube | D hand | D reference | Cube cosine (n) | Hand cosine (n) |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
        for seed in SEEDS:
            for condition in CONDITIONS:
                r=data[name,condition,seed]
                ds=[float(r["d_"+m]) for m in ("cube","hand","reference")]
                cosines=[(f'{float(r[k+"_cosine"]):.4f}' if r[k+"_cosine"]!="" else "undefined")
                         +f' ({r[k+"_cosine_n"]})' for k in ("cube","hand")]
                lines.append(f"| {seed} | {condition} | "+" | ".join([*[f"{v:.4f}" for v in ds],*cosines])+" |")
    lines+=["","The conditional action responses describe the archived policies. They do not establish which training signals caused these differences.",
            "", "[Unrounded seed measurements](actor_sensitivity_seeds.csv) · [Seed log ratios](actor_sensitivity_paired_seeds.csv) · [Paired intervals](actor_sensitivity_contrasts.csv) · [Coverage](actor_sensitivity_coverage.csv) · [Shared perturbation schedule](actor_sensitivity_schedule.npz)"]
    (RESULTS/"actor_sensitivity_report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    summarize()
