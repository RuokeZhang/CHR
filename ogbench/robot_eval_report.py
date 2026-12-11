"""Summarize paired frozen-actor rollouts with seed as the unit of inference."""
import csv
from collections import defaultdict
from fractions import Fraction
import gzip
import io
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t
from confirm_report import completed, read_csv, require, write_once

RESULTS = Path("results")
SEEDS = range(17,25)
TASKS = range(1,6)
METRICS = ("final_cubes","cube_progress_m","min_hand_m","final_hand_m")
REFERENCE_PCT = 33.97


def primary(difference, lower):
    if difference >= 10 and lower > 0:
        return "supported"
    if difference <= 2:
        return "not supported"
    return "inconclusive"


def percent(rows):
    return Fraction(100*sum(int(r["success"]) for r in rows),len(rows))


def metrics(rows):
    return dict(episodes=len(rows),success_pct=float(percent(rows)),
                **{k:mean(float(r[k]) for r in rows) for k in METRICS})


def summarize():
    budget = read_csv(RESULTS/"robot_eval_budget_screen.csv")[-1]
    job = Path("receipts/screen.id").read_text().strip()
    count = int(budget["elements"])
    require({f"{job}_{n}" for n in range(count)} <= completed([job]), "incomplete array")
    envs = ("triple","scene") if budget["scene"]=="True" else ("triple",)
    conditions = {env:("E0","E1","E2") if env=="triple" and budget["placed"]=="True" else ("E0","E1") for env in envs}
    gate = read_csv(RESULTS/"robot_eval_invariance.csv")
    require(len(gate)==5 and all(r["mismatched_steps"]=="0" and r["identical_reset"]=="True" for r in gate),gate)
    by_seed = defaultdict(list)
    by_task = defaultdict(list)
    records = []
    for env in envs:
        for seed in SEEDS:
            checkpoints = set()
            for task in TASKS:
                rows = read_csv(RESULTS/f"robot_eval_{env}_{seed}_{task}.csv")
                require([(int(r["episode"]),r["condition"]) for r in rows]==
                        [(i,c) for i in range(50) for c in conditions[env]],(env,seed,task))
                for r in rows:
                    condition = r["condition"]
                    require((r["environment"],int(r["seed"]),int(r["task"]))==(env,seed,task) and
                            int(r["reset_seed"])==1000000+10000*seed+100*task+int(r["episode"]),(r,task))
                    require(r["success"] in ("0","1") and int(r["steps"])>0 and
                            all(math.isfinite(float(r[k])) for k in (*METRICS,"reset_hand_m","reset_joint_rms_rad")),r)
                    if condition=="E2":
                        require(int(r["frame"])>=0 and int(r["cube"]) in range(3) and math.isfinite(float(r["selected_m"])) and float(r["selected_m"])>=0,r)
                    checkpoints.add(r["checkpoint_sha256"])
                    by_seed[env,condition,seed].append(r)
                    by_task[env,condition,task].append(r)
                records.extend(rows)
            require(len(checkpoints)==1,(env,seed))
    seed_rows = [dict(environment=e,condition=c,seed=s,**metrics(rows)) for (e,c,s),rows in by_seed.items()]
    task_rows = [dict(environment=e,condition=c,task=k,**metrics(rows)) for (e,c,k),rows in by_task.items()]
    table = {}
    contrasts = []
    by_seed_diff = []
    distances = []
    for env in envs:
        for c in conditions[env]:
            table[env,c] = metrics([r for k in TASKS for r in by_task[env,c,k]])
            if c=="E0":
                continue
            differences = []
            for seed in SEEDS:
                difference = percent(by_seed[env,c,seed])-percent(by_seed[env,"E0",seed])
                differences.append(difference)
                by_seed_diff.append(dict(environment=env,condition=c,seed=seed,difference_pp=float(difference)))
            center = mean(differences)
            margin = t.ppf(.975,7)*stdev(map(float,differences))/math.sqrt(8)
            low,high = float(center)-margin,float(center)+margin
            decision = primary(center,low) if (env,c)==("triple","E1") else "descriptive"
            contrasts.append(dict(environment=env,condition=c,reference="E0",mean_pp=float(center),low_pp=low,high_pp=high,
                                  wins=sum(v>0 for v in differences),ties=sum(v==0 for v in differences),reading=decision))
        for task in TASKS:
            official=by_task[env,"E0",task]
            selected=[float(r["selected_m"]) for r in by_task.get((env,"E2",task),[])]
            distances.append(dict(environment=env,task=task,episodes=len(official),
                                  mean_reset_hand_m=mean(float(r["reset_hand_m"]) for r in official),
                                  mean_reset_joint_rms_rad=mean(float(r["reset_joint_rms_rad"]) for r in official),
                                  mean_selected_m=mean(selected) if selected else "",
                                  max_selected_m=max(selected) if selected else ""))
    for suffix,data in (("seeds",seed_rows),("tasks",task_rows),("paired_seeds",by_seed_diff),
                        ("contrasts",contrasts),("distances",distances)):
        write_once(RESULTS/f"robot_eval_{suffix}.csv", data)
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    compressed=gzip.compress(stream.getvalue().encode(),mtime=0)
    raw=RESULTS/"robot_eval_episodes.csv.gz"
    if raw.exists():
        require(raw.read_bytes()==compressed,raw)
    else:
        with raw.open("xb") as output:
            output.write(compressed)

    main=next(r for r in contrasts if (r["environment"],r["condition"])==("triple","E1"))
    lines=["### Frozen-checkpoint results","",
           f'**Primary Triple reading: {main["reading"]}.** Across eight paired seeds, E1 minus E0 was {main["mean_pp"]:+.2f} pp '
           f'(95% t interval [{main["low_pp"]:+.2f}, {main["high_pp"]:+.2f}]). The rule was applied before rounding.',
           "",f'All {len(records):,} control episodes completed. The masked-actor gate compared '
           f'{sum(int(r["official_steps"]) for r in gate):,} aligned actions across five paired episodes and found zero mismatches.',
           "", "| Environment | Actor goal | Success % | Final cubes | Summed cube progress, m | Minimum hand distance, m | Final hand distance, m |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for (env,c),r in table.items():
        lines.append(f'| {env} | {c} | {r["success_pct"]:.2f} | '+" | ".join(f"{r[k]:.4f}" for k in METRICS)+" |")
    lines+=["","| Descriptive contrast | Difference, pp | Paired 95% interval, pp |","| --- | ---: | --- |"]
    for r in contrasts:
        if r is not main:
            lines.append(f'| {r["environment"]} {r["condition"]} − E0 | {r["mean_pp"]:+.2f} | [{r["low_pp"]:+.2f}, {r["high_pp"]:+.2f}] |')
    reference_gap=table["triple","E1"]["success_pct"]-REFERENCE_PCT
    lines+=["",f'Triple E1 differs by {reference_gap:+.2f} pp from the separately trained arm-drop-both reference (33.97%, averaged over 800k, 900k and 1M). '
            'E2 supplies the intended cube location. Scene has no registered direction. A null E1 would leave the cue-shift account open because the replacement itself may be atypical for the actor.']
    for env in envs:
        for label,units,group in (("Seed",SEEDS,by_seed),("Task",TASKS,by_task)):
            cells=conditions[env]
            lines+=["",f"**{env.capitalize()} success by {label.lower()} (%)**","",
                    "| "+label+" | "+" | ".join(cells)+" |","| --- | "+" | ".join("---:" for c in cells)+" |"]
            for unit in units:
                lines.append(f"| {unit} | "+" | ".join(f"{float(percent(group[env,c,unit])):.2f}" for c in cells)+" |")
    lines+=["","**Official goal versus reset and E2 frame selection**","",
            "| Environment | Task | Mean hand distance, m | Mean joint RMS, rad | E2 mean selected distance, m |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for r in distances:
        selected=f'{r["mean_selected_m"]:.5f}' if r["mean_selected_m"]!="" else "—"
        lines.append(f'| {r["environment"]} | {r["task"]} | {r["mean_reset_hand_m"]:.4f} | {r["mean_reset_joint_rms_rad"]:.4f} | {selected} |')
    lines+=["","[Paired contrasts](results/robot_eval_contrasts.csv) · [Seed metrics](results/robot_eval_seeds.csv) · [Task metrics](results/robot_eval_tasks.csv) · [Reset and selected distances](results/robot_eval_distances.csv) · [All episodes and E2 frames](results/robot_eval_episodes.csv.gz) · [Action invariance](results/robot_eval_invariance.csv)"]
    (RESULTS/"robot_eval_report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    summarize()
