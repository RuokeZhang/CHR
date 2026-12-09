"""Run the preregistered Cube Quadruple arrays from next-v1, or collect complete results."""
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from time import sleep

from confirm_report import completed, holm, paired, read_run, receipt, require, write_once

SEEDS = range(25, 33)
CELLS = [(agent, "quadruple", arm) for agent in ("gciql", "gcivl")
         for arm in ("arm-drop-both", "control", "arm-drop-value", "oraclerep-fixed", "her-task")
         if agent == "gciql" or arm != "her-task"]


def launch(cell, stage, minutes, dependencies=()):
    path = receipt(cell, stage)
    if path.exists():
        number = path.read_text().strip()
        require(number.isdigit(), path)
        return number
    agent, env, arm = cell
    name = f"ogq-{agent}-{stage}-{arm}"
    training = stage == "full"
    command = ["sbatch", "--parsable", "--export=ALL", "-J", name, "-t", str(minutes),
               "--array=0-7" if training else "--array=0"]
    if dependencies:
        command.append("--dependency=" + ",".join(dependencies))
    command.extend(["cubes.sh", env, "arm-confirm"])
    if not training:
        command.append(stage)
    with path.open("x") as stream:
        stream.write(f"pending {name}\n")
        stream.flush()
        number = subprocess.check_output(command, text=True, env=dict(os.environ, OG_AGENT=agent,
                        ARM_CONDITIONS=arm, OG_FIRST_SEED="25" if training else "9")).strip().split(";")[0]
        require(number.isdigit(), path)
        stream.seek(0)
        stream.truncate()
        stream.write(number + "\n")
    print(stage, cell, number, flush=True)
    return number


def wait_singletons(jobs):
    while True:
        states = subprocess.check_output(["sacct", "-XnP", "--array", "-j", ",".join(jobs),
                                          "-o", "JobID%60,State,ExitCode"], text=True)
        rows = [row.split("|") for row in states.splitlines()]
        failed = [row for row in rows if row[1].split()[0] not in
                  ("PENDING","RUNNING","COMPLETING","CONFIGURING","COMPLETED","REQUEUED","SUSPENDED") or
                  (row[1] == "COMPLETED" and row[2] != "0:0")]
        require(not failed, failed)
        if {r[0] for r in rows if r[1:] == ["COMPLETED","0:0"]} == {job+"_0" for job in jobs}:
            return
        sleep(30)


def dispatch():
    smokes = {cell:launch(cell,"smoke",20) for cell in CELLS}
    pilots = {cell[0]:launch(cell,"timing",90) for cell in CELLS if cell[2]=="control"}
    wait_singletons([*smokes.values(),*pilots.values()])
    for cell, job in smokes.items():
        read_run(cell, job, 9, smoke=True)
    full = []
    budgets = {}
    timing = []
    for agent, job in pilots.items():
        root = Path(f"runs/confirm-{job}/seed-9/control")
        train, = root.glob("dummy/quadruple/*/train.csv")
        with train.open() as stream:
            times = {int(row["step"]):float(row["time/total_time"]) for row in csv.DictReader(stream)}
        evaluation, = [float(line.split()[-1]) for line in Path(f"logs/cube-{job}.log").read_text().splitlines()
                       if line.startswith("evaluation_seconds ")]
        observed = float(subprocess.check_output(["sacct","-XnP","-j",job,"-o","ElapsedRaw"],text=True).strip())
        steady = (times[100000]-times[10000])/0.9
        overhead = max(0, observed-steady-evaluation)
        minutes = 15*math.ceil(1.5*(10*steady+4*evaluation+overhead)/900)
        budgets[agent] = minutes
        timing.append(dict(learner=agent,job=job,training_seconds_first_100k=times[100000],
                           seconds_per_100k_steady=steady,evaluation_seconds=evaluation,wall_minutes=minutes))
    write_once(Path("results/quadruple_timing.csv"), timing)
    for index, cell in enumerate(CELLS):
        # Each smoke is verified above. Completed IDs can expire from Slurm during the timing pilots.
        dependencies = []
        if index >= 4:
            dependencies.append("afterany:" + full[index-4])
        full.append(launch(cell,"full",budgets[cell[0]],dependencies))


def report():
    results = Path("results")
    jobs = {cell:receipt(cell,"full").read_text().strip() for cell in CELLS}
    require({f"{job}_{i}" for job in jobs.values() for i in range(8)} <= completed(jobs.values()),"full arrays")
    records, means = [], {}
    for cell, job in jobs.items():
        means[cell] = []
        for seed in SEEDS:
            rows, _ = read_run(cell,job,seed)
            records.extend(rows)
            means[cell].append([mean(r[field] for r in rows[1:]) for field in ("overall","task1","task2","task3","task4","task5")])
    write_once(results/"quadruple_evaluations.csv", records)
    comparisons = []
    for agent,arm in [("gciql","arm-drop-both"),("gciql","arm-drop-value"),("gcivl","arm-drop-value"),("gcivl","arm-drop-both")]:
        comparisons.append(dict(learner=agent,condition=arm,**paired(means[agent,"quadruple",arm],
                                means[agent,"quadruple","control"],SEEDS)))
    adjusted = holm([row["p"] for row in comparisons[1:]])
    for row,probability in zip(comparisons,["",*adjusted]): row["holm_p"]=probability
    write_once(results/"quadruple_paired.csv", comparisons)
    print("| Learner | Condition | Success % (SD) | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (agent,env,arm),values in means.items():
        overall,*tasks=zip(*values)
        print("| "+" | ".join([agent,arm,f"{100*mean(overall):.2f} ({100*stdev(overall):.2f})",
                               *[f"{100*mean(t):.2f}" for t in tasks]])+" |")
    print("\n| Learner | Contrast vs control | Difference pp [95% CI] | Wins | p | Holm p |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for row in comparisons:
        print(f"| {row['learner']} | {row['condition']} | {row['mean_pp']:+.2f} [{row['low_pp']:+.2f}, {row['high_pp']:+.2f}] "
              f"| {row['wins']}/8 | {row['p']:.5g} | {format(row['holm_p'],'.5g') if row['holm_p'] != '' else '—'} |")


if __name__ == "__main__":
    {"dispatch":dispatch,"report":report}[sys.argv[1]]()
