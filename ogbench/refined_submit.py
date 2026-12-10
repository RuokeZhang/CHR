"""Submit refined-v1 jobs with smoke, throughput, budget and concurrency gates."""
import argparse
import csv
from datetime import datetime
from io import StringIO
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess
from zoneinfo import ZoneInfo

from confirm_report import completed, read_csv, read_run, receipt, require, write_once
from refined_report import SEEDS, TIERS, WORKSPACE, XLA

RATE = .90 * .143
RESERVE = 20
CELLS = [cell for group in TIERS.values() for cell in group]
PILOTS = [c for c in CELLS if c[2] == "control"]


def log(text):
    stamp = datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(timespec="seconds")
    with Path("REFINED_STATUS.md").open("a") as stream:
        print(f"- {stamp} {text}", file=stream)
    print(text, flush=True)


def headroom():
    output = subprocess.check_output(["hyakusage", "-p", "-a", "stf"], text=True)
    row, = [row for row in csv.DictReader(StringIO(output)) if row["user"] == "cutecat" and row["enforce"] == "true"]
    return float(row["budget_usd"]) - float(row["usage_usd"])


def accounting(job):
    output = subprocess.check_output(["sacct", "-XnP", "--array", "-j", job,
                                      "-o", "JobID%60,State,ExitCode,ElapsedRaw"], text=True)
    return [line.split("|") for line in output.splitlines()]


def steady(folder):
    path, = folder.glob("dummy/*/*/train.csv")
    times = {int(r["step"]): float(r["time/total_time"]) for r in read_csv(path)}
    return (times[95000] - times[10000]) / .85


def archived(cell):
    agent, env, _ = cell
    base = Path("../confirm-v1")
    job = (base / receipt((agent,env,"control"), "full")).read_text().strip()
    rows = accounting(job)
    require(len(rows) == 8 and all(r[1:3] == ["COMPLETED","0:0"] for r in rows), job)
    times = [int(r[-1]) for r in rows]
    updates = [steady(base / f"runs/confirm-{job}/seed-{seed}/control") for seed in range(17,25)]
    return mean(times), max(times), median(updates)


def submit(cell, stage, minutes, predecessor=None):
    path = receipt(cell, stage)
    if path.exists():
        number = path.read_text().strip()
        require(number.isdigit(), path)
        return number
    agent, env, arm = cell
    full = stage == "full"
    name = f"ref-{agent}-{env}-{arm}-{stage}"
    cmd = ["sbatch", "--parsable", "--export=ALL", "-J", name, "-t", str(minutes), "--array=0-7" if full else "--array=0"]
    if predecessor and not all(r[1] == "COMPLETED" for r in accounting(predecessor)):
        cmd += ["--dependency=afterany:" + predecessor]
    cmd += ["cubes.sh", env, "arm-confirm"]
    if not full:
        cmd.append(stage)
    envvars = dict(os.environ, ARM_CONDITIONS=arm, OG_AGENT=agent, OG_FIRST_SEED="33" if full else "9",
                   OG_REFINED="1", XLA_FLAGS=XLA, CUBLAS_WORKSPACE_CONFIG=WORKSPACE)
    with path.open("x") as stream:
        stream.write(f"pending {name}\n")
        stream.flush()
        job = subprocess.check_output(cmd, env=envvars, text=True).strip().split(";")[0]
        require(job.isdigit(), path)
        stream.seek(0)
        stream.truncate()
        print(job, file=stream)
    log(f"{stage} {agent} {env} {arm} job {job}, {minutes} min.")
    return job


def preflight():
    require("goal routing passed" in Path("receipts/raw-fields.log").read_text(), "raw fields")
    require(Path("receipts/prereg-commit").read_text().strip(), "preregistration")
    return headroom()


def smokes():
    available = preflight()
    # All 32 short smokes and 8 timing pilots together fit the 40-slice cap.
    cap = RATE * (32*15 + 8*65) / 60
    require(available - cap >= RESERVE, "pilot reserve")
    history = {c[:2]: archived(c)[0] for c in PILOTS}
    costs = [sum(8 * RATE * history[c[:2]] / 3600 for c in cells) for cells in TIERS.values()]
    log(f"Preflight headroom USD {available:.2f}. Expected tiers before slowdown calibration: "
        f"{', '.join(f'{c:.2f}' for c in costs)} USD. Smoke and pilot combined wall-limit cost USD {cap:.2f}.")
    for cell in CELLS:
        submit(cell, "smoke", 15)
    for cell in PILOTS:
        submit(cell, "timing", 65)


def verify_smokes():
    for cell in CELLS:
        job = receipt(cell, "smoke").read_text().strip()
        require(f"{job}_0" in completed([job]), ("smoke", job))
        _, folder = read_run(cell,job,9,smoke=True)
        require((folder.parents[2]/"determinism.txt").read_text().splitlines() == [XLA,WORKSPACE], folder)


def budget():
    verify_smokes()
    profiles = []
    for cell in PILOTS:
        job = receipt(cell, "timing").read_text().strip()
        job_row, = accounting(job)
        require(job_row[1:3] == ["COMPLETED","0:0"], job)
        folder = Path(f"runs/confirm-{job}/seed-9/control")
        require((folder/"determinism.txt").read_text().splitlines() == [XLA,WORKSPACE], folder)
        old_mean, old_max, old_steady = archived(cell)
        new_steady = steady(folder)
        evaluation, = [float(s.split()[-1]) for s in Path(f"logs/cube-{job}.log").read_text().splitlines()
                        if s.startswith("evaluation_seconds ")]
        fixed = max(0, int(job_row[-1]) - new_steady - evaluation)
        expected = 10*new_steady + 4*evaluation + fixed
        upper = max(expected,old_max + 10*max(0,new_steady-old_steady))
        profiles.append(dict(learner=cell[0], environment=cell[1], job=job,
                             default_seconds_per_100k=old_steady, deterministic_seconds_per_100k=new_steady,
                             slowdown=new_steady/old_steady-1, measured_eval_seconds=evaluation,
                             old_mean_wall_seconds=old_mean, expected_wall_seconds=expected,
                             wall_minutes=math.ceil(1.15*upper/300)*5))
    write_once(Path("results/refined_v1_timing.csv"), profiles)
    if any(p["slowdown"] > .50 for p in profiles):
        log("Throughput gate failed. Full arrays withheld.")
        return
    by_pair = {(p["learner"],p["environment"]):p for p in profiles}
    available = preflight()
    spent_cap = 0.
    funded = 0
    costs = []
    for tier,cells in TIERS.items():
        expected = sum(8*RATE*by_pair[c[:2]]["expected_wall_seconds"]/3600 for c in cells)
        ceiling = sum(8*RATE*by_pair[c[:2]]["wall_minutes"]/60 for c in cells)
        if tier == funded+1 and spent_cap+ceiling <= available-RESERVE:
            funded = tier
            spent_cap += ceiling
        costs.append(dict(tier=tier, runs=8*len(cells), expected_usd=expected, wall_limit_usd=ceiling,
                          funded=tier<=funded, available_usd=available, reserve_usd=RESERVE, rate_per_hour=RATE))
    write_once(Path("results/refined_v1_budget.csv"), costs)
    path=Path("receipts/funded-tiers")
    if not path.exists():
        with path.open("x") as stream: print(funded,file=stream)
    require(int(path.read_text())==funded, path)
    log(f"Budget decision: fund tiers 1 through {funded}. Headroom USD {available:.2f}, reserve USD 20.")


def dispatch():
    funded = int(Path("receipts/funded-tiers").read_text())
    profiles = {(r["learner"],r["environment"]):r for r in read_csv(Path("results/refined_v1_timing.csv"))}
    require(all(float(p["slowdown"])<=.5 for p in profiles.values()), "timing gate")
    verify_smokes()
    selected = [c for level in range(1,funded+1) for c in TIERS[level]]
    plan = read_csv(Path("results/refined_v1_budget.csv"))
    if not any(receipt(c,"full").exists() for c in selected):
        require(sum(float(r["wall_limit_usd"]) for r in plan if r["funded"]=="True") <= preflight()-RESERVE,
                "available funds changed")
    full = []
    for index, cell in enumerate(selected):
        full.append(submit(cell,"full",profiles[cell[:2]]["wall_minutes"], full[index-5] if index>=5 else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("smokes", "budget", "dispatch"))
    phase=parser.parse_args().phase
    require(Path.cwd().name == "refined-v1", Path.cwd())
    {"smokes":smokes, "budget":budget, "dispatch":dispatch}[phase]()
