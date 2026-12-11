"""Reserve-aware staged submission on Tillicum, after the prior round is published."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

from confirm_report import read_csv, require
from distractor_study import immutable
from nocur_screen import settled_balance
from refined_submit import accounting, headroom, RATE
from tillicum_study import queue, wall_hours

STAGES = ("validate","train","report")


def charged(job, count):
    history = accounting(job)
    require(len(history)==count and all(r[1:3]==["COMPLETED","0:0"] for r in history),job)
    return sum(int(r[3]) for r in history)*RATE/3600


def submit(stage):
    root = Path.cwd()
    previous = root.parent/"hand-current-v1"
    require((root/"receipts/priority-release").is_file(),"published predecessor release")
    receipt = root/f"receipts/{stage}.id"
    if receipt.exists():
        existing = receipt.read_text().strip()
        require(existing.isdigit(), "Review unresolved Slurm submission "+str(receipt))
        return print(existing)
    decision = root/f"results/distractor_budget_{stage}.json"
    if decision.exists() and not json.loads(decision.read_text())["fits"]:
        return print("budget")
    if stage!="validate":
        require(json.loads((root/"results/distractor_validation.json").read_text())["passed"],"validation")
    old, = read_csv(previous/"results/nocur_budget.csv")
    expenses = 0.
    if old["fits"]=="True":
        expenses += charged((previous/"receipts/full.id").read_text().strip(),int(old["runs"]))
    for earlier in STAGES[:STAGES.index(stage)]:
        expenses += charged((root/f"receipts/{earlier}.id").read_text().strip(),8 if earlier=="train" else 1)
    live = headroom()
    cap = settled_balance(previous,26.42,RATE)-expenses
    queued = queue()
    held = sum(RATE*wall_hours(limit) for _,limit in queued)
    history = accounting("611396")
    require(len(history)==20 and all(row[1:3]==["COMPLETED","0:0"] for row in history),"reference wall times")
    longest = max(int(row[3]) for row in history)
    training_minutes = 5*math.ceil((1.35*longest+600)/300)
    minutes = {"validate":20,"train":training_minutes,"report":45}
    remaining = sum(minutes[item]*(8 if item=="train" else 1) for item in STAGES[STAGES.index(stage):])*RATE/60
    after = min(live,cap)-held-remaining
    info = dict(live_usd=live,ledger_adjusted_cap_usd=cap,queued_wall_usd=held,remaining_wall_usd=remaining,
                rate_usd_per_slice_hour=RATE,after_wall_usd=after,wall_minutes=minutes,reference_max_seconds=longest,
                reserve_usd=5,stage=stage,fits=after>=5)
    # The receipt and decision are created under a single controller lock.
    immutable(decision,info)
    if after<5:
        return print("budget")
    command = ["sbatch","--parsable","-A","stf","-p","gpu-h200-mig","--qos=normal","--gpus=1",
               "-c","1","--mem=28G","-t",str(minutes[stage]),"-J","zd-"+stage,"-o","logs/"+stage+"-%A_%a.log"]
    if queued:
        command.append("--dependency=afterany:"+":".join(sorted({j for j,_ in queued})))
    if stage=="train":
        command.append("--array=0-7")
    exe = shlex.quote(sys.executable)+" -Bu distractor_study.py "
    common = " --work . --data data"
    if stage=="train":
        task = exe+'element'+common+' --index "$SLURM_ARRAY_TASK_ID" --platform tillicum --profile 1g.18gb'
    elif stage=="report":
        job = (root/"receipts/train.id").read_text().strip()
        task = exe+"report"+common+" --job "+str(int(job))
    else:
        task = exe+"validate"+common
    with receipt.open("x") as stream:
        print("pending",file=stream,flush=True)
        output = subprocess.check_output(command+["--wrap",task],text=True)
        job = output.strip().split(";")[0]
        require(job.isdigit(),output)
        stream.seek(0)
        stream.truncate()
        print(job,file=stream)
    print(job)


if __name__=="__main__":
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=STAGES)
    args=parser.parse_args()
    with open("receipts/submit.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        submit(args.stage)
