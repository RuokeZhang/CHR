"""Budget and dispatch the approved retries and development screen on Tillicum."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess
from statistics import mean

from confirm_report import completed, read_run, require
from refined_submit import accounting, headroom, RATE, RESERVE
from study_hardware import verify_default
from tillicum_study import queue, wall_hours

ARMS = {"triple": ("arm-drop-both","robot-dropout-value","robot-dropout-both","hand-drop-both"),
        "scene": ("arm-drop-both","robot-dropout-value","robot-dropout-both")}
ARCHIVES = {"triple":"580921","scene":"585250"}
SCREEN = "robot-dropout-v1"


def launch(name, environment, arms, first_seed, indices, minutes, expected_seconds, stage, receipt, throttle=None):
    if receipt.exists():
        job = receipt.read_text().strip()
        require(job.isdigit(), receipt)
        return job
    queued = queue()
    room = headroom()
    held = sum(wall_hours(limit)*RATE for _,limit in queued)
    expected = len(indices)*expected_seconds*RATE/3600
    ceiling = len(indices)*minutes*RATE/60
    require(room-held-ceiling >= RESERVE, (name,room,held,expected,ceiling))
    require(len(queued) + (throttle or len(indices)) <= 40, ("40-slice cap",name,len(queued)))
    print(name, f"balance={room:.2f} reserved={held:.3f} projected={expected:.3f} ceiling={ceiling:.3f}",flush=True)
    selection = ",".join(map(str,indices)) + (f"%{throttle}" if throttle else "")
    env = dict(os.environ, ARM_CONDITIONS=" ".join(arms),OG_AGENT="gciql",OG_FIRST_SEED=str(first_seed),
               OG_STUDY_PLATFORM="tillicum",OG_GPU_PROFILE="1g.18gb")
    for flag in ("XLA_FLAGS","CUBLAS_WORKSPACE_CONFIG","OG_REFINED","OG_RUN_ID","OG_CELL_ID","OG_TASK_INDEX"):
        env.pop(flag,None)
    with receipt.open("x") as stream:
        print("pending "+name,file=stream,flush=True)
        cmd=["sbatch","--parsable","--export=ALL","-J",name,"--array="+selection,"-t",str(minutes),"cubes.sh",environment,"arm-confirm"]
        if stage=="smoke":cmd.append("smoke")
        job=subprocess.check_output(cmd,text=True,env=env).strip().split(";")[0]
        require(job.isdigit(),job)
        stream.seek(0)
        stream.truncate()
        print(job,file=stream)
    with Path("receipts/robot-screen-submissions.csv").open("a") as stream:
        csv.writer(stream).writerow([name,job,selection,minutes,room,held,expected,ceiling])
    return job


def retries():
    require(Path.cwd().name=="refined-default-v1",Path.cwd())
    for file in sorted(Path("receipts").glob("gciql-*-full.id")):
        environment=next((e for e in ("double","puzzle-4x4") if file.name.startswith(f"gciql-{e}-")),None)
        if not environment:continue
        arm=file.name.removeprefix(f"gciql-{environment}-").removesuffix("-full.id")
        job=file.read_text().strip()
        failed=[(int(row[0].split("_")[1]),int(row[3])) for row in accounting(job) if row[1]=="TIMEOUT"]
        if not failed:continue
        # Timed out near the 900k evaluation; allow additional room for the last two evaluations.
        seconds=max(t for _,t in failed)*1.25
        minutes=5*math.ceil(seconds*1.30/300)
        receipt=file.with_name(file.name.replace("-full.id","-timeouts.id"))
        new_job=launch("ref-retry-"+job,environment,[arm],33,[i for i,_ in failed],minutes,seconds,"full",receipt)
        for i,_ in failed:
            path=file.with_name(file.name.replace("-full.id",f"-retry-{33+i}.id"))
            if not path.exists():
                with path.open("x") as stream:print(new_job,file=stream)
            require(path.read_text().strip()==new_job,path)


def screen(stage):
    require(Path.cwd().name==SCREEN,Path.cwd())
    require(Path("receipts/prereg-commit").read_text().strip()=="6d21d3f","preregistration")
    require("checks passed" in Path("receipts/robot-goals.log").read_text(),"raw-field and network checks")
    fresh=Path("receipts/control-decision").read_text().strip()
    require(fresh in ("reuse","fresh"),"control decision")
    for env,base_arms in ARMS.items():
        arms=(*base_arms,"control") if fresh=="fresh" else base_arms
        folder=Path("receipts")
        count=len(arms)
        if stage=="full":
            smoke=(folder/f"{env}-smoke.id").read_text().strip()
            require({f"{smoke}_{i}" for i in range(count)} <= completed([smoke]),smoke)
            for arm in arms:
                _,run=read_run(("gciql",env,arm),smoke,9,smoke=True)
                verify_default(run)
            records=accounting(ARCHIVES[env])
            seconds=mean(int(r[3]) for r in records if r[1]=="COMPLETED")
            # Use observed completion tails from the just-finished same-profile 1M jobs.
            prior=Path("../refined-default-v1/receipts")
            times=[int(r[3]) for p in prior.glob(f"gciql-{env}-*-full.id") for r in accounting(p.read_text().strip())
                   if r[1]=="COMPLETED"]
            minutes=5*math.ceil(max(times)*1.05/300)
        else:
            seconds,minutes=90,12
        indices=list(range(count*(4 if stage=="full" else 1)))
        path=folder/f"{env}-{stage}.id"
        slots=40-len(queue())
        throttle=min(len(indices),slots) if not path.exists() else None
        require(path.exists() or throttle>0,"no available concurrency")
        launch(f"robot-{env}-{stage}",env,arms,9,indices,minutes,seconds,stage,path,throttle)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("retries","smoke","full"))
    phase=parser.parse_args().phase
    if phase=="retries":retries()
    else:screen(phase)
