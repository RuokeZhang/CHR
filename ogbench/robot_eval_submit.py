"""Price the full archived-policy diagnostic and submit one registered stage."""
import argparse
import fcntl
import math
from pathlib import Path
import subprocess

from confirm_report import read_csv, require, write_once
from refined_submit import accounting, headroom, RATE
from tillicum_study import queue,wall_hours


def submit(stage):
    path = Path(f"receipts/{stage}.id")
    if path.exists():
        job = path.read_text().strip()
        require(job.isdigit(),path)
        return print(job)
    require(Path("receipts/prereg-commit").read_text().strip()=="2312e34","preregistration")
    history = accounting("613069")
    require(len(history)==56 and all(r[1:3]==["COMPLETED","0:0"] for r in history), "M3 accounting")
    elapsed = {int(key.split("_")[1]):int(seconds) for key,_,_,seconds in history}
    triple = max(elapsed[i] for i in range(8))
    scene = max(elapsed[i] for i in range(40,48))
    gate_minutes = 8
    spent = 0.
    if stage=="screen":
        gate = accounting(Path("receipts/gate.id").read_text().strip())
        require(len(gate)==1 and gate[0][1:3]==["COMPLETED","0:0"],"completed invariance")
        spent = RATE*int(gate[0][3])/3600
        rows = read_csv(Path("results/robot_eval_invariance.csv"))
        require(len(rows)==5 and all(r["mismatched_steps"]=="0" and r["identical_reset"]=="True" for r in rows),rows)
    jobs = queue()
    live = headroom()
    balance = min(7.28-spent,live)
    held = RATE*sum(wall_hours(limit) for _,limit in jobs)
    log = []
    configurations = [(True,True),(False,True),(False,False)]
    if stage=="screen":
        first = read_csv(Path("results/robot_eval_budget_gate.csv"))[-1]
        configurations = [(s,p) for s,p in configurations if
                          (not s or first["scene"]=="True") and (not p or first["placed"]=="True")]
    for include_scene,placed in configurations:
        seconds = max(triple*(1.5 if placed else 1), scene if include_scene else 0)
        minutes = math.ceil((1.5*seconds+90)/60)
        count = 80 if include_scene else 40
        maximum = RATE*(minutes*count + (gate_minutes if stage=="gate" else 0))/60
        after = balance-held-maximum
        fits = after>=5.
        log.append(dict(stage=stage, scene=include_scene, placed=placed, elements=count, minutes=minutes,
                        gate_minutes=gate_minutes, triple_max_100_s=triple, scene_max_100_s=scene,
                        live_usd=live, effective_usd=balance, queued_wall_usd=held, new_wall_usd=maximum,
                        after_wall_usd=after, fits=fits))
        if fits:
            break
    write_once(Path(f"results/robot_eval_budget_{stage}.csv"),log)
    if not fits:
        return print("budget")
    command=["sbatch","--parsable","-A","stf","-p","gpu-h200-mig","--qos=normal","--gpus=1","-c","1",
             "--mem=18G","-t",str(gate_minutes if stage=="gate" else minutes),"-J","robot-eval-"+stage,
             "-o","logs/robot-eval-%A_%a.log"]
    if jobs:
        command.append("--dependency=afterany:"+":".join(sorted({j for j,_ in jobs})))
    if stage=="screen":
        command.append(f"--array=0-{count-1}%40")
    command += ["--wrap","export OGBENCH_DATA_DIR=$PWD/data PYTHONPATH=$PWD/upstream/impls:$PWD/upstream:$PWD/support:$PWD/extra "
                "JAX_PLATFORMS=cpu MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
                "PYTHONDONTWRITEBYTECODE=1; exec /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -Bu robot_eval.py "
                +stage+(" --scene" if include_scene else "")+(" --placed" if placed else "")]
    with path.open("x") as out:
        print("pending",file=out,flush=True)
        job=subprocess.check_output(command,text=True).strip().split(";")[0]
        require(job.isdigit(),job)
        out.seek(0)
        out.truncate()
        print(job,file=out)
    print(job)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("gate","screen"))
    args=parser.parse_args()
    with Path("receipts/submit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        submit(args.stage)
