"""Run one registered tier on a standalone Linux CUDA host with bounded worker slots."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
from datetime import datetime, timezone

from confirm_report import read_run, receipt
from crl_report import TIERS as CRL
from refined_report import TIERS as REFINED
from study_hardware import tier_hardware, verify_default

ROOT=Path(__file__).resolve().parent


def slots(gpus, per_gpu, cpu_workers, cpus_per_job, allowed):
    gpu_list=gpus.split(",")
    if not all(gpu_list) or len(set(gpu_list))!=len(gpu_list) or min(per_gpu,cpu_workers,cpus_per_job)<1:
        raise ValueError("Use distinct GPU IDs and positive worker counts")
    candidates=gpu_list*per_gpu
    count=min(len(candidates),cpu_workers,len(allowed)//cpus_per_job)
    if not count: raise ValueError("Insufficient CPU affinity for one worker")
    return [(candidates[i],allowed[i*cpus_per_job:(i+1)*cpus_per_job]) for i in range(count)]


def fixed_receipt(cell,stage,job):
    path=receipt(cell,stage)
    if path.exists():
        if path.read_text().strip()!=str(job): raise ValueError(path)
    else:
        with path.open("x") as f: print(job,file=f)


def run(args):
    groups=REFINED if args.study=="refined" else CRL
    if args.tier not in groups: raise ValueError("Unsupported tier")
    first=33 if args.study=="refined" else 41
    work=args.work.resolve()
    work.mkdir(exist_ok=True,parents=True)
    os.chdir(work)
    devices=slots(args.gpus,args.jobs_per_gpu,args.cpu_workers,args.cpus_per_job,sorted(os.sched_getaffinity(0)))
    cells=groups[args.tier]
    if args.dry_run:
        print(f"{args.study} tier {args.tier}: {len(cells)} smoke jobs, {len(cells)*8} full jobs, seeds {first}–{first+7}, {len(devices)} worker slots")
        for gpu,cpus in devices: print("GPU",gpu,"CPUs",cpus)
        return
    for name in ("logs","receipts","runs","results","search"):
        Path(name).mkdir(exist_ok=True)
    lock=Path("receipts/launcher.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ("cubes.sh","study_hardware.py","arm_shuffle.patch","gcivl_goal.patch","crl_goal.patch","test_crl_goals.sh","test_gcivl_goals.sh","upstream"):
        entry=Path(name)
        if not entry.exists(): entry.symlink_to(ROOT/name)
        if entry.resolve()!=(ROOT/name).resolve(): raise ValueError(entry)
    data=Path("data")
    if not data.exists(): data.symlink_to(args.data_dir.resolve())
    if data.resolve()!=args.data_dir.resolve(): raise ValueError("work directory points at other data")
    Path("receipts/standalone").touch()
    base=dict(os.environ, OG_STUDY_PLATFORM=args.platform,OG_GPU_PROFILE=args.gpu_profile,
              OG_PYTHON=sys.executable,OGBENCH_DATA_DIR=str(data.resolve()),PYTHONPATH=str(work/"upstream/impls")+":"+str(work/"upstream"),
              OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",MUJOCO_GL="egl")
    for k in ("XLA_FLAGS","CUBLAS_WORKSPACE_CONFIG","OG_REFINED"):base.pop(k,None)
    subprocess.run([sys.executable,str(ROOT/"portable_setup.py"),"--verify-only","--data-dir",str(data)],env=base,check=True)
    subprocess.run(["bash","test_crl_goals.sh"] if args.study=="crl" else ["bash","test_gcivl_goals.sh","--refined"],env=base,check=True)
    provenance=[]
    for gpu in sorted({d[0] for d in devices}):
        directory=Path("receipts")/f"{args.study}-tier{args.tier}-gpu-{gpu}"
        directory.mkdir(exist_ok=True)
        subprocess.run([sys.executable,str(ROOT/"study_hardware.py"),str(directory)],env=dict(base,CUDA_VISIBLE_DEVICES=gpu),check=True)
        provenance.append(json.loads((directory/"hardware.json").read_text()))
    identity=tier_hardware(provenance)
    stamp=Path("receipts")/f"{args.study}-tier{args.tier}-platform.json"
    if stamp.exists() and tuple(json.loads(stamp.read_text()))!=identity:
        raise ValueError("Previous tier allocation used a different platform or GPU")
    if not stamp.exists():
        with stamp.open("x") as f: json.dump(identity,f)
    free=queue.Queue()
    for item in devices:free.put(item)

    def execute(cell, job, seed, stage):
        gpu,cpus=free.get()
        try:
            agent,env,arm=cell
            root=Path(f"runs/confirm-{job}/seed-{seed}/{arm}")
            if (root/"completed.txt").is_file():
                _,folder=read_run(cell,str(job),seed,smoke=stage=="smoke")
                if tier_hardware([verify_default(folder)])!=identity: raise ValueError(root)
                return
            if root.exists():
                # Retain partial checkpoints and logs for a fresh retry.
                root.rename(root.with_name(root.name+".incomplete-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")))
            flags=dict(base,CUDA_VISIBLE_DEVICES=gpu,OG_AGENT=agent,ARM_CONDITIONS=arm,OG_FIRST_SEED=str(9 if stage=="smoke" else first),
                       OG_RUN_ID=str(job),OG_CELL_ID=str(job),OG_TASK_INDEX=str(0 if stage=="smoke" else seed-first))
            command=["taskset","-c",",".join(map(str,cpus)),"bash","cubes.sh",env,"arm-confirm"]
            if stage=="smoke":command.append("smoke")
            with Path(f"logs/portable-{job}-{seed}.log").open("a") as log:
                subprocess.run(command,env=flags,stdout=log,stderr=subprocess.STDOUT,check=True,pass_fds=(lock.fileno(),))
            _,folder=read_run(cell,str(job),seed,smoke=stage=="smoke")
            if tier_hardware([verify_default(folder)])!=identity: raise ValueError(root)
        finally:
            free.put((gpu,cpus))

    for stage in ("smoke","full"):
        if stage=="full" and args.smoke_only: break
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            tasks=[]
            for index,cell in enumerate(cells):
                job=(100000 if args.study=="refined" else 200000)+1000*args.tier+2*index+(stage=="full")
                fixed_receipt(cell,stage,job)
                for seed in ([9] if stage=="smoke" else range(first,first+8)):
                    tasks.append(pool.submit(execute,cell,job,seed,stage))
            for task in as_completed(tasks):task.result()
        print("Completed",stage,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("study",choices=("crl","refined"))
    parser.add_argument("tier",type=int)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--platform",required=True)
    parser.add_argument("--gpu-profile",default="full")
    parser.add_argument("--gpus",default="0")
    parser.add_argument("--jobs-per-gpu",type=int,default=1)
    parser.add_argument("--cpu-workers",type=int,default=1)
    parser.add_argument("--cpus-per-job",type=int,default=1)
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--smoke-only",action="store_true")
    args=parser.parse_args()
    args.data_dir=args.data_dir.resolve()
    run(args)
