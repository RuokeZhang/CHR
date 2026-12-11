"""Run and report the fixed Cube Triple current-goal ablation."""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from statistics import mean

from confirm_report import completed, read_csv, read_run, require, write_once
from portable_setup import HASHES, check_file
from study_hardware import platform_key, verify_default

ROOT=Path(__file__).resolve().parent
ORIGINAL=Path("../robot-dropout-v1")
ARMS=("control","arm-drop-both")
SEEDS=range(9,13)
HARDWARE=("tillicum","NVIDIA H200 MIG 1g.18gb","1g.18gb")
BASE='agent_options=(--agent.expectile="$expectile")'
ALTERED=BASE[:-1]+' --agent.value_p_curgoal=0.0 --agent.value_p_trajgoal=0.7)'
SAMPLER_SHA="52c373922a87e1ba8ad8b3b96c3474d5e6385e2ea2c7206930f7a8a315816609"


def prepare(work,source):
    for regime in ("cur","nocur"):
        path=work/regime
        for sub in ("logs","runs","search","receipts"):
            (path/sub).mkdir(parents=True,exist_ok=True)
        for target in ("upstream","arm_shuffle.patch","study_hardware.py","data","extra","support"):
            real=source/target
            link=path/target
            if not real.exists() and target in ("extra","support"): continue
            if not link.exists(): link.symlink_to(real.resolve())
            require(link.resolve()==real.resolve(),link)
        original=(source/"cubes.sh").read_text()
        require(original.count(BASE)==1,"pinned command")
        code=original.replace(BASE,ALTERED) if regime=="nocur" else original
        launcher=path/"cubes.sh"
        if launcher.exists():require(launcher.read_text()==code,launcher)
        else:launcher.write_text(code)
    require(hashlib.sha256((source/"upstream/impls/utils/datasets.py").read_bytes()).hexdigest()==SAMPLER_SHA,"pinned sampler")


def flags_for_job(index,job,platform,profile):
    environment=dict(os.environ)
    for key in ("JAX_PLATFORMS","JAX_PLATFORM_NAME"):
        environment.pop(key,None)
    return dict(environment,OG_TASK_INDEX=str(index),OG_CELL_ID=str(job),OG_RUN_ID=str(job),
                OG_FIRST_SEED="9",ARM_CONDITIONS="control arm-drop-both",OG_AGENT="gciql",
                OG_STUDY_PLATFORM=platform,OG_GPU_PROFILE=profile,OG_PYTHON=sys.executable,
                MUJOCO_GL="egl",PYTHONDONTWRITEBYTECODE="1",XLA_FLAGS="",CUBLAS_WORKSPACE_CONFIG="",
                OG_REFINED="0")


def audit(work):
    old=(work/ORIGINAL).resolve()
    rows=[]
    with tempfile.TemporaryDirectory(dir=work) as temp:
        staging=Path(temp)
        prepare(staging,work)
        stub=staging/"inspect"
        stub.write_text("#!"+sys.executable+"\nimport sys, runpy, json\nfrom pathlib import Path\nargs=sys.argv[1:]\nif args[:2]==['-u','-c'] or args[0].endswith('study_hardware.py'):sys.exit(0)\nassert args[0]=='-u' and args[1].endswith('/main.py')\nsys.argv=args[1:]\nnamespace=runpy.run_path(sys.argv[0],run_name='capture_entry')\nfrom absl import app\ndef capture(_):\n Path(sys.argv[0]).with_name('captured.json').write_text(json.dumps(namespace['get_flag_dict']()))\napp.run(capture)\n")
        stub.chmod(0o700)
        for armidx,arm in enumerate(ARMS):
            probe=staging/"nocur"
            env=flags_for_job(armidx,1,"tillicum","1g.18gb")
            env.update(OG_PYTHON=str(stub),JAX_PLATFORMS="cpu")
            subprocess.run(["bash","cubes.sh","triple","arm-confirm"],cwd=probe,env=env,check=True)
            generated=probe/f"runs/confirm-1/seed-9/{arm}"
            intended=json.loads((generated/"captured.json").read_text())
            require(intended["agent"]["value_p_curgoal"]==0 and intended["agent"]["value_p_trajgoal"]==.7 and intended["agent"]["value_p_randomgoal"]==.3,"nocur")
            for seed in SEEDS:
                directory=old/f"runs/confirm-611396/seed-{seed}/{arm}"
                flags,=directory.glob("dummy/triple/*/flags.json")
                previous=json.loads(flags.read_text())
                candidate=json.loads(json.dumps(intended))
                candidate["seed"]=seed
                for item in (previous,candidate):item.pop("save_dir")
                original_sampler=(previous["agent"]["value_p_curgoal"],previous["agent"]["value_p_trajgoal"])
                candidate["agent"].update(value_p_curgoal=.2,value_p_trajgoal=.5)
                if arm=="arm-drop-both":
                    learner_equal=(generated/"gciql_arm.py").read_bytes()==(directory/"gciql_arm.py").read_bytes()
                else: learner_equal=True
                home=Path.cwd()
                os.chdir(old)
                try:
                    records,folder=read_run(("gciql","triple",arm),"611396",seed)
                    hardware=platform_key(verify_default(folder))
                finally:os.chdir(home)
                import re
                number=re.search(r"_s_(\d+)\.",flags.parent.name)[1]
                log=(old/f"logs/cube-{number}.log").read_text()
                checks=dict(flags_match=candidate==previous and original_sampler==(.2,.5),
                            learner_match=learner_equal and (work/"upstream").resolve()==(old/"upstream").resolve(),
                            entry_match=(generated/"main.py").read_bytes()==(directory/"main.py").read_bytes(),
                            launcher_match=(work/"cubes.sh").read_bytes()==(old/"cubes.sh").read_bytes(),
                            support_match=all((work/x).resolve()==(old/x).resolve() for x in ("support","extra","data")),
                            hardware_match=hardware==HARDWARE and "MUJOCO_GL=egl" in log,
                            evaluation_match=[x["step"] for x in records]==[100000,800000,900000,1000000]
                                             and len(list(flags.parent.glob("params_*.pkl")))==10)
                rows.append(dict(condition=arm,seed=seed,**checks,flag_differences=" ".join(k for k in sorted(set(candidate)|set(previous)) if candidate.get(k)!=previous.get(k)),match=all(checks.values())))
    write_once(work/"results/nocur_reference_audit.csv",rows)
    return all(r["match"] for r in rows)


def settled_balance(work, live, rate):
    # The ledger can lag recently completed arrays. Also price this entire round
    # from its recorded opening balance and actual Slurm element runtimes.
    counts={"613037":1,"613038":1,**{str(j):8 for j in range(613061,613067)},
            "613069":56,"613071":1,"613072":1,"614484":2,"614485":2,"614486":1,"615633":3}
    phase_a=work/"receipts/phase-a.id"
    if phase_a.exists():
        counts[phase_a.read_text().strip()]=1
    raw=subprocess.check_output(["sacct","-XnP","--array","-j",",".join(counts),
                                 "-o","JobID%60,State,ElapsedRaw"],text=True)
    elapsed={job:[] for job in counts}
    for line in raw.splitlines():
        job,state,seconds=line.split("|")
        require(state in ("COMPLETED","TIMEOUT"),(job,state))
        elapsed[job.split("_")[0]].append(int(seconds))
    require(all(len(elapsed[j])==n for j,n in counts.items()),"settled job accounting")
    return min(live,26.42-rate*sum(sum(x) for x in elapsed.values())/3600)


def submit(work):
    from refined_submit import accounting, headroom, RATE
    from tillicum_study import queue,wall_hours
    require((work/"receipts/prereg-commit").read_text().strip(),"preregistration")
    for suffix,digest in zip(("","-val"),HASHES["cube-triple"]):
        check_file(work/f"data/cube-triple-play-v0{suffix}.npz",digest)
    try:
        reuse=audit(work)
    except (FileNotFoundError,ValueError) as error:
        # Missing or incompatible archived evidence requires both fresh references.
        if not (work/"results/nocur_reference_audit.csv").exists():
            write_once(work/"results/nocur_reference_audit.csv",[dict(match=False,reason=str(error))])
        reuse=False
    count=8 if reuse else 16
    receipt=work/"receipts/full.id"
    if receipt.exists():
        require(receipt.read_text().strip().isdigit(),receipt)
        return
    history=accounting("611396")
    require(len(history)==20 and all(r[1:3]==["COMPLETED","0:0"] for r in history),"measured runtime")
    minutes=5*math.ceil(max(int(r[3]) for r in history)*1.2/300)
    balance=headroom()
    jobs=queue()
    cost=sum(RATE*wall_hours(limit) for _,limit in jobs)
    ceiling=count*minutes*RATE/60
    available=settled_balance(work,balance,RATE)
    fits=available-cost-ceiling>=5.
    write_once(work/"results/nocur_budget.csv",[dict(reused=bool(reuse),runs=count,wall_minutes=minutes,
               live_balance_usd=balance,effective_balance_usd=available,queued_wall_usd=cost,new_wall_usd=ceiling,after_wall_usd=available-cost-ceiling,fits=fits)])
    if not fits:
        print("Budget below reserve. The standalone four-condition configuration is ready.")
        return
    command=["sbatch","--parsable","-A","stf","-p","gpu-h200-mig","--qos=normal","--gpus=1",
             "-c","1","--mem=28G","-t",str(minutes),f"--array=0-{count-1}","-J","gciql-nocur",
             "-o","logs/nocur-%A_%a.log"]
    if jobs:command.append("--dependency=afterany:"+":".join(sorted({j for j,_ in jobs})))
    command += ["--wrap",sys.executable+" -Bu nocur_screen.py element"]
    with receipt.open("x") as stream:
        print("pending",file=stream,flush=True)
        job=subprocess.check_output(command,text=True).strip().split(";")[0]
        require(job.isdigit(),job)
        stream.seek(0);stream.truncate();print(job,file=stream)
    print("Submitted",job,flush=True)


def element(work,index,job,platform,profile):
    mode="nocur" if index<8 else "cur"
    root=work/mode
    subprocess.run(["bash","cubes.sh","triple","arm-confirm"],cwd=root,
                   env=flags_for_job(index%8,job,platform,profile),check=True)


def report(work,portable=False):
    job=(work/"receipts/full.id").read_text().strip()
    reuse=False if portable else read_csv(work/"results/nocur_budget.csv")[0]["reused"]=="True"
    if not portable:
        require({f"{job}_{i}" for i in range(8 if reuse else 16)}<=completed([job]),"complete array")
    records=[]
    totals={}
    devices=set()
    for mode in ("cur","nocur"):
        source=(work/ORIGINAL).resolve() if reuse and mode=="cur" else work/mode
        run="611396" if reuse and mode=="cur" else job
        os.chdir(source)
        try:
            for arm in ARMS:
                label=arm if mode=="cur" else arm+"-nocur"
                for seed in SEEDS:
                    checkpoints,folder=read_run(("gciql","triple",arm),run,seed)
                    device=platform_key(verify_default(folder))
                    devices.add(device)
                    cfg=json.loads((folder/"flags.json").read_text())["agent"]
                    require(tuple(cfg[k] for k in ("value_p_curgoal","value_p_trajgoal","value_p_randomgoal"))
                            ==((.2,.5,.3) if mode=="cur" else (0.,.7,.3)),folder)
                    task_counts=[sum(round(50*c[f"task{i}"]) for c in checkpoints[1:]) for i in range(1,6)]
                    score=Fraction(sum(task_counts)*100,750)
                    totals[label,seed]=score
                    records.append(dict(condition=label,seed=seed,source_job=run,success_pct=float(score),
                                        **{f"task{i}_pct":v*100/150 for i,v in enumerate(task_counts,1)}))
        finally:os.chdir(work)
    require(len(devices)==1 and (portable or devices=={HARDWARE}),devices)
    means={arm:mean(totals[arm,s] for s in SEEDS) for arm,_ in totals}
    original=means["arm-drop-both"]-means["control"]
    nocur=means["arm-drop-both-nocur"]-means["control-nocur"]
    change=means["control-nocur"]-means["control"]
    verdict="supported" if 2*nocur<=original and change>=5 else "not supported" if 5*nocur>=4*original else "partial"
    write_once(work/"results/nocur_seed_tasks.csv",records)
    write_once(work/"results/nocur_decision.csv",[dict(**{k:float(v) for k,v in means.items()},
               original_gap_pp=float(original),nocur_gap_pp=float(nocur),control_change_pp=float(change),decision=verdict)])
    lines=["### Current-state goal screen results","",
           "| Condition | Overall % | T1 | T2 | T3 | T4 | T5 |","| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in means:
        group=[x for x in records if x["condition"]==arm]
        lines.append("| "+arm+" | "+" | ".join(f"{mean(r[k] for r in group):.2f}" for k in ["success_pct",*[f"task{i}_pct" for i in range(1,6)]])+" |")
    lines+=["",f"The prespecified reading is **{verdict}**. The original masking gain was {float(original):+.2f} pp and the gain without current-goal sampling was {float(nocur):+.2f} pp. Full-goal control changed by {float(change):+.2f} pp. The decision uses integer rollout counts before rounding. Development seeds 9–12 require independent confirmation before a paper claim.","","[Per-seed and per-task rates](results/nocur_seed_tasks.csv) · [Decision](results/nocur_decision.csv)"]
    (work/"results/nocur_report.md").write_text("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("submit","element","report","portable"))
    parser.add_argument("--work",type=Path,default=Path.cwd())
    parser.add_argument("--data-dir",type=Path)
    parser.add_argument("--platform")
    parser.add_argument("--gpu-profile")
    args=parser.parse_args()
    if args.data_dir is not None: args.data_dir=args.data_dir.resolve()
    work=args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    os.chdir(work)
    for sub in ("receipts","results","logs"):Path(sub).mkdir(exist_ok=True)
    if args.action=="portable":
        require(args.platform and args.gpu_profile and args.data_dir,"platform, GPU profile and data directory")
        data=args.data_dir.resolve()
        for name,target in [(x,ROOT/x) for x in ("upstream","study_hardware.py","arm_shuffle.patch","cubes.sh")]+[("data",data)]:
            link=work/name
            if not link.exists(): link.symlink_to(target)
            require(link.resolve()==target.resolve(),link)
        for suffix,digest in zip(("","-val"),HASHES["cube-triple"]):check_file(data/f"cube-triple-play-v0{suffix}.npz",digest)
        prepare(work,work)
        portable_id="80000912"
        receipt=work/"receipts/full.id"
        if not receipt.exists():receipt.write_text(portable_id+"\n")
        require(receipt.read_text().strip()==portable_id,receipt)
        for i in range(16):
            base=work/("nocur" if i<8 else "cur")/f"runs/confirm-{portable_id}/seed-{9+i%8//2}/{ARMS[i%2]}"
            if base.exists():
                require((base/"completed.txt").read_text().strip()=="0",base)
            else:element(work,i,portable_id,args.platform,args.gpu_profile)
        report(work,True)
    elif args.action=="submit":
        prepare(work,work)
        submit(work)
    elif args.action=="element":
        element(work,int(os.environ["SLURM_ARRAY_TASK_ID"]),os.environ["SLURM_ARRAY_JOB_ID"],"tillicum","1g.18gb")
    else:report(work)


if __name__=="__main__":
    main()
