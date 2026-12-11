"""Price and submit default-compiled full arrays on Tillicum, one tier at a time."""
import argparse
import csv
import math
import os
from pathlib import Path
from statistics import mean
import subprocess

from confirm_report import completed, read_run, receipt, require, write_once
from refined_submit import archived, headroom, RATE, RESERVE
from study_hardware import verify_default

ENVS=("triple","scene","double","puzzle-4x4")
ARMS={"refined":("control","arm-drop-both","joints-drop-value","joints-drop-both"),
      "crl":("control","arm-drop-value","arm-drop-both")}


def queue():
    output=subprocess.check_output(["squeue","-hr","-u","cutecat","-p","gpu-h200-mig","-o","%F|%l"],text=True)
    return [line.split("|") for line in output.splitlines()]


def wall_hours(limit):
    days,sep,clock=limit.partition("-")
    if not sep: clock,days=days,"0"
    fields=list(map(int,clock.split(":")))
    seconds=sum(v*60**i for i,v in enumerate(reversed(fields)))
    return int(days)*24+seconds/3600


def costs(study,env):
    if study=="refined":
        avg,maximum,_=archived(("gciql",env,"control"))
        return avg,5*math.ceil(1.18*maximum/300)
    with Path("results/crl_v1_timing.csv").open() as stream:
        pilots=list(csv.DictReader(stream))
    estimates={p["environment"]:float(p["projected_seconds"]) for p in pilots if p["compiler"]=="default"}
    require(set(estimates)=={"triple","scene"}, "default timing")
    seconds=estimates.get(env,max(estimates.values()))
    return seconds,5*math.ceil(1.15*seconds/300)


def submit_tier(study,tier,mechanism_round=False):
    reserve = RESERVE
    if mechanism_round:
        require((study,tier)==("crl",1) and Path("receipts/dec10-amendment").read_text().strip()=="a1ab853", "round authorization")
        reserve = 5

    require(Path.cwd().name==f"{study}-default-v1",Path.cwd())
    require(Path("receipts/prereg-commit").read_text().strip(),"preregistration")
    require(study=="refined" or tier==1,"Tillicum tier assignment")
    agent="gciql" if study=="refined" else "crl"
    starts=33 if study=="refined" else 41
    envs=ENVS[:2] if tier==1 else ENVS[2:]
    cells=[(agent,e,a) for e in envs for a in ARMS[study]]
    if study=="crl" or tier==2:
        previous=Path("../refined-default-v1/receipts")
        count=len(list(previous.glob("gciql-*-full.id")))
        require(count==(16 if study=="crl" else 8) or (tier==2 and count>=8),"preceding submissions")
    jobs={c:receipt(c,"smoke").read_text().strip() for c in cells}
    successful=completed(jobs.values())
    for cell,job in jobs.items():
        require(f"{job}_0" in successful,(cell,job))
        _,folder=read_run(cell,job,9,smoke=True)
        verify_default(folder)
    pricing={env:costs(study,env) for env in envs}
    expected=sum((8*len(ARMS[study]))*pricing[e][0]*RATE/3600 for e in envs)
    maximum=sum((8*len(ARMS[study]))*pricing[e][1]*RATE/60 for e in envs)
    todo=[c for c in cells if not receipt(c,"full").exists()]
    for cell in cells:
        if cell not in todo: require(receipt(cell,"full").read_text().strip().isdigit(),cell)
    if not todo: return
    existing=queue()
    held=sum(wall_hours(limit)*RATE for _,limit in existing)
    room=headroom()
    remaining=sum(8*pricing[c[1]][1]*RATE/60 for c in todo)
    print(f"{study} tier {tier}, expected USD {expected:.2f}, wall-limit USD {maximum:.2f}, "
          f"headroom USD {room:.2f}, other queued liabilities USD {held:.2f}, reserve USD {reserve:.2f}",flush=True)
    require(room-held-remaining >= reserve,"tier does not fit current reservations")
    records=[dict(study=study,tier=tier,environment=e,expected_seconds=pricing[e][0],wall_minutes=pricing[e][1],
                  expected_usd=(8*len(ARMS[study]))*RATE*pricing[e][0]/3600,capacity_usd=(8*len(ARMS[study]))*RATE*pricing[e][1]/60,
                  headroom_usd=room,prior_reservations_usd=held) for e in envs]
    if not Path(f"results/{study}_v1_tier{tier}_submission.csv").exists():
        write_once(Path(f"results/{study}_v1_tier{tier}_submission.csv"),records)
    # Five lanes of eight. The first wave waits for any pre-existing allocation.
    blockers={job for job,_ in existing}
    for i,cell in enumerate(todo):
        if mechanism_round:
            liability = sum(wall_hours(limit)*RATE for _,limit in queue())
            unsubmitted = sum(8*pricing[item[1]][1]*RATE/60 for item in todo[i:])
            require(headroom()-liability-unsubmitted >= reserve, "live budget before submission")
        env,arm=cell[1:]
        if i>=5: predecessors={receipt(todo[i-5],"full").read_text().strip()}
        else: predecessors=blockers
        active={job for job,_ in queue()}
        dependencies=sorted(active & predecessors)
        name=f"{study}-t{tier}-{env}-{arm}"
        cmd=["sbatch","--parsable","--export=ALL","--array=0-7","-J",name,"-t",str(pricing[env][1])]
        if dependencies: cmd.append("--dependency=afterany:"+":".join(dependencies))
        flags=dict(os.environ,OG_AGENT=agent,OG_FIRST_SEED=str(starts),ARM_CONDITIONS=arm,
                   OG_STUDY_PLATFORM="tillicum",OG_GPU_PROFILE="1g.18gb")
        for key in ("XLA_FLAGS","CUBLAS_WORKSPACE_CONFIG","OG_REFINED"):flags.pop(key,None)
        with receipt(cell,"full").open("x") as stream:
            print("pending "+name,file=stream,flush=True)
            job=subprocess.check_output(cmd+["cubes.sh",env,"arm-confirm"],env=flags,text=True).strip().split(";")[0]
            require(job.isdigit(),job)
            stream.seek(0)
            stream.truncate()
            print(job,file=stream)
        print(name,job,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("study",choices=ARMS)
    parser.add_argument("tier",type=int,choices=(1,2))
    parser.add_argument("--mechanism-round",action="store_true")
    args=parser.parse_args()
    submit_tier(args.study,args.tier,args.mechanism_round)
