"""Queue the preregistered diagnostics with exclusive receipts and a round-specific budget gate."""
import argparse
from pathlib import Path
import subprocess

from confirm_report import require
from refined_submit import headroom, RATE
from tillicum_study import queue, wall_hours


def submit(name, minutes, count, arguments, predecessors=()):
    receipt = Path(f"receipts/{name}.id")
    if receipt.exists():
        job = receipt.read_text().strip()
        require(job.isdigit(), receipt)
        return job
    existing = queue()
    liability = RATE * sum(wall_hours(limit) for _,limit in existing)
    charge = RATE * count * minutes / 60
    balance = headroom()
    print(f"{name}: available {balance:.2f}, queued wall cost {liability:.2f}, new wall cost {charge:.2f}",flush=True)
    require(balance-liability-charge >= 5., "reserve")
    # Wait for pre-existing jobs except the explicitly parallel offline pair.
    ids = {job for job, _ in existing}
    deps = ids if predecessors is None else ids & set(predecessors)
    command = ["sbatch","--parsable","-J",name,"-t",str(minutes)]
    if count>1:
        command.append(f"--array=0-{count-1}%40")
    if deps:
        command.append("--dependency=afterany:"+":".join(sorted(deps)))
    with receipt.open("x") as stream:
        print("pending "+name,file=stream,flush=True)
        job = subprocess.check_output(command+["mechanism.sh",*arguments],text=True).strip().split(";")[0]
        require(job.isdigit(),job)
        stream.seek(0)
        stream.truncate()
        print(job,file=stream)
    print(name,job,flush=True)
    return job


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("offline","rollout","ordering"))
    phase=parser.parse_args().phase
    if phase=="offline":
        predecessors={job for job,_ in queue()}
        for env in ("triple","scene"):
            submit("m12-"+env,20,1,["offline",env],predecessors)
    elif phase=="rollout":
        submit("m3-rollout",20,56,["rollout"],None)
    else:
        for env in ("triple","scene"):
            submit("crl-order-"+env,15,1,["ordering",env],None)
