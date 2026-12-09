"""Submit one explicit confirm-v1 stage. Run only in the isolated Slurm work directory."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

from confirm_report import TIERS, completed, read_run, receipt, require


def log(message):
    timestamp = datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(timespec="seconds")
    line = f"- {timestamp} {message}"
    print(line, flush=True)
    with Path("CONFIRM_STATUS.md").open("a") as stream:
        print(line, file=stream)


def job_id(cell, stage):
    path = receipt(cell, stage)
    number = path.read_text().strip()
    require(number.isdigit(), path)
    return number


def verify_smokes(cells):
    jobs = {cell: job_id(cell, "smoke") for cell in cells}
    successful = completed(jobs.values())
    for cell, number in jobs.items():
        require(f"{number}_0" in successful, number)
        read_run(cell, number, 9, smoke=True)


def submit(tier, stage):
    previous = [cell for level in range(1, tier) for cell in TIERS[level]]
    if stage == "full" or previous:
        verify_smokes(previous + (TIERS[tier] if stage == "full" else []))
    for cell in previous:
        job_id(cell, "full")
    Path("receipts").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    for index, cell in enumerate(TIERS[tier]):
        agent, env, arm = cell
        path = receipt(cell, stage)
        if path.exists():
            job_id(cell, stage)
            continue
        smoke = stage == "smoke"
        name = f"oc1-t{tier}-{index}-{stage}"
        command = ["sbatch", "--parsable", "--export=ALL", "--array=0" if smoke else "--array=0-7", "-J", name,
                   "-t", "00:12:00" if smoke else ("04:00:00" if env in ("triple", "scene") else "03:00:00")]
        dependencies = []
        if smoke:
            if index >= 8 and tier >= 3:
                dependencies.append("afterany:" + job_id(TIERS[tier][index-8], "smoke"))
        else:
            dependencies.append("afterok:" + job_id(cell, "smoke"))
            # Four lanes of eight runs leave eight slices for smoke tests. Release lane five only after all smokes.
            if tier <= 3 and len(previous) + index >= 4:
                predecessor = (previous + TIERS[tier])[len(previous) + index - 4]
                dependencies.append("afterany:" + job_id(predecessor, "full"))
            if tier == 4 and 0 < index < 6:
                dependencies.append("afterany:" + job_id(TIERS[4][index-1], "full"))
            if tier == 4 and index >= 6:
                dependencies.append("afterany:" + job_id(TIERS[3][index-2], "full"))
        if dependencies:
            command.append("--dependency=" + ",".join(dependencies))
        command.extend(["cubes.sh", env, "arm-confirm"])
        if smoke:
            command.append("smoke")
        environment = dict(os.environ, OG_FIRST_SEED="9" if smoke else "17", OG_AGENT=agent, ARM_CONDITIONS=arm)
        # An interrupted sbatch leaves an exclusive unresolved receipt. Reconcile with sacct before retrying.
        with path.open("x") as stream:
            print(f"pending {name}", file=stream, flush=True)
            response = subprocess.check_output(command, text=True, env=environment)
            number = response.strip().split(";")[0]
            require(number.isdigit(), path)
            stream.seek(0)
            stream.truncate()
            print(number, file=stream, flush=True)
        log(f"Tier {tier} {stage} {agent} {env} {arm} · Slurm {number} · {', '.join(dependencies) or 'no dependency'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=int, choices=TIERS, required=True)
    parser.add_argument("--stage", choices=("smoke", "full"), required=True)
    args = parser.parse_args()
    require(Path.cwd().name == "confirm-v1" and Path("CONFIRM_STATUS.md").is_file(), Path.cwd())
    require(os.environ.get("OG_PYTHON") == "/gpfs/projects/stf/cutecat/cooking/env/bin/python3", "OG_PYTHON")
    submit(args.tier, args.stage)
