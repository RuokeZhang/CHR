"""Compare the eight archived control runs with the pinned screen settings."""
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import subprocess

from confirm_report import read_csv, require, write_once
from portable_setup import HASHES, check_file
from robot_screen_submit import ARCHIVES


def config(path):
    return {k:v for k,v in json.loads(path.read_text()).items() if k not in ("seed","save_dir")}


def audit():
    rows=[]
    for env,job in ARCHIVES.items():
        name="cube-triple" if env=="triple" else "scene"
        previous=Path("../triple-warmup-v1" if env=="triple" else "../task-baseline-v1")
        recent_job="604820" if env=="triple" else "604824"
        reference=Path(f"../refined-default-v1/runs/confirm-{recent_job}/seed-33/control")
        recent_flags,=reference.rglob("flags.json")
        for suffix,digest in zip(("","-val"),HASHES[name]):
            check_file(Path("data")/f"{name}-play-v0{suffix}.npz",digest)
        raw=subprocess.check_output(["sacct","-XnP","--array","-j",job,"-o","JobIDRaw%30,State,Partition,AllocTRES%90"],text=True)
        accounting={r[0]:r[1:] for r in (s.split("|") for s in raw.splitlines())}
        for seed in range(9,13):
            root=previous/f"runs/confirm-{job}/seed-{seed}/control"
            flags,=root.rglob("flags.json")
            raw_job=re.search(r"_s_(\d+)\.",flags.parent.name)[1]
            log=(previous/f"logs/cube-{raw_job}.log").read_text()
            state,partition,resources=accounting[raw_job]
            require(state=="COMPLETED",raw_job)
            scores=read_csv(flags.parent/"eval.csv")
            checkpoints=sorted(int(p.stem.split("_")[-1]) for p in flags.parent.glob("params_*.pkl"))
            matches=dict(same_entry=(root/"main.py").read_bytes()==(reference/"main.py").read_bytes(),
                         same_flags=config(flags)==config(recent_flags) and json.loads(flags.read_text())["seed"]==seed,
                         same_sources=(previous/"upstream").resolve()==Path("upstream").resolve(),
                         same_data=(previous/"data").resolve()==Path("data").resolve(),
                         same_reset="env.reset(seed=1000000 + 100 * FLAGS.seed + i // 100000)" in (root/"main.py").read_text(),
                         same_evaluations=[int(r["step"]) for r in scores]==[100000,800000,900000,1000000],
                         same_checkpoints=checkpoints==list(range(100000,1000001,100000)),
                         same_hardware=partition=="gpu-h200-mig" and "gres/gpu:h200_1g.18gb=1" in resources,
                         same_gl="MUJOCO_GL=egl" in log)
            backend="glfw" if "Successfully imported OpenGL backend: glfw" in log else ("egl" if matches["same_gl"] else "unverified")
            rows.append(dict(environment=env,seed=seed,original_job=job,element_job=raw_job,
                             learner_sha256=hashlib.sha256(Path("upstream/impls/agents/gciql.py").read_bytes()).hexdigest(),
                             entry_sha256=hashlib.sha256((root/"main.py").read_bytes()).hexdigest(),
                             archived_gl=backend,screen_gl="egl",success_pct=100*mean(float(r["evaluation/overall_success"]) for r in scores[1:]),
                             **matches,match=all(matches.values())))
    write_once(Path("results/robot_screen_control_audit.csv"),rows)
    choice="reuse" if all(row["match"] for row in rows) else "fresh"
    decision=Path("receipts/control-decision")
    if not decision.exists():
        with decision.open("x") as stream:print(choice,file=stream)
    require(decision.read_text().strip()==choice,decision)
    for row in rows:print(row["environment"],row["seed"],[k for k,v in row.items() if k.startswith("same_") and not v])
    print("Screen controls:",choice)


if __name__=="__main__":
    audit()
