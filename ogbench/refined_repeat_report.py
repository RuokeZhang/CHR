"""Check numerical agreement on the seed-9 deterministic 20k diagnostics."""
import json
import math
from pathlib import Path
from confirm_report import completed, read_csv, receipt, require, write_once
from refined_report import ENVS, XLA, WORKSPACE
from study_hardware import tier_hardware


def report():
    rows=[]
    for agent in ("gciql","gcivl"):
        for env in ENVS:
            records=[]
            hardware=[]
            for arm in ("joints-drop-value","joints-drop-both"):
                job=receipt((agent,env,arm),"repeat").read_text().strip()
                require(f"{job}_0" in completed([job]), job)
                root=Path(f"runs/confirm-{job}/seed-9/{arm}")
                require((root/"completed.txt").read_text().strip()=="0",root)
                device=json.loads((root/"hardware.json").read_text())
                require((device["xla_flags"],device["cublas_workspace"])==(XLA,WORKSPACE),device)
                hardware.append(device)
                folder,=root.glob(f"dummy/{env}/*/flags.json")
                flags=json.loads(folder.read_text())
                require(flags["seed"]==9 and flags["train_steps"]==20000 and flags["agent"]["agent_name"]==agent,flags)
                require((folder.parent/"params_20000.pkl").stat().st_size>0,folder)
                require(not (folder.parent/"eval.csv").exists(),folder)
                records.append(read_csv(folder.parent/"train.csv"))
            key=tier_hardware(hardware)
            metric="training/critic/critic_loss" if agent=="gciql" else "training/actor/adv"
            for log in records: require([int(r["step"]) for r in log]==list(range(1000,20001,1000)),key)
            delta=[(int(a["step"]),k,abs(float(a[k])-float(b[k]))) for a,b in zip(*records)
                   for k in ("training/value/value_loss",metric) if not (math.isfinite(float(a[k])) and a[k]==b[k])]
            rows.append(dict(learner=agent,environment=env,seed=9,matches=20-len({d[0] for d in delta}),total=20,
                             first_differing_step=delta[0][0] if delta else "",max_absolute_difference=max((d[2] for d in delta),default=0),
                             platform=key[0],gpu_model=key[1],gpu_profile=key[2]))
    write_once(Path("results/refined_v1_seed9_20k_invariance.csv"),rows)
    print(rows)


if __name__=="__main__":
    report()
