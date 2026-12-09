"""Compare paired seed-9 training logs and final model parameters for the Puzzle diagnostic."""
import json
import pickle
from pathlib import Path
import sys

import numpy as np

from confirm_report import completed, read_csv, write_once


def leaves(tree):
    if isinstance(tree,dict):
        for key in sorted(tree):
            yield from leaves(tree[key])
    else:
        yield np.asarray(tree)


def compare(stage):
    arms=("control","arm-drop-value","arm-drop-both")
    jobs={(arm,rep):Path(f"receipts/c-{stage}-{arm}-{rep}.id").read_text().strip()
          for arm in arms for rep in (1,2)}
    assert {job+"_0" for job in jobs.values()} <= completed(jobs.values())
    records={}
    for (arm,rep),job in jobs.items():
        root=Path(f"runs/confirm-{job}/seed-9/{arm}")
        checkpoint,=root.glob("dummy/puzzle-4x4/*/params_20000.pkl")
        flags=json.loads(checkpoint.with_name("flags.json").read_text())
        assert flags.pop("save_dir") and flags["seed"]==9 and flags["train_steps"]==20000
        assert "if False:" in (root/"main.py").read_text()
        log=read_csv(checkpoint.with_name("train.csv"))
        assert [int(row["step"]) for row in log]==list(range(1000,20001,1000))
        with checkpoint.open("rb") as stream:
            params=pickle.load(stream)["agent"]["network"]["params"]
        code=(root/"main.py").read_bytes()
        language=(root/"gciql_arm.py").read_text().replace(f"ARM_MODE = '{arm}'","ARM_MODE = '<mode>'") if arm!="control" else ""
        records[arm,rep]=flags,log,params,code,language
    rows=[]
    for left,right in [*(( (arm,1),(arm,2) ) for arm in arms),
                       (("arm-drop-value",1),("arm-drop-both",1)),(("arm-drop-value",2),("arm-drop-both",2))]:
        first,a,weights_a,main_a,patch_a=records[left]
        second,b,weights_b,main_b,patch_b=records[right]
        assert first==second and main_a==main_b and patch_a==patch_b
        row=dict(mode=stage,first=f"{left[0]}-{left[1]}",second=f"{right[0]}-{right[1]}",job_a=jobs[left],job_b=jobs[right])
        for field in ("value/value_loss","critic/critic_loss","actor/actor_loss"):
            delta=[abs(float(p["training/"+field])-float(q["training/"+field])) for p,q in zip(a,b)]
            key=field.split("/")[0]
            row[key+"_matches"]=sum(d==0 for d in delta)
            row[key+"_first_mismatch"]=next((int(a[i]["step"]) for i,d in enumerate(delta) if d!=0),"")
            row[key+"_max_abs"]=max(delta)
        for key in ("value","critic","target_critic","actor"):
            diffs=[np.max(np.abs(x-y)) for x,y in zip(leaves(weights_a["modules_"+key]),leaves(weights_b["modules_"+key]),strict=True)]
            row[key+"_param_max_abs"]=float(max(diffs))
        rows.append(row)
    write_once(Path(f"results/puzzle_seed9_{stage}.csv"),rows)
    for row in rows:
        print(row["first"],row["second"],"value/critic records",row["value_matches"],row["critic_matches"],
              "max value/critic param differences",row["value_param_max_abs"],row["critic_param_max_abs"])


if __name__=="__main__":
    compare(sys.argv[1])
