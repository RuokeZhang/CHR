"""Report validated Tier 1 endpoints by learner without pooling training-seed cohorts."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirm_report import read_csv, require, write_once
from crl_report import ARMS


def comparison():
    root=Path("results")
    cells=defaultdict(dict)
    for prefix in ("confirm_v1_tier1","confirm_v1_tier2","confirm_v1_tier3","crl_v1_tier1"):
        for row in read_csv(root/f"{prefix}_evaluations.csv"):
            env,learner,arm=row["environment"],row["agent"],row["condition"]
            if env not in ("triple","scene") or arm not in ARMS:
                continue
            key=int(row["seed"]),int(row["step"])
            bucket=cells[env,learner,arm]
            require(key not in bucket,(prefix,env,learner,arm,key))
            bucket[key]=float(row["overall"])
    rows=[]
    for env in ("triple","scene"):
        for arm in ARMS:
            row=dict(environment=env,condition=arm)
            for learner in ("gciql","gcivl","crl"):
                values=cells[env,learner,arm]
                seeds=range(41,49) if learner=="crl" else range(17,25)
                require(set(values)=={(s,t) for s in seeds for t in (100000,800000,900000,1000000)},(env,learner,arm))
                row[learner+"_pct"]=100*mean(mean(values[s,t] for t in (800000,900000,1000000)) for s in seeds)
            rows.append(row)
    write_once(root/"crl_v1_tier1_learners.csv",rows)
    print("\n| Environment | Condition | GCIQL (17–24) | GCIVL (17–24) | CRL (41–48) |")
    print("| --- | --- | ---: | ---: | ---: |")
    for row in rows:
        print("| {environment} | {condition} | {gciql_pct:.2f} | {gcivl_pct:.2f} | {crl_pct:.2f} |".format(**row))
    print("\nEntries are endpoint success percentages. Differences between learner cohorts are descriptive.")


if __name__=="__main__":
    comparison()
