"""Preregistered CRL analysis on seeds 41–48."""
import argparse
import math
from pathlib import Path
from statistics import mean, stdev

from confirm_report import holm, paired, read_csv, require, write_once
from refined_report import collect, differences_table

SEEDS=range(41,49)
ENVS=("triple","scene","double","puzzle-4x4")
ARMS=("control","arm-drop-value","arm-drop-both")
TIERS={level:[("crl",env,arm) for env in envs for arm in ARMS]
       for level,envs in ((1,ENVS[:2]),(2,ENVS[2:]))}
SECONDARY=[("triple","arm-drop-value","control"),
           ("scene","arm-drop-both","control"),
           ("double","arm-drop-both","control"),("puzzle-4x4","arm-drop-both","control"),
           ("triple","arm-drop-both","arm-drop-value")]


def contrast(scores,env,arm,reference):
    control=mean(v[0] for v in scores["crl",env,"control"])
    return dict(learner="crl",environment=env,condition=arm,reference=reference,
                control_success=control,floor=control<.02,
                **paired(scores["crl",env,arm],scores["crl",env,reference],SEEDS))


def critic_records(folders,environments):
    rows=[]
    for env in environments:
        for seed in SEEDS:
            left,right=[read_csv(folders[("crl",env,arm),seed]/"train.csv")
                        for arm in ("arm-drop-value","arm-drop-both")]
            for records in (left,right):
                require([int(r["step"]) for r in records]==list(range(5000,1000001,5000)),(env,seed))
            fields=sorted(k for k in left[0] if k.startswith("training/critic/"))
            require("training/critic/contrastive_loss" in fields and fields==sorted(k for k in right[0] if k.startswith("training/critic/")),"critic fields")
            differing=[(a["step"],k) for a,b in zip(left,right) for k in fields
                       if not (math.isfinite(float(a[k])) and a[k]==b[k])]
            rows.append(dict(environment=env,seed=seed,total=len(left),fields=len(fields),
                             matches=len(left)-len({step for step,k in differing}),
                             first_step=differing[0][0] if differing else "",first_metric=differing[0][1] if differing else ""))
    return rows


def family(scores):
    rows=[contrast(scores,*key) for key in SECONDARY if ("crl",key[0],key[1]) in scores]
    probabilities = [r["p"] for r in rows] + [1.] * (len(SECONDARY)-len(rows))
    for row,p in zip(rows,holm(probabilities)):
        row["holm_p"]=p
    return rows


def report(tier):
    evaluations,folders,scores=collect(tier,TIERS,SEEDS,only_tier=True)
    envs=ENVS[:2] if tier==1 else ENVS[2:]
    checks=critic_records(folders,envs)
    prefix=Path(f"results/crl_v1_tier{tier}")
    write_once(Path(f"{prefix}_evaluations.csv"),evaluations)
    write_once(Path(f"{prefix}_invariance.csv"),checks)
    if tier==1:
        primary=contrast(scores,"triple","arm-drop-both","control")
        write_once(Path(f"{prefix}_primary.csv"),[primary])
        print("### CRL primary result\n")
        differences_table([primary])
        decision="uninformative at the control floor" if primary["floor"] else (
            "supported" if primary["low_pp"]>0 else "adverse" if primary["high_pp"]<0 else "inconclusive")
        print("\nC1 is "+decision+".")
    secondary = family(scores)
    write_once(Path(f"{prefix}_secondary.csv"),secondary)
    print("\nInterim Holm across five planned tests, with missing tests assigned p=1 only for adjustment.\n")
    differences_table(secondary)
    print("\n| Environment | Condition | Overall % (SD) | T1 | T2 | T3 | T4 | T5 | Control floor |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for cell,data in scores.items():
        overall,*tasks=zip(*data)
        floor=mean(v[0] for v in scores[cell[0],cell[1],"control"])<.02
        print("| "+" | ".join([cell[1],cell[2],f"{mean(overall)*100:.2f} ({stdev(overall)*100:.2f})",
                               *[f"{mean(t)*100:.2f}" for t in tasks],"uninformative" if floor else "above floor"])+" |")
    for env in envs:
        pairs=[r for r in checks if r["environment"]==env]
        print(f"\n{env}: {sum(r['matches'] for r in pairs)}/{sum(r['total'] for r in pairs)} exact critic-log pairs.")
    if any(r["matches"]!=r["total"] for r in checks):
        print("\nInvestigate the first divergent critic metric before interpreting the actor-only contrast.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--tier",type=int,choices=TIERS,required=True)
    report(parser.parse_args().tier)
