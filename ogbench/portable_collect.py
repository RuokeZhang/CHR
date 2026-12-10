"""Validate a completed tier, export a small evidence bundle, or combine validated tiers."""
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import mean

import crl_report as crl
import refined_report as refined
from confirm_report import read_csv, receipt, require, write_once
from study_hardware import tier_hardware

ROOT=Path(__file__).resolve().parent
STUDIES={"crl":crl,"refined":refined}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path,data):
    if path.exists():
        require(path.read_bytes()==data,path)
    else:
        with path.open("xb") as stream: stream.write(data)


def export_tier(study,tier,work,output):
    program=STUDIES[study]
    output=output.resolve()
    os.chdir(work)
    output.mkdir(parents=True,exist_ok=True)
    report=io.StringIO()
    with redirect_stdout(report):
        if study=="refined": refined.report(tier,only_tier=True)
        else: crl.report(tier)
    prefix=f"{study}_v1_tier{tier}"
    files={}
    for file in sorted(Path("results").glob(prefix+"_*.csv")):
        data=file.read_bytes()
        save(output/file.name,data)
        files[file.name]=digest(data)
    save(output/(prefix+".md"),report.getvalue().encode())
    checkpoints=[]
    for cell in program.TIERS[tier]:
        original_job=receipt(cell,"full").read_text().strip()
        for seed in program.SEEDS:
            job=refined.full_job(cell,seed,original_job)
            root=Path(f"runs/confirm-{job}/seed-{seed}/{cell[2]}")
            checkpoint,=root.glob(f"dummy/{cell[1]}/*/params_1000000.pkl")
            with checkpoint.open("rb") as stream:
                checksum=hashlib.file_digest(stream,"sha256").hexdigest()
            checkpoints.append(dict(learner=cell[0],environment=cell[1],condition=cell[2],seed=seed,
                                    checkpoint_bytes=checkpoint.stat().st_size,checkpoint_sha256=checksum,
                                    **json.loads((root/"hardware.json").read_text())))
    tier_hardware(checkpoints)
    manifest=dict(study=study,tier=tier,files=files,checkpoints=checkpoints)
    save(output/(prefix+".json"),(json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode())
    print(report.getvalue())


def validated_scores(study,directories):
    program=STUDIES[study]
    scores={}
    tiers=set()
    for directory in directories:
        manifests=sorted(directory.glob(f"{study}_v1_tier?.json"))
        require(manifests,directory)
        for file in manifests:
            manifest=json.loads(file.read_text())
            tier=manifest["tier"]
            require(manifest["study"]==study and tier not in tiers,file)
            tiers.add(tier)
            expected={(a,e,c,s) for a,e,c in program.TIERS[tier] for s in program.SEEDS}
            checks=manifest["checkpoints"]
            require(len(checks)==len(expected) and {(r["learner"],r["environment"],r["condition"],r["seed"]) for r in checks}==expected,file)
            identity=tier_hardware(checks)
            require(all(r["checkpoint_bytes"]>0 and len(r["checkpoint_sha256"])==64 and not r["xla_flags"] and not r["cublas_workspace"] for r in checks),file)
            for name,value in manifest["files"].items():
                require(Path(name).name==name and digest((directory/name).read_bytes())==value,name)
            name=f"{study}_v1_tier{tier}_evaluations.csv"
            require(name in manifest["files"],file)
            rows=read_csv(directory/name)
            require(tier_hardware(rows)==identity,file)
            groups=defaultdict(dict)
            for row in rows:
                key=(row["agent"],row["environment"],row["condition"],int(row["seed"]))
                step=int(row["step"])
                require(key in expected and step not in groups[key],key)
                values=[float(row[k]) for k in refined.FIELDS]
                require(all(math.isfinite(x) and 0<=x<=1 for x in values) and math.isclose(values[0],mean(values[1:]),abs_tol=1e-10),key)
                groups[key][step]=values
            require(set(groups)==expected,file)
            for cell in program.TIERS[tier]:
                scores[cell]=[]
                for seed in program.SEEDS:
                    by_step=groups[(*cell,seed)]
                    require(set(by_step)=={100000,800000,900000,1000000},file)
                    scores[cell].append([mean(c) for c in zip(*(by_step[s] for s in (800000,900000,1000000)))])
    return scores,tiers


def combined(study,directories,output,refined_exports):
    program=STUDIES[study]
    scores,tiers=validated_scores(study,directories)
    require(tiers==set(program.TIERS),"all planned tiers required for final Holm")
    output.mkdir(parents=True,exist_ok=True)
    rows=crl.family(scores) if study=="crl" else refined.secondary(scores,final=True)
    write_once(output/f"{study}_v1_secondary_all.csv",rows)
    refined.differences_table(rows)
    if study!="crl":return
    comparison=[]
    archive=defaultdict(list)
    for number in (1,2,3):
        for row in read_csv(ROOT/"results"/f"confirm_v1_tier{number}_evaluations.csv"):
            if int(row["step"])>=800000:
                archive[row["agent"],row["environment"],row["condition"]].append(float(row["overall"]))
    extra=validated_scores("refined",refined_exports)[0] if refined_exports else {}
    for environment in crl.ENVS:
        for name,cohort,table in (("gciql","17-24",archive),("gcivl","17-24",archive),
                                  ("gciql","33-40",extra),("gcivl","33-40",extra),("crl","41-48",scores)):
            row=dict(environment=environment,learner=name,seeds=cohort)
            for arm in crl.ARMS:
                values=table.get((name,environment,arm),[])
                row[arm]=100*mean(values if table is archive else (r[0] for r in values)) if values else ""
            comparison.append(row)
    write_once(output/"crl_v1_cross_learner_descriptive.csv",comparison)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest="command",required=True)
    collect=commands.add_parser("tier")
    collect.add_argument("study",choices=STUDIES)
    collect.add_argument("tier",type=int)
    collect.add_argument("--work",type=Path,required=True)
    collect.add_argument("--output",type=Path,required=True)
    merge=commands.add_parser("combine")
    merge.add_argument("study",choices=STUDIES)
    merge.add_argument("--exports",type=Path,nargs="+",required=True)
    merge.add_argument("--refined-exports",type=Path,nargs="*",default=[])
    merge.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="tier":export_tier(args.study,args.tier,args.work,args.output)
    else:combined(args.study,args.exports,args.output,args.refined_exports)
