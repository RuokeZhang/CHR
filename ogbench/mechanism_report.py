"""Summarize the pre-specified mechanism measurements over paired training seeds."""
import argparse
from collections import defaultdict
from hashlib import sha256
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from confirm_report import read_csv, require, write_once

SEEDS=range(17,25)
ARMS=("control","arm-drop-value","arm-drop-both")
FIELDS=("min_hand_m","final_hand_m","near_unfinished","final_cubes","cube_progress_m")
CELLS=[("triple","gciql",arm) for arm in ARMS] + [
    (env,learner,arm) for env,learner in (("triple","gcivl"),("scene","gciql")) for arm in ARMS[:2]]
RESULTS=Path("results")


def interval(values):
    require(len(values)==8 and all(math.isfinite(x) for x in values),"eight finite training-seed estimates")
    center=mean(values)
    half=t.ppf(.975,7)*stdev(values)/math.sqrt(8)
    return dict(mean=center,low=center-half,high=center+half)


def collect_offline():
    scores=defaultdict(dict)
    for env in ("triple","scene"):
        for row in read_csv(RESULTS/f"mechanism_{env}_offline.csv"):
            key=(env,row["learner"],row["condition"],row["metric"])
            seed=int(row["seed"])
            require(int(row["retained"])<=int(row["total"]) and seed not in scores[key],key)
            scores[key][seed]=float(row["value"])
    expected={(env,learner,arm,metric) for env,learner,arm in CELLS if arm!=ARMS[2]
              for metric in (["own_hand_cos","shared_hand_cos","own_cube_cos","shared_cube_cos"]
                             if learner=="gciql" else [])+(["advantage_partial_r"] if env=="triple" else [])}
    require(set(scores)==expected,"M1/M2 cells")
    return scores


def collect_rollouts():
    scores=defaultdict(dict)
    manifests,task_rows,all_episodes=[],[],[]
    resets={}
    discrepancies=[]
    for env,learner,arm in CELLS:
        for seed in SEEDS:
            prefix=f"mechanism_{env}_{learner}_{arm}_{seed}"
            rows=read_csv(RESULTS/(prefix+"_episodes.csv"))
            required=[(task,episode) for task in range(1,6) for episode in range(20)]
            require([(int(r["task"]),int(r["episode"])) for r in rows]==required,prefix)
            manifest,=read_csv(RESULTS/(prefix+"_trace.csv"))
            path=Path(manifest["trace"])
            require(sha256(path.read_bytes()).hexdigest()==manifest["sha256"],path)
            with np.load(path) as archive:
                frames,offsets,goals=archive["frames"],archive["offsets"],archive["goal_xyz"]
                require(len(offsets)==101 and offsets[0]==0 and offsets[-1]==len(frames)==int(manifest["frames"]),path)
                require(np.array_equal(np.diff(offsets)-1,[int(r["steps"]) for r in rows]),path)
                require(goals.shape==(100,4 if env=="triple" else 2,3) and np.isfinite(frames).all(),path)
                key=env,seed
                starts=frames[offsets[:-1]]
                if key in resets:
                    initial,targets=resets[key]
                    discrepancies.append(dict(environment=env,learner=learner,condition=arm,seed=seed,
                                               max_reset_xyz_diff_m=float(abs(starts-initial).max()),
                                               max_goal_xyz_diff_m=float(abs(goals-targets).max())))
                else:
                    resets[key]=(starts,goals.copy())
            manifests.append(dict(environment=env,learner=learner,condition=arm,seed=seed,**manifest))
            for r in rows:
                require((r["environment"],r["learner"],r["condition"],int(r["seed"]))==(env,learner,arm,seed),r)
                require(int(r["reset_seed"])==1000000+10000*seed+100*int(r["task"])+int(r["episode"]),r)
            all_episodes.extend(rows)
            for task in range(1,6):
                task_rows.append(dict(environment=env,learner=learner,condition=arm,seed=seed,task=task,
                                 **{m:mean(float(r[m]) for r in rows if int(r["task"])==task) for m in FIELDS}))
            for metric in FIELDS:
                scores[env,learner,arm,metric][seed]=mean(float(r[metric]) for r in rows)
    for suffix,data in (("manifest",manifests),("tasks",task_rows),("episodes",all_episodes),("resets",discrepancies)):
        write_once(RESULTS/f"mechanism_m3_{suffix}.csv",data)
    return scores


def summary(phase):
    scores=collect_offline() if phase=="offline" else collect_rollouts()
    estimates,comparisons=[],[]
    for (env,learner,arm,metric),data in scores.items():
        require(set(data)==set(SEEDS),(env,learner,arm,metric))
        estimates.append(dict(environment=env,learner=learner,condition=arm,metric=metric,
                         **interval(list(data.values())),**{f"seed_{s}":data[s] for s in SEEDS}))
    def compare(env,metric,label,terms):
        values=[sum(sign*scores[env,learner,arm,metric][s] for sign,learner,arm in terms) for s in SEEDS]
        comparisons.append(dict(environment=env,metric=metric,contrast=label,**interval(values),
                                **{f"seed_{s}":v for s,v in zip(SEEDS,values)}))
    for env,learner,arm in CELLS:
        if arm=="control":
            continue
        for metric in sorted({k[3] for k in scores if k[:3]==(env,learner,arm)}):
            compare(env,metric,f"{learner} control minus {arm}",[(1,learner,"control"),(-1,learner,arm)])
    if phase=="offline":
        compare("triple","advantage_partial_r","gciql control minus gcivl control",
                [(1,"gciql","control"),(-1,"gcivl","control")])
    else:
        for metric in FIELDS:
            compare("triple",metric,"gciql minus gcivl control-minus-value contrasts",
                    [(1,"gciql","control"),(-1,"gciql",ARMS[1]),(-1,"gcivl","control"),(1,"gcivl",ARMS[1])])
    write_once(RESULTS/f"mechanism_{phase}_estimates.csv",estimates)
    write_once(RESULTS/f"mechanism_{phase}_contrasts.csv",comparisons)
    for row in comparisons:
        print(f"| {row['environment']} | {row['metric']} | {row['contrast']} | {row['mean']:+.4f} [{row['low']:+.4f}, {row['high']:+.4f}] |")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("offline","m3"))
    summary(parser.parse_args().phase)
