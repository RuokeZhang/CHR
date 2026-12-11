"""Independent audit of local, already-exported run data."""
import csv
import gzip
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

p=Path(__file__).resolve().parent/"results"
with gzip.open(p/"robot_eval_episodes.csv.gz","rt") as f:
    episodes=list(csv.DictReader(f))
groups=defaultdict(list)
archived={}
with (p/"mechanism_m3_episodes.csv").open() as f:
    for r in csv.DictReader(f):
        if r["learner"]=="gciql" and r["condition"]=="control":
            archived[tuple(r[k] for k in ("environment","seed","task","episode"))]=r
matches=[]
reference_geometry=[]
for r in episodes:
    groups[r["environment"],r["condition"],int(r["seed"]),int(r["task"])].append(int(r["success"]))
    if r["condition"]!="E0" or int(r["episode"])>=20:continue
    prev=archived[tuple(r[k] for k in ("environment","seed","task","episode"))]
    assert r["reset_seed"]==prev["reset_seed"]
    matches.append((r["steps"],r["final_cubes"])==(prev["steps"],prev["final_cubes"]))
    reference_geometry.extend(abs(float(r[k])-float(prev[k])) for k in ("cube_progress_m","min_hand_m","final_hand_m"))
assert len(episodes)==10000 and len(matches)==1600 and all(len(g)==50 for g in groups.values())
with (p/"robot_eval_contrasts.csv").open() as f:
    for row in csv.DictReader(f):
        env,condition=row["environment"],row["condition"]
        diffs=[100*Fraction(sum(sum(groups[env,condition,seed,task])-sum(groups[env,"E0",seed,task]) for task in range(1,6)),250) for seed in range(17,25)]
        diff=mean(diffs)
        margin=2.3646242515927844*stdev(map(float,diffs))/math.sqrt(8)
        assert abs(float(diff)-float(row["mean_pp"]))<1e-10
        assert abs(float(diff)-margin-float(row["low_pp"]))<1e-8
        assert abs(float(diff)+margin-float(row["high_pp"]))<1e-8
assert all(matches) and max(reference_geometry)==0.0
print("Trials",len(episodes),"M3 exact steps/count",sum(matches),"/",len(matches),"max geometry discrepancy",max(reference_geometry))
