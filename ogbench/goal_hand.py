"""Endpoint hand geometry in play trajectories and official task resets."""
import csv
import gzip
from pathlib import Path

import mujoco
import numpy as np
import ogbench
from scipy.stats import spearmanr

from confirm_report import write_once
from mechanism import paired_reset
from portable_setup import HASHES, check_file

ENVS = ("cube-double", "cube-triple", "scene", "puzzle-4x4")
LAGS = (50, 100, 200, 400)
METRICS = ("objects", "any_change", "nearest_m", "within_5cm", "within_10cm",
           "within_5cm_given_change", "within_10cm_given_change", "first_m", "last_m",
           "first_minus_last_m", "tied_first", "tied_last", "same_extrema")
RESULTS = Path("results")
CENTER = np.array([.425, 0., 0.])


def xyz(observations, start):
    return observations[..., start:start+3] / 10. + CENTER


def site_geometry(env, name):
    if name.startswith("cube"):
        return []
    raw = env.unwrapped
    model = raw._model
    probe = mujoco.MjData(model)
    objects = [(f"buttonbox_joint_{i}", f"btntop_{i}") for i in range(raw._num_buttons)]
    if name == "scene":
        objects += [("drawer_slide","drawer_handle_center"),("window_slide","window_handle_center")]
    indices = [model.joint(joint).qposadr.item() for joint, _ in objects]
    sites = [model.site(site).id for _, site in objects]
    def evaluate(displacements):
        probe.qpos[indices] = displacements
        mujoco.mj_kinematics(model,probe)
        return probe.site_xpos[sites].copy()
    origins = evaluate(np.zeros(len(sites)))
    # These sites are fixed or translated by a single prismatic joint.
    slopes = (evaluate(np.full(len(sites),.01))-origins)/.01
    check = np.linspace(-.012,.018,len(sites))
    np.testing.assert_allclose(evaluate(check), origins+slopes*check[:,None], atol=1e-10)
    return list(zip(origins,slopes))


def decode(rows, name, sites):
    cubes = {"cube-double":2,"cube-triple":3,"scene":1,"puzzle-4x4":0}[name]
    positions, states, tolerances = [], [], []
    for index in range(cubes):
        pos = xyz(rows,19+9*index)
        positions.append(pos)
        states.append(pos)
        tolerances.append(.04)
    buttons = {"scene":2,"puzzle-4x4":16}.get(name,0)
    offset = 19+9*cubes
    for index in range(buttons):
        begin = offset+4*index
        origin, slope = sites[index]
        positions.append(origin + rows[:,begin+2,None]/120.*slope)
        states.append(rows[:,begin+1,None])
        tolerances.append(.5)
    if name == "scene":
        for site, column, scale in ((2,36,18.),(3,38,15.)):
            origin, slope = sites[site]
            displacement = rows[:,column,None]/scale
            positions.append(origin+displacement*slope)
            states.append(displacement)
            tolerances.append(.02)
    return xyz(rows,12),np.stack(positions,axis=1),states,tolerances


def measure(encoded, end, observed_path):
    hands, positions, states, tolerances = encoded
    distances=np.linalg.norm(positions[end]-hands[end],axis=1)
    first_times,last_times,changed=[],[],[]
    for index,(variable,tolerance) in enumerate(zip(states,tolerances)):
        if np.linalg.norm(variable[end]-variable[0]) <= tolerance:
            continue
        changed.append(index)
        if observed_path:
            path=variable[:end+1]
            first_times.append(np.flatnonzero(np.linalg.norm(path-path[0],axis=1)>tolerance)[0])
            last_times.append(1+np.flatnonzero(np.linalg.norm(path-path[-1],axis=1)>tolerance)[-1])
    nearest=min(distances[changed],default=np.nan)
    result=[len(changed),int(bool(changed)),nearest,float(nearest<=.05),float(nearest<=.10),
            float(nearest<=.05) if changed else np.nan,float(nearest<=.10) if changed else np.nan]
    if len(changed)>=2 and observed_path:
        changed=np.array(changed)
        first=changed[np.array(first_times)==min(first_times)]
        last=changed[np.array(last_times)==max(last_times)]
        first_m,last_m=distances[first].mean(),distances[last].mean()
        result.extend([first_m,last_m,first_m-last_m,len(first)>1,len(last)>1,bool(set(first)&set(last))])
    else:
        result.extend([np.nan]*6)
    return dict(zip(METRICS,result))


def sample(name):
    simulator=ogbench.make_env_and_datasets(name+"-play-v0",env_only=True)
    official,validation=[],[]
    try:
        paired_reset(simulator,1,1170100)
        sites=site_geometry(simulator,name)
        for task in range(1,6):
            for episode in range(20):
                seed=1000000+10000*17+100*task+episode
                obs,info=paired_reset(simulator,task,seed)
                encoded=decode(np.stack([obs,info["goal"]]),name,sites)
                official.append(dict(episode=seed,anchor=0,lag=0,task=task,**measure(encoded,1,False)))
    finally:
        simulator.close()
    archive=Path("data")/(name+"-play-v0-val.npz")
    check_file(archive,HASHES[name][1])
    with np.load(archive) as dataset:
        obs=dataset["observations"].astype(np.float64)
        ends=np.flatnonzero(dataset["terminals"])+1
    assert ends[-1]==len(obs)
    rng=np.random.default_rng(9)
    for episode,(begin,end) in enumerate(zip(np.r_[0,ends[:-1]],ends)):
        available=end-begin-max(LAGS)
        if available<=0:
            continue
        for offset in rng.choice(available,min(16,available),replace=False):
            start=begin+offset
            encoded=decode(obs[start:start+401],name,sites)
            for lag in LAGS:
                validation.append(dict(episode=episode,anchor=start,lag=lag,task=0,**measure(encoded,lag,True)))
    return validation,official


def summarize(rows,rng,stratified):
    values=np.array([[r[k] for k in METRICS] for r in rows],float)
    clusters,inverse=np.unique([r["episode"] for r in rows],return_inverse=True)
    sums=np.zeros((len(clusters),len(METRICS)))
    counts=np.zeros_like(sums)
    np.add.at(sums,inverse,np.nan_to_num(values))
    np.add.at(counts,inverse,np.isfinite(values))
    strata=np.zeros(len(clusters),int)
    if stratified:
        strata[inverse]=[r["task"] for r in rows]
    def ratios(num,den):
        return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
    draws=[]
    groups=[np.flatnonzero(strata==s) for s in np.unique(strata)]
    for _ in range(50):
        idx=np.hstack([rng.choice(g,size=(100,len(g)),replace=True) for g in groups])
        draws.append(ratios(sums[idx].sum(axis=1),counts[idx].sum(axis=1)))
    draws=np.vstack(draws)
    estimates=ratios(sums.sum(axis=0),counts.sum(axis=0))
    records=[]
    for col,metric in enumerate(METRICS):
        valid=draws[:,col][np.isfinite(draws[:,col])]
        low,high=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
        records.append(dict(metric=metric,mean=estimates[col],low=low,high=high,
                            eligible=int(counts[:,col].sum()),pairs=len(rows),episodes=len(clusters),
                            bootstrap_defined=len(valid)))
    return records,draws[:,METRICS.index("within_10cm")]


def run():
    rng=np.random.default_rng(20261210)
    summaries,draws=[],{}
    output=RESULTS/"goal_hand_pairs.csv.gz"
    partial=RESULTS/"goal_hand_pairs.inprogress.gz"
    with gzip.open(partial,"wt") as stream:
        writer=None
        for name in ENVS:
            val,official=sample(name)
            for source,rows in (("validation",val),("official",official)):
                if writer is None:
                    writer=csv.DictWriter(stream,fieldnames=["environment","source",*rows[0]])
                    writer.writeheader()
                writer.writerows(dict(environment=name,source=source,**r) for r in rows)
                for task in ([0,1,2,3,4,5] if source=="official" else [0]):
                    selected=[r for r in rows if task==0 or r["task"]==task]
                    table,replicates=summarize(selected,rng,source=="official")
                    summaries.extend(dict(environment=name,source=source,task=task,**row) for row in table)
                    if task==0:draws[name,source]=replicates
    if output.exists():
        with gzip.open(output,"rb") as old, gzip.open(partial,"rb") as new:
            assert old.read()==new.read(),output
        partial.unlink()
    else:
        partial.rename(output)
    write_once(RESULTS/"goal_hand_summary.csv",summaries)
    def row(name,source,metric):
        return next(r for r in summaries if (r["environment"],r["source"],r["metric"],r["task"])==(name,source,metric,0))
    decisions=[]
    gain_order=("cube-triple","puzzle-4x4","cube-double","scene")
    for source in ("validation","official"):
        diff=row("scene",source,"within_10cm")["mean"]-row("cube-triple",source,"within_10cm")["mean"]
        lo,hi=np.quantile(draws["scene",source]-draws["cube-triple",source],[.025,.975])
        decisions.append(f"{source} Scene minus Triple 10 cm proximity: {100*diff:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}]. Direction: "+("supported." if lo>0 else "opposite." if hi<0 else "inconclusive."))
        matches=[]
        for metric,sign in (("within_10cm",1),("objects",-1)):
            values=[sign*row(name,source,metric)["mean"] for name in gain_order]
            ranking=[gain_order[i] for i in np.argsort(values,kind="stable")]
            corr=spearmanr(np.arange(4),values).statistic
            matches.append(all(a<b for a,b in zip(values,values[1:])))
            decisions.append(f"{source} {metric} ranking: "+", ".join(ranking)+f" (rank correlation {corr:.2f}).")
        decisions.append(f"{source} A3: "+("matched both rankings." if all(matches) else "partially matched." if any(matches) else "neither ranking matched."))
    delta=row("cube-triple","validation","first_minus_last_m")
    direction="supported" if delta["low"]>0 else "opposite" if delta["high"]<0 else "inconclusive"
    decisions.insert(1,f"Triple first minus last distance: {100*delta['mean']:.2f} cm [{100*delta['low']:.2f}, {100*delta['high']:.2f}]. A2 direction {direction}; estimate {'reaches' if delta['mean']>=.04 else 'is below'} the 4 cm cube tolerance.")
    lines=["### Goal-hand relevance results","",*["- "+d for d in decisions],"",
           "| Source | Environment | Changed objects | Hand within 5 cm | Hand within 10 cm | Nearest changed object (cm) | First / last (cm) |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for source in ("validation","official"):
        for env in ENVS:
            def cell(metric,scale):
                entry=row(env,source,metric)
                return "unobserved" if not np.isfinite(entry["mean"]) else f"{scale*entry['mean']:.2f} [{scale*entry['low']:.2f}, {scale*entry['high']:.2f}]"
            columns=[cell(k,s) for k,s in (("objects",1),("within_5cm",100),("within_10cm",100),("nearest_m",100))]
            cols=[source,env,*columns,cell("first_m",100)+" / "+cell("last_m",100) if source=="validation" else "unobserved"]
            lines.append("| "+" | ".join(cols)+" |")
    lines+=["","Proximity columns are percentages of all pairs. Distances condition on a changed object; temporal order requires at least two. Official endpoints do not identify order. Intervals resample episodes. The four-environment ranking is descriptive. The summary includes individual official tasks, change-conditional fractions, simultaneous extrema, and eligible denominators.",
            "","[Summary and per-task intervals](results/goal_hand_summary.csv) · [Per-pair measurements](results/goal_hand_pairs.csv.gz)"]
    (RESULTS/"goal_hand_report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    RESULTS.mkdir(exist_ok=True)
    run()
