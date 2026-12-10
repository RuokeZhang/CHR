"""Frozen GCIQL checkpoint diagnostics and episode-held-out object prediction."""
import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import spearmanr

from confirm_report import write_once

LAGS = np.array([10, 50, 100, 200, 400])


def examples(env, split, with_actions=False):
    name = "cube-triple" if env == "triple" else "scene"
    suffix = "-val" if split == "val" else ""
    with np.load(f"data/{name}-play-v0{suffix}.npz") as archive:
        observations = archive["observations"]
        if with_actions:
            actions = archive["actions"]
        ends = np.flatnonzero(archive["terminals"]) + 1
    assert ends[-1] == len(observations)
    starts = np.r_[0, ends[:-1]]
    rng = np.random.default_rng(9)
    anchors, episode_ids = [], []
    for episode, (begin, end) in enumerate(zip(starts, ends)):
        count = min(end-begin-LAGS[-1], 16)
        if count > 0:
            anchors.extend(begin + rng.choice(end-begin-LAGS[-1], size=count, replace=False))
            episode_ids.extend([episode]*count)
    anchors = np.array(anchors)
    sample = observations[anchors], observations[anchors[:, None] + LAGS], np.array(episode_ids)
    return (*sample, actions[anchors]) if with_actions else sample


def pair_masks(goals):
    near, far = np.array([(a,b) for a,b in combinations(range(len(LAGS)),2) if LAGS[b]-LAGS[a]>=50]).T
    scale = goals.reshape(-1,goals.shape[-1]).std(axis=0, dtype=np.float64)
    differences = (goals[:,near]-goals[:,far]) / np.where(scale > 1e-6, scale, 1.)
    arm = np.sqrt(np.mean(differences[:,:,:19]**2,axis=-1))
    world = np.sqrt(np.mean(differences[:,:,19:]**2,axis=-1))
    low_arm,high_arm = np.quantile(arm,[.25,.75])
    low_world,high_world = np.quantile(world,[.25,.75])
    masks = {"all":np.ones_like(arm,dtype=bool),
             "similar-world":(world<=low_world)&(arm>=high_arm)&(arm>0),
             "similar-arm":(arm<=low_arm)&(world>=high_world)&(world>0)}
    return near, far, masks


def order_metrics(env, arm, seed, starts, episodes, near, far, masks, values):
    rows = []
    for subset,mask in masks.items():
        first,second=values[:,near][mask],values[:,far][mask]
        if subset=="all":
            scores=values.ravel()
            lags=np.tile(LAGS,len(starts))
        else:
            scores=np.r_[first,second]
            lags=np.r_[np.broadcast_to(LAGS[near],mask.shape)[mask],np.broadcast_to(LAGS[far],mask.shape)[mask]]
        corr=float(spearmanr(scores,-lags).statistic) if len(scores)>1 else np.nan
        rows.append(dict(env=env,condition=arm,seed=seed,subset=subset,episodes=len(np.unique(episodes)),
                         starts=len(starts),pairs=len(first),coverage=mask.mean(),ties=int(np.sum(first==second)),
                         spearman=corr,ranking=np.mean((first>second)+.5*(first==second)) if len(first) else np.nan))
    return rows


def checkpoint_probe(env):
    import jax
    from agents.gciql import GCIQLAgent, get_config
    from utils.flax_utils import restore_agent

    starts,goals,episodes = examples(env,"val")
    near,far,masks = pair_masks(goals)
    rows=[]
    root=Path("../confirm-v1")
    config=get_config()
    config.alpha=1.
    width=starts.shape[-1]
    template=GCIQLAgent.create(9,np.zeros((1,width),np.float32),np.zeros((1,5),np.float32),config)

    @jax.jit
    def predict(agent, observations, targets):
        return agent.network.select("value")(observations,targets)

    observations=np.repeat(starts,len(LAGS),axis=0)
    for arm in ("control","arm-drop-value"):
        job=(root/f"receipts/gciql-{env}-{arm}-full.id").read_text().strip()
        targets=goals.reshape(-1,width).copy()
        if arm=="arm-drop-value":
            targets[:,:19]=0
        for seed in range(17,25):
            run=root/f"runs/confirm-{job}/seed-{seed}/{arm}"
            checkpoint,=run.glob(f"dummy/{env}/*/params_1000000.pkl")
            agent=restore_agent(template,str(checkpoint.parent),1000000)
            values=np.concatenate([np.asarray(predict(agent,observations[i:i+1024],targets[i:i+1024]))
                                   for i in range(0,len(targets),1024)]).reshape(len(starts),len(LAGS))
            assert np.all(np.isfinite(values))
            rows.extend(order_metrics(env, arm, seed, starts, episodes, near, far, masks, values))
    write_once(Path(f"results/{env}_value_diagnosis.csv"),rows)


def displacement_labels(env,starts,goals):
    # Normalize displacement by 4 cm for a cube, 2 cm for a slide and one state change for a button.
    scores=[np.linalg.norm(goals[:,19:22]-starts[:,19:22],axis=1)/.4]
    if env=="triple":
        scores.extend(np.linalg.norm(goals[:,p:p+3]-starts[:,p:p+3],axis=1)/.4 for p in (28,37))
    else:
        scores.extend(abs(goals[:,p]-starts[:,p]) for p in (29,33))
        scores.extend(abs(goals[:,p]-starts[:,p])/threshold for p,threshold in ((36,.36),(38,.30)))
    scores=np.stack(scores,axis=1)
    return np.where(scores.max(axis=1)>=1,scores.argmax(axis=1)+1,0)


def classifier(train_x,train_y,test_x,classes):
    average=train_x.mean(axis=0)
    scale=train_x.std(axis=0)
    scale=np.where(scale>1e-6,scale,1.)
    train_x=np.column_stack(((train_x-average)/scale,np.ones(len(train_x))))
    test_x=np.column_stack(((test_x-average)/scale,np.ones(len(test_x))))
    counts=np.bincount(train_y,minlength=classes)
    assert np.all(counts>0)
    weights=1. / (classes*counts[train_y])
    indices=np.arange(len(train_y))

    def objective(flat):
        matrix=flat.reshape(train_x.shape[1],classes)
        logits=train_x @ matrix
        normalizer=logsumexp(logits,axis=1)
        loss=weights @ (normalizer-logits[indices,train_y]) + .0005*np.sum(matrix[:-1]**2)
        probabilities=np.exp(logits-normalizer[:,None])
        probabilities[indices,train_y]-=1
        gradient=train_x.T @ (weights[:,None]*probabilities)
        gradient[:-1]+=.001*matrix[:-1]
        return loss,gradient.ravel()

    fit=minimize(objective,np.zeros(train_x.shape[1]*classes),jac=True,method="L-BFGS-B",options={"maxiter":500})
    assert fit.success, fit.message
    return (test_x @ fit.x.reshape(train_x.shape[1],classes)).argmax(axis=1)


def object_probe(env):
    starts,goals,episodes=examples(env,"train")
    width=goals.shape[-1]
    held=np.random.default_rng(10).permutation(np.unique(episodes))[:len(np.unique(episodes))//5]
    test=np.repeat(np.isin(episodes,held),len(LAGS))
    targets=goals.reshape(-1,width)
    labels=displacement_labels(env,np.repeat(starts,len(LAGS),axis=0),targets)
    classes=4 if env=="triple" else 6
    world=list(range(19,width))
    xyz=[12,13,14]
    gripper=[17,18]
    rows=[]
    for name,features in {"world":world,"effector-gripper":xyz+gripper,"world-effector":world+xyz,
                          "world-gripper":world+gripper,"world-effector-gripper":world+xyz+gripper}.items():
        predictions=classifier(targets[~test][:,features],labels[~test],targets[test][:,features],classes)
        counts=np.bincount(labels[test],minlength=classes)
        hits=np.bincount(labels[test][predictions==labels[test]],minlength=classes)
        assert np.all(counts>0)
        rows.append(dict(env=env,features=name,train_episodes=len(np.unique(episodes))-len(held),
                         test_episodes=len(held),test_examples=len(predictions),
                         balanced_accuracy=np.mean(hits/counts),accuracy=np.mean(predictions==labels[test]),
                         train_counts=" ".join(map(str,np.bincount(labels[~test],minlength=classes))),
                         test_counts=" ".join(map(str,counts)),correct_by_class=" ".join(map(str,hits))))
    write_once(Path(f"results/{env}_object_diagnosis.csv"),rows)


def screen(control_path):
    from statistics import mean
    from confirm_report import completed, read_run

    job=Path("receipts/full.id").read_text().strip()
    assert {f"{job}_{index}" for index in range(8)} <= completed([job])
    with open(control_path) as stream:
        controls=[row for row in csv.DictReader(stream) if row["arm"]=="control"]
    records, summary=[],[]
    for seed in range(9,13):
        old=[row for row in controls if int(row["seed"])==seed]
        assert sorted(int(row["step"]) for row in old)==[100000,800000,900000,1000000]
        scores={"control":mean(float(row["evaluation/overall_success"]) for row in old if int(row["step"])>=800000)}
        for arm in ("arm-joints-value","arm-drop-value"):
            rows,_=read_run(("gciql","scene",arm),job,seed)
            source=Path(f"runs/confirm-{job}/seed-{seed}/{arm}/gciql_arm.py").read_text()
            assert f"ARM_MODE = '{arm}'" in source
            records.extend(rows)
            scores[arm]=mean(row["overall"] for row in rows[1:])
        summary.append(dict(seed=seed,**scores,keep_minus_control_pp=100*(scores["arm-joints-value"]-scores["control"]),
                            keep_minus_drop_pp=100*(scores["arm-joints-value"]-scores["arm-drop-value"])))
    write_once(Path("results/scene_development_evaluations.csv"),records)
    write_once(Path("results/scene_development_screen.csv"),summary)
    for name in summary[0]:
        if name!="seed":
            print(name,mean(row[name] for row in summary))


if __name__=="__main__":
    {"checkpoint":checkpoint_probe,"object":object_probe,"screen":screen}[sys.argv[1]](sys.argv[2])
