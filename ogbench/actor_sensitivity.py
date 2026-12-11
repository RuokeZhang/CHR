"""Frozen GCIQL actor responses to matched physical shifts of the Cube Triple goal."""
import hashlib
import importlib.util
from pathlib import Path

import jax
import numpy as np
import ogbench

from confirm_report import require, write_once
from mechanism import CONDITIONS, DATA, LAGS, batched, mode, model, paired_reset, sample
from portable_setup import HASHES, check_file

RESULTS = Path("results")
SCALE = 10.
CUBE_STARTS = np.array([19,28,37])
SEEDS = range(17,25)


def official_pairs():
    env = ogbench.make_env_and_datasets(DATA["triple"], env_only=True)
    starts, goals, tasks = [], [], []
    for task in range(1,6):
        for episode in range(20):
            observation, info = paired_reset(env,task,1000000+10000*17+100*task+episode)
            starts.append(observation.copy())
            goals.append(info["goal"].copy())
            tasks.append(task)
    env.close()
    return np.stack(starts), np.stack(goals), np.array(tasks)


def direction(stream, count):
    angles = stream.uniform(0.,2*np.pi,count)
    return np.column_stack((np.cos(angles), np.sin(angles)))


def make_inputs(name, set_id, observations, goals, groups, pool):
    xyz = CUBE_STARTS[:,None]+np.arange(3)
    displacement_m = np.linalg.norm(goals[:,xyz].astype(float)-observations[:,xyz].astype(float),axis=2)/SCALE
    changed = displacement_m > .04
    keep = changed.any(axis=1)
    eligible = np.flatnonzero(keep)
    require(len(eligible)>0, name)
    coverage = [dict(input_set=name,group=g,total=int(mask.sum()),retained=int((mask & keep).sum()))
                for g,mask in [("all",np.ones(len(keep),bool)),*[(str(v),groups==v) for v in np.unique(groups)]]]
    base = goals[eligible].copy()
    cube_rng, hand_rng, ref_rng = [np.random.default_rng([20261211,set_id,key]) for key in range(3)]
    cubes = np.array([cube_rng.choice(np.flatnonzero(row)) for row in changed[eligible]])
    cube_xy = direction(cube_rng,len(base))
    hand_xy = direction(hand_rng,len(base))
    references = ref_rng.integers(len(pool),size=len(base))
    duplicate = np.all(pool[references]==base,axis=1)
    while np.any(duplicate):
        references[duplicate] = ref_rng.integers(len(pool),size=int(sum(duplicate)))
        duplicate = np.all(pool[references]==base,axis=1)
    cube = base.copy()
    cube_cols = CUBE_STARTS[cubes,None]+np.arange(2)
    cube[np.arange(len(base))[:,None],cube_cols] += .05*SCALE*cube_xy
    hand = base.copy()
    hand[:,12:14] += .05*SCALE*hand_xy
    for altered,vector,cols in ((cube,cube_xy,cube_cols),(hand,hand_xy,np.array([12,13]))):
        delta = altered.astype(float)-base.astype(float)
        np.testing.assert_allclose(delta[np.arange(len(base))[:,None],cols],.05*SCALE*vector,rtol=0,atol=1e-6)
        delta[np.arange(len(base))[:,None],cols] = 0.
        require(not np.any(delta), "coordinate leakage")
    require(np.all(changed[eligible,cubes]), "changed cube")
    schedule = dict(anchor=eligible, group=groups[eligible], cube=cubes, cube_xy=cube_xy,
                    hand_xy=hand_xy, reference_index=references)
    return (observations[eligible], dict(base=base,cube=cube,hand=hand,reference=pool[references]),schedule), coverage


def routing_and_checkpoint(condition, seed):
    root = Path("../confirm-v1")
    job = (root/f"receipts/gciql-triple-{condition}-full.id").read_text().strip()
    folder = root/f"runs/confirm-{job}/seed-{seed}/{condition}"
    checkpoint, = folder.glob("dummy/triple/*/params_1000000.pkl")
    with checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    if condition=="control":
        require("from gciql_arm import" not in (folder/"main.py").read_text(),folder)
        return None,digest
    spec = importlib.util.spec_from_file_location("archived_actor_routing", folder/"gciql_arm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.ARM_MODE==condition and module.MASK_ACTOR==(condition=="arm-drop-both"),folder)
    return module.value_goal if module.MASK_ACTOR else None,digest


def responses(agent, routing, inputs, masked):
    observations, goals, schedule = inputs
    actions = {}
    for label,goal in goals.items():
        goal = np.asarray(goal, dtype=np.float32)
        routed = np.asarray(routing(goal)) if routing is not None else goal
        if masked:
            require(np.all(routed[:,:19]==0) and np.array_equal(routed[:,19:],goal[:,19:]), "archived goal mask")
        actions[label] = batched(mode,agent,observations,routed)
        require(actions[label].shape==(len(observations),5) and np.isfinite(actions[label]).all()
                and np.max(abs(actions[label]))<=1, label)
    if masked:
        require(np.array_equal(actions["hand"],actions["base"]), "masked hand altered the action")
    summary = dict(anchors=len(observations))
    for label in ("cube","hand","reference"):
        delta = actions[label].astype(np.float64)-actions["base"]
        summary[f"d_{label}"] = float(np.linalg.norm(delta,axis=1).mean())
        if label=="reference":
            continue
        length = np.linalg.norm(delta[:,:2],axis=1)
        valid = length>0
        dot = np.sum(delta[valid,:2]*schedule[label+"_xy"][valid],axis=1)
        summary[label+"_cosine"] = float(np.mean(dot/length[valid])) if np.any(valid) else ""
        summary[label+"_cosine_n"] = int(valid.sum())
    return summary


def run():
    directory = Path("data")
    check_file(directory/"cube-triple-play-v0-val.npz",HASHES["cube-triple"][1])
    source = Path("upstream/ogbench/manipspace/envs/cube_env.py")
    code = source.read_text()
    for line in ("xyz_scaler = 10.0","(ob_info['proprio/effector_pos'] - xyz_center) * xyz_scaler",
                 "(ob_info[f'privileged/block_{i}_pos'] - xyz_center) * xyz_scaler"):
        require(line in code,line)
    require(jax.default_backend()=="gpu","expected Tillicum MIG GPU")
    observations, _, pool, _ = sample("triple")
    validation_labels = np.tile(LAGS,len(pool)//len(LAGS))
    data,coverage = {},[]
    arrays = {}
    for set_id,(name,starts,goals,groups) in enumerate((("validation",observations,pool,validation_labels),
                                                        ("official",*official_pairs()))):
        inputs, counts = make_inputs(name,set_id,starts,goals,groups,pool)
        coverage.extend(counts)
        data[name] = inputs
        arrays.update({f"{name}_{k}":v for k,v in inputs[2].items()})
    write_once(RESULTS/"actor_sensitivity_coverage.csv",coverage)
    with (RESULTS/"actor_sensitivity_schedule.npz").open("xb") as stream:
        np.savez_compressed(stream,**arrays)
    rows = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            routing,digest = routing_and_checkpoint(condition,seed)
            agent = model("triple","gciql",condition,seed)
            for name, inputs in data.items():
                rows.append(dict(input_set=name,condition=condition,seed=seed,checkpoint_sha256=digest,
                                 **responses(agent,routing,inputs,condition=="arm-drop-both")))
    write_once(RESULTS/"actor_sensitivity_seeds.csv",rows)


if __name__=="__main__":
    run()
