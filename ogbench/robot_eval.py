"""Evaluate frozen actors with three test-time robot-goal inputs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import jax
import numpy as np
import ogbench
from scipy.spatial import cKDTree

from confirm_report import read_csv, require, write_once
from mechanism import DATA, mode, model, paired_reset, positions
from portable_setup import HASHES, check_file

RESULTS = Path("results")
CENTER = np.array([.425, 0., 0.])
FIRST_SEED = 17


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def actor(env, seed, masked=False):
    arm = "arm-drop-both" if masked else "control"
    root = Path("../confirm-v1")
    job = (root/f"receipts/gciql-{env}-{arm}-full.id").read_text().strip()
    directory = root/f"runs/confirm-{job}/seed-{seed}/{arm}"
    checkpoint, = directory.glob(f"dummy/{env}/*/params_1000000.pkl")
    digest = file_digest(checkpoint)
    agent = model(env, "gciql", arm, seed)
    if not masked:
        return lambda obs, goal: np.asarray(mode(agent, obs, goal)), digest
    spec = importlib.util.spec_from_file_location("archived_robot_actor", directory/"gciql_arm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.ARM_MODE == arm and module.MASK_ACTOR, directory)
    archived = module.GCIQLAgent(rng=agent.rng, network=agent.network, config=agent.config)
    key = jax.random.PRNGKey(0)
    return lambda obs, goal: np.asarray(archived.sample_actions(obs, goal, seed=key, temperature=0.)), digest


def prepare_frames():
    dataset = Path("data/cube-triple-play-v0.npz")
    check_file(dataset, HASHES["cube-triple"][0])
    with np.load(dataset) as data:
        observations = data["observations"]
    median = np.median(observations[:,17])
    eligible = np.flatnonzero(observations[:,17] > median)
    require(len(eligible)>0, "no frames above the median opening")
    for name, values in (("frame_ids", eligible), ("robot_blocks", observations[eligible,:19])):
        with Path(f"receipts/{name}.npy").open("xb") as stream:
            np.save(stream, values)
    write_once(RESULTS/"robot_eval_frames.csv", [dict(training_frames=len(observations),
               above_median=len(eligible), median_encoded_opening=float(median),
               dataset_sha256=HASHES["cube-triple"][0])])


def training_bank():
    frames = np.load("receipts/frame_ids.npy", mmap_mode="r")
    blocks = np.load("receipts/robot_blocks.npy", mmap_mode="r")
    locations = blocks[:,12:15].astype(np.float64)/10. + CENTER
    return frames, blocks, cKDTree(locations)


def placed_hand(bank, observation, goal):
    frames, blocks, tree = bank
    offsets = np.array([19,28,37])[:,None]+np.arange(3)
    initial = observation[offsets].astype(np.float64)/10. + CENTER
    target = goal[offsets].astype(np.float64)/10. + CENTER
    displacement = np.linalg.norm(target-initial,axis=1)
    cube = int(np.argmax(displacement))
    require(displacement[cube]>.04, "official episode without a changed cube")
    distance, _ = tree.query(target[cube])
    candidates = np.asarray(tree.query_ball_point(target[cube], distance+1e-12))
    distances = np.linalg.norm(tree.data[candidates]-target[cube],axis=1)
    best = np.lexsort((frames[candidates], distances))[0]
    selected = candidates[best]
    return blocks[selected], dict(cube=cube, frame=int(frames[selected]), selected_m=float(distances[best]))


def episode(simulator, policy, env, seed, task, number, condition, bank=None, action_trace=None):
    reset_seed = 1000000+10000*seed+100*task+number
    observation, info = paired_reset(simulator,task,reset_seed)
    initial = observation.copy()
    official = info["goal"].copy()
    target = positions(official,env)
    start = positions(initial,env)
    initial_distances = np.linalg.norm(start-target,axis=1)
    min_hand = initial_distances[0]
    actor_goal = official.copy()
    selected = dict(cube="", frame="", selected_m="")
    if condition=="E2":
        actor_goal[:19], selected = placed_hand(bank,initial,official)
    steps = 0
    while True:
        if condition=="E1":
            actor_goal[:19] = observation[:19]
        action = policy(observation, actor_goal)
        if action_trace is not None:
            action_trace.append(action.copy())
        observation, _, terminal, truncated, info = simulator.step(action)
        distances = np.linalg.norm(positions(observation,env)-target,axis=1)
        min_hand = min(min_hand, distances[0])
        steps += 1
        if terminal or truncated:
            break
    row = dict(environment=env, seed=seed, task=task, episode=number, condition=condition,
               reset_seed=reset_seed, steps=steps, success=int(info["success"]), final_cubes=int(sum(distances[1:]<=.04)),
               cube_progress_m=float(sum(initial_distances[1:]-distances[1:])), min_hand_m=float(min_hand),
               final_hand_m=float(distances[0]), reset_hand_m=float(initial_distances[0]),
               reset_joint_rms_rad=float(np.sqrt(np.mean((initial[:6]-official[:6])**2))), **selected)
    return row, initial, official


def invariance(with_placed):
    policy, checkpoint = actor("triple",FIRST_SEED,masked=True)
    simulator = ogbench.make_env_and_datasets(DATA["triple"],env_only=True)
    comparisons = []
    for task in range(1,6):
        paths, resets = [], []
        for condition in ("E0","E1"):
            actions = []
            _, initial, goal = episode(simulator,policy,"triple",FIRST_SEED,task,0,condition,action_trace=actions)
            paths.append(np.stack(actions))
            resets.append((initial,goal))
        official,current = paths
        count = min(len(official),len(current))
        unequal = np.flatnonzero(np.any(official[:count]!=current[:count],axis=1))
        mismatches = len(unequal)+abs(len(official)-len(current))
        same_reset = all(np.array_equal(a,b) for a,b in zip(*resets))
        comparisons.append(dict(task=task, seed=FIRST_SEED, official_steps=len(official), current_steps=len(current),
                                mismatched_steps=mismatches, first_mismatch_step=int(unequal[0]) if len(unequal)
                                else count if mismatches else "",max_abs_action_diff=float(abs(official[:count]-current[:count]).max()),
                                identical_reset=same_reset, checkpoint_sha256=checkpoint))
        if mismatches or not same_reset:
            write_once(RESULTS/"robot_eval_invariance.csv", comparisons)
            raise ValueError(f"Invariance failed on task {task}")
    simulator.close()
    write_once(RESULTS/"robot_eval_invariance.csv", comparisons)
    if with_placed:
        prepare_frames()


def evaluate(index, include_scene, with_placed):
    checks = read_csv(RESULTS/"robot_eval_invariance.csv")
    require(len(checks)==5 and all(r["mismatched_steps"]=="0" and r["identical_reset"]=="True" for r in checks),"invariance gate")
    require(0<=index<(80 if include_scene else 40), index)
    env = "triple" if index<40 else "scene"
    seed,task = FIRST_SEED + index%40//5, 1+index%5
    policy,digest = actor(env, seed)
    bank = training_bank() if env=="triple" and with_placed else None
    conditions = ("E0","E1","E2") if bank is not None else ("E0","E1")
    simulator = ogbench.make_env_and_datasets(DATA[env],env_only=True)
    rows = []
    for number in range(50):
        baseline = None
        for condition in conditions:
            row,initial,official = episode(simulator,policy,env,seed,task,number,condition,bank)
            if baseline is None:
                baseline = (initial,official)
            else:
                require(np.array_equal(initial,baseline[0]) and np.array_equal(official,baseline[1]),(env,seed,task,number))
            rows.append(dict(row,checkpoint_sha256=digest))
    simulator.close()
    write_once(RESULTS/f"robot_eval_{env}_{seed}_{task}.csv",rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("gate","screen"))
    parser.add_argument("--scene",action="store_true")
    parser.add_argument("--placed",action="store_true")
    args = parser.parse_args()
    if args.stage=="gate":
        invariance(args.placed)
    else:
        evaluate(int(os.environ["SLURM_ARRAY_TASK_ID"]),args.scene,args.placed)
