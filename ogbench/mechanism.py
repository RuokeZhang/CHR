"""Geometry of frozen confirmation policies and their critics, in world metres."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import PropertyMock, patch

import jax
import jax.numpy as jnp
import numpy as np
from agents import gciql, gcivl
from utils.flax_utils import restore_agent

from confirm_report import write_once
from scene_diagnosis import LAGS

CONDITIONS = ("control", "arm-drop-value", "arm-drop-both")
CELLS = [("triple", "gciql", arm) for arm in CONDITIONS] + [
    (env, learner, arm) for env, learner in (("triple", "gcivl"), ("scene", "gciql"))
    for arm in CONDITIONS[:2]]
DATA = {"triple": "cube-triple-play-v0", "scene": "scene-play-v0"}


def model(env, learner, arm, seed):
    root = Path("../confirm-v1")
    job = (root / f"receipts/{learner}-{env}-{arm}-full.id").read_text().strip()
    checkpoint, = (root / f"runs/confirm-{job}/seed-{seed}/{arm}/dummy/{env}").glob("*/params_1000000.pkl")
    flags = json.loads((checkpoint.parent / "flags.json").read_text())
    assert flags["seed"] == seed and flags["env_name"] == DATA[env]
    module, agent_class = (gciql, gciql.GCIQLAgent) if learner == "gciql" else (gcivl, gcivl.GCIVLAgent)
    config = module.get_config()
    for key, value in flags["agent"].items():
        config[key] = tuple(value) if isinstance(value, list) else value
    width = 46 if env == "triple" else 40
    template = agent_class.create(seed, np.zeros((1,width),np.float32), np.zeros((1,5),np.float32), config)
    return restore_agent(template, str(checkpoint.parent), 1000000)


def positions(observations, env):
    offsets = [12, 19, 28, 37] if env == "triple" else [12, 19]
    indices = np.asarray(offsets)[:, None] + np.arange(3)
    return observations[..., indices] / 10. + np.array([.425, 0., 0.])


def sample(env):
    with np.load(f"data/{DATA[env]}-val.npz") as data:
        observations, actions = data["observations"], data["actions"]
        ends = np.flatnonzero(data["terminals"]) + 1
    assert ends[-1] == len(observations)
    rng = np.random.default_rng(9)
    anchors = []
    for begin, end in zip(np.r_[0, ends[:-1]], ends):
        available = end - begin - LAGS[-1]
        if available > 0:
            anchors.extend(begin + rng.choice(available, min(16, available), replace=False))
    current = np.repeat(anchors, len(LAGS))
    future = current + np.tile(LAGS, len(anchors))
    return observations[current], observations[current+1], observations[future], actions[current]


@jax.jit
def mode(agent, observation, goal):
    return jnp.clip(agent.network.select("actor")(observation, goal).mode(), -1, 1)


def q_min(agent, observation, goal, action):
    left, right = agent.network.select("critic")(observation, goal, action)
    return jnp.minimum(left, right)


@jax.jit
def slopes(agent, observation, goal, action):
    return jax.grad(lambda act: q_min(agent, observation, goal, act).sum())(action)[..., :3]


@jax.jit
def iql_adv(agent, observation, successor, goal, action):
    return q_min(agent, observation, goal, action) - agent.network.select("value")(observation, goal)


@jax.jit
def ivl_adv(agent, observation, successor, goal, action):
    value = agent.network.select("value")
    return -1. + .99 * jnp.mean(value(successor, goal), axis=0) - jnp.mean(value(observation, goal), axis=0)


def batched(function, agent, *args):
    return np.concatenate([np.asarray(function(agent, *(x[start:start+512] for x in args)))
                           for start in range(0, len(args[0]), 512)])


def cosine(gradient, direction, valid):
    denominator = np.linalg.norm(gradient, axis=1) * np.linalg.norm(direction, axis=1)
    valid = valid & (denominator > 0)
    return np.sum(gradient[valid]*direction[valid], axis=1) / denominator[valid]


def offline(env):
    obs, successor, goal, action = sample(env)
    now, following, target = [positions(x, env) for x in (obs, successor, goal)]
    direction = target-now
    distance = np.linalg.norm(direction, axis=-1)
    progress = distance - np.linalg.norm(target-following, axis=-1)
    cube_vectors = now[:,1:] - now[:,:1]
    unfinished = distance[:,1:] > .04
    nearest = np.where(unfinished, np.linalg.norm(cube_vectors, axis=-1), np.inf).argmin(axis=1)
    cube_direction = cube_vectors[np.arange(len(now)), nearest]
    controls = np.column_stack([np.ones(len(now)), progress[:,1:].sum(axis=1)])
    def residual(values):
        return values - controls @ np.linalg.lstsq(controls, values, rcond=None)[0]
    hand_progress = residual(progress[:,0])
    rows = []
    for seed in range(17,25):
        shared = None
        for learner in (("gciql", "gcivl") if env == "triple" else ("gciql",)):
            for arm in CONDITIONS[:2]:
                agent = model(env, learner, arm, seed)
                goals = goal.copy()
                if arm != "control":
                    goals[:,:19] = 0.
                def record(metric, values):
                    assert len(values) and np.isfinite(values).all(), (env, seed, metric)
                    rows.append(dict(environment=env, learner=learner, condition=arm, seed=seed,
                                     metric=metric, value=float(np.mean(values)), retained=len(values), total=len(obs)))
                if learner == "gciql":
                    own = batched(mode, agent, obs, goal)
                    if arm == "control":
                        shared = own
                    for label, act in (("own",own),("shared",shared)):
                        gradient = batched(slopes, agent, obs, goals, act)
                        record(f"{label}_hand_cos", cosine(gradient, direction[:,0], np.ones(len(now), bool)))
                        record(f"{label}_cube_cos", cosine(gradient, cube_direction, unfinished.any(axis=1)))
                if env == "triple":
                    advantage = batched(iql_adv if learner == "gciql" else ivl_adv, agent, obs, successor, goals, action)
                    coefficient = np.corrcoef(residual(advantage), hand_progress)[0,1]
                    record("advantage_partial_r", [coefficient])
                    rows[-1]["retained"] = len(obs)
    write_once(Path(f"results/mechanism_{env}_offline.csv"), rows)


def paired_reset(simulator, task, reset_seed):
    np.random.seed(reset_seed)
    # The official goal initializer samples two settling actions. Upstream creates
    # a fresh unseeded Box on every access, even after env.reset(seed=...).
    raw = simulator.unwrapped
    space = raw.action_space
    space.seed(reset_seed)
    with patch.object(type(raw), "action_space", new_callable=PropertyMock, return_value=space):
        return simulator.reset(seed=reset_seed, options={"task_id":task,"render_goal":False})


def rollout(index):
    os.environ.setdefault("OGBENCH_DATA_DIR", str(Path("data").resolve()))
    import ogbench
    env, learner, arm = CELLS[index//8]
    seed = 17 + index%8
    agent = model(env, learner, arm, seed)
    simulator = ogbench.make_env_and_datasets(DATA[env], env_only=True)
    prefix = f"mechanism_{env}_{learner}_{arm}_{seed}"
    rows, traces, offsets, goals = [], [], [0], []
    for task in range(1,6):
        for episode in range(20):
            reset_seed = 1000000 + 10000*seed + 100*task + episode
            observation, info = paired_reset(simulator, task, reset_seed)
            goal = info["goal"].copy()
            goal_xyz = positions(goal, env)
            goals.append(goal_xyz)
            if arm == "arm-drop-both":
                goal[:19] = 0
            frames = [positions(observation, env)]
            while True:
                action = np.asarray(mode(agent, observation, goal))
                observation, _, terminal, truncated, _ = simulator.step(action)
                frames.append(positions(observation, env))
                if terminal or truncated:
                    break
            frames = np.asarray(frames)
            distances = np.linalg.norm(frames - goal_xyz, axis=-1)
            unfinished = (distances[1:,1:] > .04).any(axis=1)
            rows.append(dict(environment=env, learner=learner, condition=arm, seed=seed, task=task,
                             episode=episode, reset_seed=reset_seed, steps=len(frames)-1,
                             min_hand_m=distances[:,0].min(), final_hand_m=distances[-1,0],
                             near_unfinished=np.mean((distances[1:,0]<=.05)&unfinished),
                             final_cubes=int((distances[-1,1:]<=.04).sum()),
                             cube_progress_m=(distances[0,1:]-distances[-1,1:]).sum()))
            offsets.append(offsets[-1]+len(frames))
            traces.append(frames.astype(np.float32))
    simulator.close()
    path = Path("traces") / (prefix+".npz")
    with path.open("xb") as stream:
        np.savez_compressed(stream, frames=np.concatenate(traces), offsets=offsets, goal_xyz=np.asarray(goals))
    write_once(Path("results") / (prefix+"_episodes.csv"), rows)
    with path.open("rb") as stream:
        checksum=hashlib.file_digest(stream, "sha256").hexdigest()
    write_once(Path("results") / (prefix+"_trace.csv"), [dict(trace=str(path),sha256=checksum,
               episodes=len(rows),frames=offsets[-1],steps=offsets[-1]-len(rows))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("offline","rollout"))
    parser.add_argument("cell")
    args = parser.parse_args()
    if args.phase == "offline":
        offline(args.cell)
    else:
        rollout(int(args.cell))
