"""Test a single policy handoff on the two Cube Double pick-and-place tasks."""
import json
from pathlib import Path
import sys

import jax
import numpy as np
import ogbench
from agents.gciql import GCIQLAgent, get_config
from arm_probe import reset
from utils.flax_utils import restore_agent


def load_agent(checkpoint, seed):
    flags = json.loads((checkpoint.parent / 'flags.json').read_text())
    config = get_config()
    config.alpha = 1.0
    assert flags['agent'] == json.loads(config.to_json())
    assert flags['env_name'] == 'cube-double-play-v0' and flags['seed'] == seed
    agent = GCIQLAgent.create(seed, np.zeros((1, 37), np.float32), np.zeros((1, 5), np.float32), config)
    return restore_agent(agent, str(checkpoint.parent), int(checkpoint.stem.split('_')[-1]))


def reached(observation, goal):
    positions = (observation[19:] - goal[19:]).reshape(2, 9)[:, :3]
    return np.linalg.norm(positions, axis=1) <= 0.4


def rollout(env, observation, goal, first, second):
    assert not reached(observation, goal).any()
    first_step = first_cube = None
    lost = False
    step = 0
    while True:
        agent = first if first_step is None else second
        action = agent.sample_actions(observation, goal, seed=jax.random.PRNGKey(0), temperature=0)
        observation, _, terminated, truncated, info = env.step(np.asarray(action))
        step += 1
        hits = reached(observation, goal)
        if first_step is None and hits.any():
            first_step = step
            first_cube = int(np.argmax(hits))
        if first_step is not None and not hits[first_cube]:
            lost = True
        if terminated or truncated:
            return dict(first_step=first_step, first_cube=first_cube, lost=lost,
                        steps=step, success=int(info['success']))


def probe(seed, checkpoints, output):
    agents = {name: load_agent(path, seed) for name, path in zip(('control', 'shuffle', 'early'), checkpoints)}
    pairs = [('control', 'control'), ('control', 'shuffle'), ('shuffle', 'shuffle'),
             ('shuffle', 'control'), ('early', 'early'), ('early', 'control')]
    env = ogbench.make_env_and_datasets('cube-double-play-v0', env_only=True)
    with output.open('w') as stream:
        for task in (2, 3):
            for episode in range(10):
                start = 4000000 + seed * 1000 + task * 50 + episode
                initial, goal = reset(env, task, start)
                prefixes = {}
                for first, second in pairs:
                    observation, target = reset(env, task, start)
                    np.testing.assert_array_equal(initial, observation)
                    np.testing.assert_array_equal(goal, target)
                    outcome = rollout(env, observation, target, agents[first], agents[second])
                    prefix = outcome['first_step'], outcome['first_cube']
                    assert prefixes.setdefault(first, prefix) == prefix
                    row = dict(seed=seed, task=task, start=start, first=first, second=second, **outcome)
                    print(json.dumps(row), file=stream, flush=True)
            print('Completed task', task, flush=True)
    env.close()


if __name__ == '__main__':
    probe(int(sys.argv[1]), list(map(Path, sys.argv[2:5])), Path(sys.argv[5]))
