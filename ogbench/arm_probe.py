"""Counterfactual goal-arm probe on paired Cube Double starts and frozen policies."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import jax
import numpy as np
import ogbench
from agents.gciql import GCIQLAgent, get_config
from utils.flax_utils import restore_agent


def reset(env, task, seed):
    # The environment creates a fresh Box for each goal stabilization action.
    space = env.unwrapped.action_space
    space.seed(seed + 100000)
    with patch.object(type(env.unwrapped), 'action_space', space):
        observation, info = env.reset(seed=seed, options={'task_id': task, 'render_goal': False})
    return observation, info['goal']


def rollout(agent, env, observation, goal):
    while True:
        action = agent.sample_actions(observation, goal, seed=jax.random.PRNGKey(0), temperature=0)
        observation, _, terminated, truncated, info = env.step(np.asarray(action))
        if terminated or truncated:
            return int(info['success'])


def probe(checkpoint, output):
    flags = json.loads((checkpoint.parent / 'flags.json').read_text())
    config = get_config()
    config.alpha = 1.0
    assert flags['agent'] == json.loads(config.to_json())
    assert flags['env_name'] == 'cube-double-play-v0'
    seed = flags['seed']
    np.random.seed(seed)
    env = ogbench.make_env_and_datasets(flags['env_name'], env_only=True)
    agent = GCIQLAgent.create(seed, np.zeros((1, 37), np.float32), np.zeros((1, 5), np.float32), config)
    agent = restore_agent(agent, str(checkpoint.parent), 1000000)
    starts = [(task, 3000000 + seed * 1000 + task * 50 + episode)
              for task in range(1, 6) for episode in range(50)]
    states, goals = map(np.stack, zip(*(reset(env, *start) for start in starts)))
    donors = np.roll(goals.reshape(5, 50, 37), 1, axis=1).reshape(-1, 37)
    arm = goals.copy()
    arm[:, :19] = donors[:, :19]
    pose = goals.copy()
    pose[:, :6] = donors[:, :6]
    pose[:, 12:17] = donors[:, 12:17]
    cubes = goals.copy()
    cubes[:, 19:] = np.roll(goals, 50, axis=0)[:, 19:]
    actions = [np.asarray(agent.sample_actions(states, variant, seed=jax.random.PRNGKey(0), temperature=0))
               for variant in (goals, pose, arm, cubes)]
    result = dict(seed=seed, starts=len(starts), tasks=[], pose_tasks=[], repeat_checks=0)
    for name, changed in zip(('pose', 'arm', 'cubes'), actions[1:]):
        delta = changed - actions[0]
        result[name + '_rmse'] = float(np.sqrt(np.mean(delta ** 2)))
        result[name + '_xyz_rmse'] = float(np.sqrt(np.mean(delta[:, :3] ** 2)))
    print('Action sensitivity', result, flush=True)
    for task in range(1, 6):
        counts = dict(task=task, neither=0, clean_only=0, changed_only=0, both=0)
        pose_counts = counts.copy()
        for index in range((task - 1) * 50, (task - 1) * 50 + 10):
            outcomes = []
            for variant in (goals, arm, pose):
                initial, original_goal = reset(env, *starts[index])
                np.testing.assert_array_equal(initial, states[index])
                np.testing.assert_array_equal(original_goal, goals[index])
                outcomes.append(rollout(agent, env, initial, variant[index]))
            if index % 50 < 2:
                initial, original_goal = reset(env, *starts[index])
                assert rollout(agent, env, initial, original_goal) == outcomes[0]
                result['repeat_checks'] += 1
            for table, altered in zip((counts, pose_counts), outcomes[1:]):
                table[('neither', 'changed_only', 'clean_only', 'both')[2 * outcomes[0] + altered]] += 1
        print('Paired outcomes', counts, pose_counts, flush=True)
        result['tasks'].append(counts)
        result['pose_tasks'].append(pose_counts)
    env.close()
    output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    probe(Path(sys.argv[1]), Path(sys.argv[2]))
