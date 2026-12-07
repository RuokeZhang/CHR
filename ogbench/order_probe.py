"""Check whether the future gripper location predicts cube motion order in play data."""
import json
import sys

import numpy as np


def probe(path):
    rng = np.random.default_rng(20261206)
    dataset = np.load(path)
    observations = dataset['observations'].astype(np.float32)
    terminal = np.flatnonzero(dataset['terminals'])
    starts = np.flatnonzero(dataset['terminals'] == 0)
    last = terminal[np.searchsorted(terminal, starts)] - 1
    fraction = rng.random(len(starts))
    goals = np.rint(np.minimum(starts + 1, last) * fraction + last * (1 - fraction)).astype(int)
    cubes = observations[:, 19:].reshape(-1, 2, 9)[:, :, :3]
    moved = (np.linalg.norm(cubes[goals] - cubes[starts], axis=-1) > 0.4).all(axis=1)
    starts, goals = starts[moved], goals[moved]
    first = []
    for start, goal in zip(starts, goals):
        changed = np.linalg.norm(cubes[start + 1:goal + 1] - cubes[start], axis=-1) > 0.4
        first.append(np.argmax(changed, axis=0))
    first = np.array(first)
    unique = first[:, 0] != first[:, 1]
    goal_indices = goals[unique]
    first_cube = np.argmin(first[unique], axis=1)
    contact = observations[goal_indices, 18] > 0
    result = dict(episodes=len(terminal), starts=len(moved), both_moved=int(moved.sum()), ties=int((~unique).sum()))
    horizon = goal_indices - starts[unique]
    for label, mask in [('contact', contact), ('no_contact', ~contact),
                        ('up_to_100', horizon <= 100), ('101_to_300', (horizon > 100) & (horizon <= 300)),
                        ('over_300', horizon > 300)]:
        gripper = observations[goal_indices[mask], 12:15]
        targets = cubes[goal_indices[mask]]

        def correct(positions):
            distances = np.linalg.norm(targets - positions[:, None, :], axis=-1)
            return np.argmax(distances, axis=1) == first_cube[mask]

        observed = correct(gripper)
        shuffled = np.mean([correct(rng.permutation(gripper)) for _ in range(50)], axis=0)
        episode = np.searchsorted(terminal, goal_indices[mask])
        counts = np.bincount(episode, minlength=len(terminal))
        sums = np.bincount(episode, weights=observed - shuffled, minlength=len(terminal))
        samples = rng.integers(len(terminal), size=(2000, len(terminal)))
        bootstrap = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
        result[label] = dict(pairs=len(gripper), farther_moved_first=float(observed.mean()),
                             episode_bootstrap_delta_95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                             permuted_mean=float(np.mean(shuffled)), cube_zero_first=float(np.mean(first_cube[mask] == 0)))
    return result


if __name__ == '__main__':
    print(json.dumps(probe(sys.argv[1]), indent=2))
