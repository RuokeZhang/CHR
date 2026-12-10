"""Identify robot (self) features from offline data by how much the action explains their next value.

For each observation feature x_j, fit two least-squares predictors of x_j(t+1) within episodes:
  base: [1, x_j(t)]
  full: [1, x_j(t), quadratic features of a(t)]
The partial R^2 = 1 - SSE_full / SSE_base is the share of the feature's otherwise unexplained
one-step change that the current action accounts for. The robot's own state responds to the action
at every step; objects respond only while touched.

Rule fixed before running: a feature is classified as robot if partial R^2 >= 0.5. The result is
compared with the known robot block (indices 0-18) on Double, Triple, Puzzle and Scene, and on the
Quadruple validation set, which was never used during method development.

Usage: python3 action_controllability.py DATA_DIR OUTPUT_JSON
"""
import json
import sys

import numpy as np

ENVIRONMENTS = ['cube-double', 'cube-triple', 'puzzle-4x4', 'scene', 'cube-quadruple']
HELD_OUT = {'cube-quadruple'}
ROBOT_DIM = 19
JOINT_DIM = 12
THRESHOLD = 0.5
CONSTANT_STD = 1e-6


def quadratic_action_features(actions):
    action_dim = actions.shape[1]
    pairs = [actions[:, i] * actions[:, j] for i in range(action_dim) for j in range(i, action_dim)]
    return np.column_stack([actions] + pairs)


def sum_squared_error(design, target):
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coefficients
    return float(residual @ residual)


def analyze(env, data_dir):
    with np.load(f'{data_dir}/{env}-play-v0-val.npz') as data:
        observations = data['observations'].astype(np.float64)
        actions = data['actions'].astype(np.float64)
        terminals = data['terminals'].astype(bool)
    valid = ~terminals[:-1]
    current, following = observations[:-1][valid], observations[1:][valid]
    action_features = quadratic_action_features(actions[:-1][valid])
    ones = np.ones((len(current), 1))
    width = observations.shape[1]
    varying = observations.std(axis=0) > CONSTANT_STD

    partial_r2 = np.full(width, np.nan)
    moving_fraction = np.full(width, np.nan)
    for feature in np.flatnonzero(varying):
        own = current[:, feature:feature + 1]
        target = following[:, feature]
        base_error = sum_squared_error(np.hstack([ones, own]), target)
        full_error = sum_squared_error(np.hstack([ones, own, action_features]), target)
        partial_r2[feature] = 1 - full_error / base_error if base_error > 0 else np.nan
        change = np.abs(target - own[:, 0])
        moving_fraction[feature] = float((change > 0.01 * observations[:, feature].std()).mean())

    is_robot = np.arange(width) < ROBOT_DIM
    predicted_robot = np.nan_to_num(partial_r2, nan=0.0) >= THRESHOLD
    scored = varying
    robot_scores = partial_r2[is_robot & scored]
    world_scores = partial_r2[~is_robot & scored]
    return {
        'held_out': env in HELD_OUT,
        'width': width,
        'transitions': int(len(current)),
        'constant_features': [int(index) for index in np.flatnonzero(~varying)],
        'rule': f'partial_r2 >= {THRESHOLD}',
        'recovers_robot_block_exactly': bool((predicted_robot[scored] == is_robot[scored]).all()),
        'robot_missed': [int(index) for index in np.flatnonzero(is_robot & scored & ~predicted_robot)],
        'world_flagged_as_robot': [int(index) for index in np.flatnonzero(~is_robot & scored & predicted_robot)],
        'min_robot_partial_r2': float(np.min(robot_scores)),
        'max_world_partial_r2': float(np.max(world_scores)),
        'separable_by_some_threshold': bool(np.min(robot_scores) > np.max(world_scores)),
        'joint_block_partial_r2': [round(float(value), 4) for value in partial_r2[:JOINT_DIM]],
        'hand_block_partial_r2': [round(float(value), 4) for value in partial_r2[JOINT_DIM:ROBOT_DIM]],
        'world_partial_r2': [None if np.isnan(value) else round(float(value), 4) for value in partial_r2[ROBOT_DIM:]],
        'moving_fraction': [None if np.isnan(value) else round(float(value), 4) for value in moving_fraction],
    }


def main():
    data_dir, output_path = sys.argv[1], sys.argv[2]
    results = {env: analyze(env, data_dir) for env in ENVIRONMENTS}
    for env, result in results.items():
        label = ' (held out)' if result['held_out'] else ''
        print(f'\n== {env}{label}: width {result["width"]}, {result["transitions"]} transitions')
        print(f'exact recovery of indices 0-18: {result["recovers_robot_block_exactly"]}; '
              f'separable: {result["separable_by_some_threshold"]} '
              f'(min robot {result["min_robot_partial_r2"]:.3f}, max world {result["max_world_partial_r2"]:.3f})')
        print('robot missed:', result['robot_missed'], '| world flagged:', result['world_flagged_as_robot'],
              '| constant:', result['constant_features'])
        print('joints 0-11:', result['joint_block_partial_r2'])
        print('hand 12-18:', result['hand_block_partial_r2'])
        print('world:', result['world_partial_r2'])
    with open(output_path, 'w') as output_file:
        json.dump(results, output_file, indent=1)
    print(f'\nWrote {output_path}')


if __name__ == '__main__':
    main()
