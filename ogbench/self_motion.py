"""Identify robot (self) observation features from how often they move in offline data.

Motivation: in play data the arm moves at almost every step, while objects move only while touched.
For each feature x_j, moving_fraction = share of within-episode transitions with
|x_j(t+1) - x_j(t)| > 0.01 * std(x_j). This statistic was first looked at post hoc in
action_controllability.py on the five development datasets (Double, Triple, Puzzle 4x4, Scene,
Quadruple), so those five are reported as development data only.

Rule fixed before running on any held-out dataset (no tuned threshold):
  - drop constant features (std <= 1e-6);
  - split the remaining features into two groups by the best one-dimensional two-means split of
    log10(moving_fraction) (minimum within-group sum of squares over all split points);
  - the higher group is predicted to be the robot.
Outcome per dataset, compared with the known robot block (indices 0-18) among varying features:
  exact         predicted robot set equals the robot block;
  contact_only  the only error is index 18 (binary gripper contact) predicted as world;
  fail          anything else.
Pre-registered verdict on the held-out datasets:
  supported      every held-out dataset is exact or contact_only;
  not_supported  any held-out play dataset fails;
  partial        all held-out play datasets pass but at least one noisy dataset fails.

Development result, obtained with this exact rule before any held-out file was downloaded:
Double, Triple and Quadruple contact_only; Puzzle 4x4 exact; Scene fail (cube x and z flagged as
robot: in Scene the cube moves in about 19% of steps, as often as gripper contact and joint 4).
The rule was not changed after this result.

Usage: python3 self_motion.py DATA_DIR OUTPUT_JSON
"""
import json
import os
import sys

import numpy as np

DEVELOPMENT = ['cube-double-play', 'cube-triple-play', 'puzzle-4x4-play', 'scene-play', 'cube-quadruple-play']
HELD_OUT = ['cube-single-play', 'puzzle-3x3-play', 'puzzle-4x5-play', 'puzzle-4x6-play',
            'cube-single-noisy', 'cube-double-noisy', 'cube-triple-noisy', 'scene-noisy',
            'puzzle-3x3-noisy', 'puzzle-4x4-noisy']
ROBOT_DIM = 19
CONTACT_INDEX = 18
CHANGE_TOLERANCE = 0.01
CONSTANT_STD = 1e-6


def moving_fraction(observations, terminals):
    valid = ~terminals[:-1]
    change = np.abs(observations[1:][valid] - observations[:-1][valid])
    return (change > CHANGE_TOLERANCE * observations.std(axis=0)).mean(axis=0)


def two_means_split(values):
    sorted_values = np.sort(values)
    best_error, best_threshold = np.inf, None
    for split in range(1, len(sorted_values)):
        lower, upper = sorted_values[:split], sorted_values[split:]
        error = ((lower - lower.mean()) ** 2).sum() + ((upper - upper.mean()) ** 2).sum()
        if error < best_error:
            best_error, best_threshold = error, (sorted_values[split - 1] + sorted_values[split]) / 2
    return best_threshold


def analyze(dataset, data_dir):
    with np.load(f'{data_dir}/{dataset}-v0-val.npz') as data:
        observations = data['observations'].astype(np.float64)
        terminals = data['terminals'].astype(bool)
    width = observations.shape[1]
    varying = observations.std(axis=0) > CONSTANT_STD
    fractions = moving_fraction(observations, terminals)
    log_fractions = np.log10(np.maximum(fractions, 1e-6))
    threshold = two_means_split(log_fractions[varying])
    predicted_robot = varying & (log_fractions > threshold)
    is_robot = np.arange(width) < ROBOT_DIM

    robot_missed = np.flatnonzero(is_robot & varying & ~predicted_robot)
    world_flagged = np.flatnonzero(~is_robot & varying & predicted_robot)
    if len(robot_missed) == 0 and len(world_flagged) == 0:
        outcome = 'exact'
    elif len(world_flagged) == 0 and list(robot_missed) == [CONTACT_INDEX]:
        outcome = 'contact_only'
    else:
        outcome = 'fail'
    return {
        'width': width,
        'constant_features': [int(index) for index in np.flatnonzero(~varying)],
        'threshold_moving_fraction': round(float(10 ** threshold), 4),
        'outcome': outcome,
        'robot_missed': [int(index) for index in robot_missed],
        'world_flagged_as_robot': [int(index) for index in world_flagged],
        'min_robot_moving_fraction': round(float(fractions[is_robot & varying].min()), 4),
        'max_world_moving_fraction': round(float(fractions[~is_robot & varying].max()), 4),
        'robot_moving_fraction': [round(float(value), 4) for value in fractions[:ROBOT_DIM]],
        'world_moving_fraction': [round(float(value), 4) for value in fractions[ROBOT_DIM:]],
    }


def verdict(held_out_results):
    play_failed = any(result['outcome'] == 'fail' for name, result in held_out_results.items() if '-play' in name)
    any_failed = any(result['outcome'] == 'fail' for result in held_out_results.values())
    if play_failed:
        return 'not_supported'
    return 'partial' if any_failed else 'supported'


def main():
    data_dir, output_path = sys.argv[1], sys.argv[2]
    results = {'development': {}, 'held_out': {}}
    for group, datasets in (('development', DEVELOPMENT), ('held_out', HELD_OUT)):
        for dataset in datasets:
            if not os.path.exists(f'{data_dir}/{dataset}-v0-val.npz'):
                print(f'missing {dataset}, skipped')
                continue
            result = analyze(dataset, data_dir)
            results[group][dataset] = result
            print(f'[{group}] {dataset}: {result["outcome"]} | width {result["width"]} | '
                  f'split at {result["threshold_moving_fraction"]} | min robot {result["min_robot_moving_fraction"]} '
                  f'| max world {result["max_world_moving_fraction"]} | missed {result["robot_missed"]} '
                  f'| flagged {result["world_flagged_as_robot"]}')
    if len(results['held_out']) == len(HELD_OUT):
        results['verdict'] = verdict(results['held_out'])
        print('pre-registered verdict:', results['verdict'])
    with open(output_path, 'w') as output_file:
        json.dump(results, output_file, indent=1)
    print(f'Wrote {output_path}')


if __name__ == '__main__':
    main()
