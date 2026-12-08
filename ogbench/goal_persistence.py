"""Rank goal features by how long they stay predictable, without using task success predicates.

For each observation feature, compute the Pearson correlation between its value at step t and
at step t + lag inside the same episode. Features that the agent resets within a few steps
(arm pose, velocities) lose this correlation quickly; object and switch states keep it. The
proposed rule keeps features whose correlation at the selection lag reaches the threshold and
compares the kept set against the hand-written task masks used in the actor/value experiments.

Usage: python3 goal_persistence.py DATA_DIR OUTPUT_JSON
"""
import json
import sys

import numpy as np

ENVIRONMENTS = ['cube-double', 'cube-triple', 'puzzle-4x4', 'scene']
LAGS = [1, 10, 50, 100, 200, 300, 500]
SELECTION_LAG = 100
THRESHOLDS = [0.3, 0.5, 0.7, 0.9]
SELECTION_THRESHOLD = 0.5
CONSTANT_STD = 1e-6

ARM_NAMES = ([f'joint_pos_{i}' for i in range(6)] + [f'joint_vel_{i}' for i in range(6)]
             + ['effector_x', 'effector_y', 'effector_z', 'effector_yaw_cos', 'effector_yaw_sin',
                'gripper_opening', 'gripper_contact'])
CUBE_PARTS = ['x', 'y', 'z', 'quat_0', 'quat_1', 'quat_2', 'quat_3', 'yaw_cos', 'yaw_sin']
BUTTON_PARTS = ['off', 'on', 'pos', 'vel']


def feature_names(env, width):
    names = list(ARM_NAMES)
    cube_count = {'cube-double': 2, 'cube-triple': 3, 'scene': 1}.get(env, 0)
    for cube in range(cube_count):
        names += [f'cube{cube}_{part}' for part in CUBE_PARTS]
    button_count = {'puzzle-4x4': 16, 'scene': 2}.get(env, 0)
    for button in range(button_count):
        names += [f'button{button}_{part}' for part in BUTTON_PARTS]
    if env == 'scene':
        names += ['drawer_pos', 'drawer_vel', 'window_pos', 'window_vel']
    assert len(names) == width, (env, len(names), width)
    return names


def manual_mask(width):
    # Same indices as task_goal in arm_shuffle.patch.
    index = np.arange(width)
    if width == 83:
        return (index >= 19) & ((index - 19) % 4 < 2)
    if width == 40:
        return np.isin(index, [19, 20, 21, 28, 29, 32, 33, 36, 38])
    assert width in (37, 46)
    return (index >= 19) & ((index - 19) % 9 < 3)


def split_episodes(observations, terminals):
    episode_ends = np.flatnonzero(terminals) + 1
    assert episode_ends[-1] == len(observations)
    return np.split(observations, episode_ends[:-1])


def lagged_correlation(episodes, lag):
    starts = np.concatenate([episode[:-lag] for episode in episodes if len(episode) > lag])
    ends = np.concatenate([episode[lag:] for episode in episodes if len(episode) > lag])
    starts = starts - starts.mean(axis=0)
    ends = ends - ends.mean(axis=0)
    denominator = np.sqrt((starts ** 2).mean(axis=0) * (ends ** 2).mean(axis=0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (starts * ends).mean(axis=0) / denominator


def agreement(selected, reference, varying):
    selected, reference = selected & varying, reference & varying
    true_positive = int((selected & reference).sum())
    return {
        'kept': int(selected.sum()),
        'manual_kept': int(reference.sum()),
        'precision': true_positive / max(int(selected.sum()), 1),
        'recall': true_positive / max(int(reference.sum()), 1),
        'exact_match': bool((selected == reference).all()),
    }


def analyze(env, data_dir):
    with np.load(f'{data_dir}/{env}-play-v0-val.npz') as data:
        observations = data['observations'].astype(np.float64)
        terminals = data['terminals']
    width = observations.shape[1]
    names = feature_names(env, width)
    episodes = split_episodes(observations, terminals)
    varying = observations.std(axis=0) > CONSTANT_STD
    correlations = {lag: np.where(varying, lagged_correlation(episodes, lag), np.nan) for lag in LAGS}
    reference = manual_mask(width)
    arm_dropped = np.arange(width) >= len(ARM_NAMES)

    sweep = {}
    for lag in LAGS:
        for threshold in THRESHOLDS:
            selected = np.nan_to_num(correlations[lag], nan=-1.0) >= threshold
            sweep[f'lag{lag}_thr{threshold}'] = agreement(selected, reference, varying)

    selected = np.nan_to_num(correlations[SELECTION_LAG], nan=-1.0) >= SELECTION_THRESHOLD
    features = [{
        'index': index,
        'name': names[index],
        'constant': not bool(varying[index]),
        'manual_keep': bool(reference[index]),
        'auto_keep': bool(selected[index]),
        'correlation': {str(lag): None if np.isnan(correlations[lag][index]) else round(float(correlations[lag][index]), 4)
                        for lag in LAGS},
    } for index in range(width)]
    return {
        'width': width,
        'episodes': len(episodes),
        'constant_features': [names[index] for index in np.flatnonzero(~varying)],
        'selection': agreement(selected, reference, varying),
        'arm_only_drop_vs_manual': agreement(arm_dropped, reference, varying),
        'auto_minus_manual': [names[index] for index in np.flatnonzero(selected & ~reference & varying)],
        'manual_minus_auto': [names[index] for index in np.flatnonzero(reference & ~selected & varying)],
        'sweep': sweep,
        'features': features,
    }


def print_report(env, result):
    print(f'\n== {env}: width {result["width"]}, {result["episodes"]} episodes, '
          f'rule corr(lag {SELECTION_LAG}) >= {SELECTION_THRESHOLD}')
    header = 'feature'.ljust(18) + 'man auto ' + ' '.join(f'lag{lag:>4}' for lag in LAGS)
    print(header)
    for feature in result['features']:
        if feature['constant']:
            continue
        values = ' '.join('   nan ' if feature['correlation'][str(lag)] is None
                          else f'{feature["correlation"][str(lag)]:7.3f}' for lag in LAGS)
        print(f'{feature["name"]:<18}{"K" if feature["manual_keep"] else ".":>3} '
              f'{"K" if feature["auto_keep"] else ".":>4} {values}')
    print('constant:', ', '.join(result['constant_features']) or 'none')
    print('selection vs manual:', result['selection'])
    print('arm-only drop vs manual:', result['arm_only_drop_vs_manual'])
    print('auto keeps, manual drops:', result['auto_minus_manual'])
    print('manual keeps, auto drops:', result['manual_minus_auto'])


def main():
    data_dir, output_path = sys.argv[1], sys.argv[2]
    results = {
        'selection_lag': SELECTION_LAG,
        'selection_threshold': SELECTION_THRESHOLD,
        'lags': LAGS,
        'environments': {env: analyze(env, data_dir) for env in ENVIRONMENTS},
    }
    for env, result in results['environments'].items():
        print_report(env, result)
    with open(output_path, 'w') as output_file:
        json.dump(results, output_file, indent=1)
    print(f'\nWrote {output_path}')


if __name__ == '__main__':
    main()
