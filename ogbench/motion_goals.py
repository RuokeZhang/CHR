"""Hindsight sampling on state-based Cube Double. Change training actor goals only."""
import json
from pathlib import Path

import numpy as np


def prefer_motion(dataset, seed):
    observations = dataset.dataset['observations']
    assert observations.shape[1] == 37
    positions = observations[:, -18:].reshape(-1, 2, 9)[:, :, :3]
    starts = np.repeat(dataset.initial_locs, dataset.terminal_locs - dataset.initial_locs + 1)
    proposal = Path(__file__).with_name('proposal.json')
    settings = json.loads(proposal.read_text()) if proposal.exists() else {}
    previous = np.maximum(starts, np.arange(len(positions)) - settings.get('window', 5))
    # Cube observations scale xyz by ten. Ignore displacements below 5 mm.
    motion = np.linalg.norm(positions - positions[previous], axis=2).max(axis=1)
    motion[motion < 0.05] = 0
    print(f'Fraction of frames with cube motion: {np.mean(motion > 0):.4f}', flush=True)
    scores = motion
    if settings:
        height = positions[:, :, 2]
        scores = (settings['motion'] * motion
                  + settings['lift'] * (height - positions[previous, :, 2]).max(axis=1)
                  + settings['height'] * height.max(axis=1)
                  + settings['contact'] * observations[:, 18]
                  + settings['release'] * (observations[previous, 18] - observations[:, 18]))
    generator = np.random.default_rng(seed)
    original = dataset.sample_goals

    def sample_goals(idxs, p_curgoal, p_trajgoal, p_randomgoal, geom_sample):
        goals = original(idxs, p_curgoal, p_trajgoal, p_randomgoal, geom_sample)
        if geom_sample:
            return goals
        assert (p_curgoal, p_trajgoal, p_randomgoal) == (0.0, 1.0, 0.0)
        ends = dataset.terminal_locs[np.searchsorted(dataset.terminal_locs, idxs)]
        distances = generator.random(len(idxs))
        other = np.rint(np.minimum(idxs + 1, ends) * distances + ends * (1 - distances)).astype(int)
        choose_other = scores[other] > scores[goals]
        if settings and settings['mix'] < 1:
            choose_other &= generator.random(len(idxs)) < settings['mix']
        return np.where(choose_other, other, goals)

    dataset.sample_goals = sample_goals
