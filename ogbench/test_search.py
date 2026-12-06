import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import search
from motion_goals import prefer_motion


class SearchTests(unittest.TestCase):
    def test_cap_and_resume(self):
        def proposal(directory, history):
            settings = dict(search.FIRST, window=len(history) + 6, stop=False)
            (directory / 'proposal.json').write_text(json.dumps(settings))
            return settings

        with tempfile.TemporaryDirectory() as temporary, patch.dict(search.os.environ, SLURM_JOB_END_TIME='4102444800'), \
                patch.object(search, 'ROOT', Path(temporary)), patch.object(search, 'read_score', return_value={}), \
                patch.object(search, 'propose', side_effect=proposal), patch('subprocess.run') as train, \
                patch('builtins.print'):
            search.main()
            search.main()
            self.assertEqual([int(call.args[0][4]) for call in train.call_args_list], list(range(2, 21)))
            self.assertEqual(len(json.loads((search.ROOT / 'history.json').read_text())), 21)

    def test_motion_stays_in_episode_and_preserves_value_goals(self):
        observations = np.zeros((12, 37))
        observations[4:6, 19] = 1
        observations[6:, 19] = 3
        dataset = SimpleNamespace(dataset={'observations': observations}, initial_locs=np.array([0, 6]),
                                  terminal_locs=np.array([5, 11]), sample_goals=lambda indices, *args: indices + 1)
        prefer_motion(dataset, seed=0)
        indices = np.tile([0, 6], 256)
        np.testing.assert_array_equal(dataset.sample_goals(indices, 0.2, 0.5, 0.3, True), indices + 1)
        goals = dataset.sample_goals(indices, 0, 1, 0, False)
        self.assertTrue(np.any(goals[::2] >= 4))
        self.assertTrue(np.all(goals[::2] <= 5))
        self.assertTrue(np.all(goals[1::2] == 7))
