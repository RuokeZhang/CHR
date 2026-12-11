"""Check the official reset with the exact seed used by M3, independently of checkpoints."""
import unittest

import numpy as np
import ogbench

from mechanism import DATA, paired_reset


class PairedResetTest(unittest.TestCase):
    def test_initial_observation_and_goal_match(self):
        for env_name in DATA.values():
            left, right = [ogbench.make_env_and_datasets(env_name, env_only=True) for _ in range(2)]
            try:
                for task in range(1,6):
                    seed=1000000+10000*17+100*task
                    first, first_info=paired_reset(left,task,seed)
                    second, second_info=paired_reset(right,task,seed)
                    np.testing.assert_array_equal(first,second)
                    np.testing.assert_array_equal(first_info["goal"],second_info["goal"])
                    # Different preceding behaviour must still yield paired resets.
                    left.step(np.zeros(5))
                    right.step(np.ones(5))
            finally:
                left.close()
                right.close()


if __name__=="__main__":
    unittest.main()
