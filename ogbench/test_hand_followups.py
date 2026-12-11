"""Synthetic checks for temporal ordering, endpoint denominators and current-goal sampling."""
import unittest
import numpy as np

from agents.gciql import get_config
from utils.datasets import Dataset, GCDataset
from goal_hand import measure


class FollowupTests(unittest.TestCase):
    def test_first_last_and_missing_path(self):
        start=np.zeros((4,2,3))
        start[1:,0,0]=.1
        start[3:,1,0]=.2
        hand=np.zeros((4,3))
        hand[-1,0]=.2
        encoded=hand,start,[start[:,i] for i in range(2)],[.04,.04]
        row=measure(encoded,3,True)
        self.assertEqual(row["objects"],2)
        self.assertAlmostEqual(row["first_minus_last_m"],.1)
        self.assertEqual(row["within_5cm"],1)
        self.assertTrue(np.isnan(measure(encoded,3,False)["first_m"]))
        empty=measure(encoded,0,False)
        self.assertEqual(empty["within_10cm"],0)
        self.assertTrue(np.isnan(empty["nearest_m"]))

    def test_pinned_sampler(self):
        values=np.arange(128)[:,None]
        terminals=(values[:,0]%32==31).astype(float)
        data=Dataset.create(observations=values,terminals=terminals)
        indices=np.tile(np.arange(128),16)
        batches=[]
        for cur,traj in ((.2,.5),(0.,.7)):
            cfg=get_config()
            cfg.value_p_curgoal=cur
            cfg.value_p_trajgoal=traj
            self.assertEqual(cfg.value_p_randomgoal,.3)
            np.random.seed(9)
            batch=GCDataset(data,cfg).sample(len(indices),idxs=indices)
            matches=indices==batch["value_goals"][:,0]
            np.testing.assert_array_equal(batch["rewards"],matches.astype(float)-1.)
            np.testing.assert_array_equal(batch["masks"],1.-matches)
            batches.append(batch)
        self.assertFalse(np.array_equal(batches[0]["value_goals"],batches[1]["value_goals"]))
        for field in ("observations","next_observations","actor_goals"):
            np.testing.assert_array_equal(batches[0][field],batches[1][field])


if __name__=="__main__":
    unittest.main()
