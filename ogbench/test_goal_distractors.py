"""Regression checks on synthetic episodes. No benchmark outcomes are read."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import importlib.util
import os

import numpy as np

from distractor_study import SEEDS, anchors, descriptive_reading, gradient_summary, interval, verdict
from goal_distractors import CONDITIONS, EvalDistractor, donors, episode_layout, split_features, validation


def synthetic(lengths):
    rng = np.random.default_rng(81)
    actions = rng.normal(size=(sum(lengths)+len(lengths),5)).astype(np.float32)
    final = np.zeros(len(actions),bool)
    final[np.cumsum(np.asarray(lengths)+1)-1] = True
    actions[final] = 10000
    return actions,final


class Distractors(unittest.TestCase):
    def test_descriptive_reference_boundaries(self):
        cases = [
            ("20", "23.90", "favours attraction by controllable features"),
            ("33.89", "33.90", "favours attraction by controllable features"),
            ("23.899", "23.898", "favours dilution"),
            ("23.90", "23.899", "leaves attraction and dilution unresolved"),
            ("27", "27", "leaves attraction and dilution unresolved"),
            ("28", "33.901", "leaves attraction and dilution unresolved"),
        ]
        for controllable, uncontrollable, expected in cases:
            with self.subTest(controllable=controllable, uncontrollable=uncontrollable):
                self.assertEqual(descriptive_reading(Fraction(controllable), Fraction(uncontrollable)), expected)

    def test_gradient_summary_pairs_seed_ratios(self):
        ratios = {("controllable", seed): 0.5 for seed in SEEDS}
        ratios.update({("uncontrollable", seed): (seed - 9)/100 for seed in SEEDS})
        summary = gradient_summary(ratios)
        self.assertEqual(summary["ratio_by_seed"]["12"], {"controllable": 0.5, "uncontrollable": 0.03})
        self.assertEqual(summary["mean_ratio"], {"controllable": 0.5, "uncontrollable": 0.015})
        self.assertIn("1.5%", summary["uncontrollable_near_zero_description"])
        self.assertIn("0% to 3%", summary["uncontrollable_near_zero_description"])

    def test_donors_recurrence_and_reset(self):
        for lengths in ([11]*4+[6], [11,7,4,3], [11,11,6,6]):
            actions,final = synthetic(lengths)
            for condition in CONDITIONS:
                values,scale,bank,starts,sizes,paired = split_features(actions,final,0,condition)
                np.testing.assert_array_equal(np.sort(paired),np.arange(len(sizes)))
                self.assertTrue((paired!=np.arange(len(sizes))).all())
                np.testing.assert_array_equal(paired,donors(sizes,0))
                np.testing.assert_array_equal(values[starts],0)
                for i in range(len(sizes)):
                    src=i if condition=="controllable" else paired[i]
                    raw=np.zeros(3)
                    for t in range(sizes[i]):
                        raw=.95*raw+actions[starts[src]+t%sizes[src],:3]
                        np.testing.assert_allclose(values[starts[i]+t+1],raw/scale,rtol=1e-6,atol=1e-7)
                self.assertIsNotNone(bank)

    def test_online_pair_and_private_rng(self):
        actions,final = synthetic([60,60,60])
        streams=[]
        state=np.random.get_state()
        for c in CONDITIONS:
            _,scale,bank,starts,lengths,_=split_features(actions,final,0,c)
            streams.append(EvalDistractor(c,bank,actions,starts,lengths,scale))
        for channel in streams:
            channel.reset(1000901)
            channel.reset(task=3)
        np.testing.assert_array_equal(streams[0].goal,streams[1].goal)
        donor = streams[1].donor
        raw=np.zeros(3)
        for t in range(61):
            for channel in streams:
                channel.step(np.zeros(5))
            raw=.95*raw+actions[starts[donor]+t%60,:3]
            np.testing.assert_array_equal(streams[0].observation(),0)
            np.testing.assert_allclose(streams[1].observation(),raw/scale,rtol=1e-6)
        first_goal=streams[0].goal.copy()
        streams[0].reset(1000901)
        streams[0].reset(task=3)
        np.testing.assert_array_equal(first_goal,streams[0].goal)
        np.testing.assert_array_equal(streams[0].observation(),0)
        new=np.random.get_state()
        np.testing.assert_array_equal(state[1],new[1])
        self.assertEqual(state[2:],new[2:])

    def test_validation_and_direction_of_contrast(self):
        with TemporaryDirectory() as directory:
            data=Path(directory)
            for suffix in ("","-val"):
                actions,final=synthetic([100]*24)
                np.savez(data/f"cube-triple-play-v0{suffix}.npz",actions=actions,terminals=final)
            record=validation(data)
        self.assertTrue(record["passed"])
        self.assertEqual(record["eval_vectors"],4000)
        np.testing.assert_allclose(record["lag50_difference"],0,atol=1e-12)
        for diff,expected in ((-5,"supported"),(-2,"not supported"),(Fraction(-2999,1000),"inconclusive")):
            self.assertEqual(verdict(diff),expected)
        self.assertEqual(interval([3]*4),[3,3])

    @unittest.skipUnless(importlib.util.find_spec("gymnasium") and importlib.util.find_spec("jax"),
                         "requires the pinned OGBench runtime")
    def test_pinned_dataset_sampler_and_wrapped_env(self):
        import gymnasium as gym
        from utils.datasets import GCDataset, Dataset
        from agents.gciql import get_config
        from goal_distractors import make_env_and_datasets
        actions,final=synthetic([64]*4)
        obs=np.random.default_rng(3).normal(size=(len(final),46)).astype(np.float32)
        fields=dict(observations=obs,actions=actions,valids=1.-final,
                    terminals=np.maximum(final,np.r_[final[1:],True]).astype(np.float32))
        class Toy(gym.Env):
            observation_space=gym.spaces.Box(-np.inf,np.inf,(46,),np.float32)
            action_space=gym.spaces.Box(-1.,1.,(5,),np.float32)
            def reset(self,**kwargs):
                return obs[0],dict(goal=obs[7])
            def step(self,action):
                return obs[1],.125,False,False,{}
        original=Dataset.create(**fields)
        samples=[]
        for c in CONDITIONS:
            with patch.dict(os.environ,OG_DISTRACTOR=c), patch("ogbench.make_env_and_datasets",
                    return_value=(Toy(),fields,fields)):
                env,train,val=make_env_and_datasets("cube-triple-play-v0")
            self.assertEqual(train["observations"].shape,(len(obs),49))
            np.testing.assert_array_equal(train["observations"][:,:46],obs)
            env.reset(seed=1000901)
            first,info=env.reset(options={"task_id":2})
            np.testing.assert_array_equal(first[:46],obs[0])
            np.testing.assert_array_equal(info["goal"][:46],obs[7])
            samples.append(info["goal"][-3:].copy())
            succ,reward,*_=env.step(np.zeros(5))
            np.testing.assert_array_equal(succ[:46],obs[1])
            self.assertEqual(reward,.125)
            for field in ("actions","terminals","valids"):
                np.testing.assert_array_equal(train[field],original[field])
            batches=[]
            state=np.random.get_state()
            try:
                for dataset in (original,train):
                    sampler=GCDataset(dataset,get_config())
                    np.random.seed(9)
                    batches.append(sampler.sample(256))
            finally:
                np.random.set_state(state)
            for key in batches[0]:
                augmented=batches[1][key]
                if key in ("observations","next_observations","value_goals","actor_goals"):
                    self.assertEqual(augmented.shape[-1],49)
                    augmented=augmented[:,:46]
                np.testing.assert_array_equal(augmented,batches[0][key])
        np.testing.assert_array_equal(*samples)

    def test_anchors(self):
        _,final=synthetic([600,430,200])
        starts,lengths=episode_layout(final)
        current,goal=anchors(starts,lengths)
        self.assertEqual(len(current),160)
        np.testing.assert_array_equal(goal-current,np.tile([10,50,100,200,400],32))
        np.testing.assert_array_equal(np.searchsorted(starts,current,side="right"),
                                      np.searchsorted(starts,goal,side="right"))


if __name__=="__main__":
    unittest.main()
