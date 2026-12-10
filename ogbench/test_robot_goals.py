"""Exercise real goal routing on the pinned GCIQL module with a recording network."""
from pathlib import Path
from functools import partial
from types import SimpleNamespace
import importlib.util
import subprocess
import tempfile

import jax
import jax.numpy as jnp
import numpy as np


def load_agent(work):
    path = work / "gciql_arm.py"
    with Path("robot_dropout.patch").open() as patch:
        subprocess.run(["patch","-s","-o",str(path),"upstream/impls/agents/gciql.py"],stdin=patch,check=True)
    spec = importlib.util.spec_from_file_location("screen_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(module, env):
    with np.load(f"data/{env}-play-v0-val.npz") as archive:
        raw=archive["observations"][::101]
        np.testing.assert_allclose(raw[:,:6],archive["qpos"][::101,:6],atol=2e-6)
        np.testing.assert_allclose(raw[:,6:12],archive["qvel"][::101,:6],atol=2e-6)
    np.testing.assert_array_equal(module.drop_hand(raw),np.c_[raw[:,:12],np.zeros_like(raw[:,12:19]),raw[:,19:]])
    key=jax.random.PRNGKey(9)
    masked=np.asarray(module.robot_dropout(jnp.asarray(raw),key))
    removed=np.all(masked[:,:19]==0,axis=1)
    assert removed.any() and (~removed).any()
    np.testing.assert_array_equal(masked[~removed],raw[~removed])
    np.testing.assert_array_equal(masked[:,19:],raw[:,19:])

    rows, width=8192,raw.shape[1]
    goals=jnp.broadcast_to(jnp.arange(1,width+1,dtype=jnp.float32),(rows,width))
    actions=jnp.ones((rows,5))
    batch=dict(observations=goals+64,next_observations=goals+65,value_goals=goals,actor_goals=goals+1,
               actions=actions,rewards=jnp.zeros(rows),masks=jnp.ones(rows))
    calls=[]
    actor_keys=[]
    def select(name):
        def call(state,goal,*args,**kwargs):
            calls.append((name,np.asarray(state),np.asarray(goal)))
            ones=jnp.ones(state.shape[:-1])
            if name=="actor":
                def sample(seed):
                    actor_keys.append(np.asarray(seed))
                    return actions
                return SimpleNamespace(mode=lambda:actions,sample=sample,scale_diag=actions,log_prob=lambda _:ones)
            return ones if name=="value" else (ones,ones)
        return call
    cls=module.GCIQLAgent
    agent=SimpleNamespace(network=SimpleNamespace(select=select),rng=key,
                          config=dict(actor_loss="ddpgbc",discrete=False,const_std=False,expectile=.9,discount=.99,alpha=1.))
    agent.expectile_loss=cls.expectile_loss
    for name in ("value_loss","critic_loss","actor_loss"):setattr(agent,name,partial(getattr(cls,name),agent))
    for mode in ("robot-dropout-value","robot-dropout-both","hand-drop-both"):
        module.ARM_MODE=mode
        calls.clear()
        cls.total_loss.__wrapped__(agent,batch,{},key)
        assert [v[0] for v in calls]==["target_critic","value","value","critic","actor","critic"]
        for index,(_,observations,_) in enumerate(calls):
            np.testing.assert_array_equal(observations,batch["next_observations" if index==2 else "observations"])
        value,policy,critic=calls[0][2],calls[4][2],calls[5][2]
        for _,_,other in calls[1:4]:np.testing.assert_array_equal(other,value)
        np.testing.assert_array_equal(actor_keys[-1],jax.random.split(key)[1])
        if mode.startswith("robot"):
            masks=[]
            for original,result in ((goals,value),(batch["actor_goals"],critic)):
                mask=np.all(result[:,:19]==0,axis=1)
                assert .47<mask.mean()<.53
                expected=np.array(original); expected[mask,:19]=0
                np.testing.assert_array_equal(result,expected)
                masks.append(mask)
            assert .47<np.mean(masks[0]!=masks[1])<.53
            assert .22<np.mean(masks[0]&masks[1])<.28
            np.testing.assert_array_equal(policy,critic if mode=="robot-dropout-both" else batch["actor_goals"])
            next_batch=module.training_goals(batch,jax.random.PRNGKey(10))
            assert np.any(np.asarray(next_batch["value_goals"])!=value)
        else:
            np.testing.assert_array_equal(value,module.drop_hand(goals))
            np.testing.assert_array_equal(critic,module.drop_hand(batch["actor_goals"]))
            np.testing.assert_array_equal(policy,critic)
        for proposed in (goals,goals[0]):
            cls.sample_actions.__wrapped__(agent,batch["observations"] if proposed.ndim==2 else batch["observations"][0],proposed,key)
            expected=module.drop_hand(proposed) if mode=="hand-drop-both" else proposed
            np.testing.assert_array_equal(calls[-1][2],expected)
        if mode.startswith("robot"):
            calls.clear()
            cls.total_loss.__wrapped__(agent,batch,None,key)
            np.testing.assert_array_equal(calls[0][2],goals)
            np.testing.assert_array_equal(calls[4][2],batch["actor_goals"])
            np.testing.assert_array_equal(calls[5][2],batch["actor_goals"])
    print(env,"raw goal rows",len(raw),"and training/evaluation call routing verified")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as directory:
        module=load_agent(Path(directory))
        for environment in ("cube-triple","scene"):check(module,environment)
    print("Robot goal checks passed")
