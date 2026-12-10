#!/bin/bash
set -euo pipefail
bash test_gcivl_goals.sh --refined
scratch=$(mktemp -d)
patch -s -o "$scratch/gciql_arm.py" upstream/impls/agents/gciql.py < arm_shuffle.patch
patch -s -o "$scratch/crl_goal.py" upstream/impls/agents/crl.py < crl_goal.patch
PYTHONPATH="$scratch:$PWD/upstream/impls:$PYTHONPATH" JAX_PLATFORMS=cpu python3 -B - <<'PY'
from pathlib import Path
from types import SimpleNamespace
import jax, jax.numpy as jnp
import numpy as np
import crl_goal
import gciql_arm
from agents.crl import CRLAgent as Original

for width in (37,46,40,83):
    obs = np.arange(3*width, dtype=np.float32).reshape(3,width)+1
    actions = np.full((3,5),.4, dtype=np.float32)
    batch = dict(observations=obs, actions=actions, value_goals=obs+50, actor_goals=obs+100)
    for mode in ("control","arm-drop-value","arm-drop-both","joints-drop-both"):
        calls = []
        def select(name):
            def invoke(state,goal,actions=None, **kwargs):
                calls.append((name, np.asarray(state), np.asarray(goal), actions))
                if name=="actor":
                    shape=state.shape[:-1]+(5,)
                    act=jnp.full(shape,.7)
                    return SimpleNamespace(mode=lambda:act, sample=lambda seed:act, scale_diag=jnp.ones(shape),
                                           log_prob=lambda a:jnp.zeros(a.shape[:-1]))
                assert name=="critic"
                if kwargs.get("info"):
                    phi=jnp.repeat(jnp.asarray(state[None,:,:4]),2,axis=0)
                    psi=jnp.repeat(jnp.asarray(goal[None,:,:4]),2,axis=0)
                    return (phi*psi).mean(-1), phi, psi
                return jnp.ones((2,len(state)))
            return invoke
        cls=Original if mode=="control" else crl_goal.CRLAgent
        gciql_arm.ARM_MODE=mode
        crl_goal.MASK_ACTOR=mode.endswith("-both")
        crl_goal.MASK_VALUE=mode!="control"
        reader=SimpleNamespace(network=SimpleNamespace(select=select),
                               config=dict(actor_loss="ddpgbc",alpha=3.,discrete=False,const_std=True))
        cls.contrastive_loss(reader,batch,{})
        cls.actor_loss(reader,batch,{})
        for states,goals in ((obs,batch["actor_goals"]),(obs[0],batch["actor_goals"][0])):
            cls.sample_actions.__wrapped__(reader, states, goals, seed=jax.random.PRNGKey(9))
        assert [c[0] for c in calls]==["critic","actor","critic","actor","actor"]
        for index,(module,state,goal,used_actions) in enumerate(calls):
            expected=batch["value_goals" if index==0 else "actor_goals"].copy()
            if mode!="control" and (module=="critic" or mode.endswith("-both")):
                expected[...,:12 if mode=="joints-drop-both" else 19]=0
            np.testing.assert_array_equal(state,obs[0] if index==4 else obs)
            np.testing.assert_array_equal(goal,expected[0] if index==4 else expected)
            if module=="critic":
                np.testing.assert_allclose(used_actions,actions if index==0 else np.full_like(actions,.7))
print("All CRL goal-encoder, state-action and actor call checks passed on four observation widths.")
PY
