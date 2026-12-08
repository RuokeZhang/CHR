#!/bin/bash
set -e
bash -n cubes.sh
work=$(mktemp -d)
patch -s -o "$work/gciql_arm.py" upstream/impls/agents/gciql.py < arm_shuffle.patch
patch -s -o "$work/gcivl_goal.py" upstream/impls/agents/gcivl.py < gcivl_goal.patch
python3 -m py_compile "$work/gciql_arm.py" "$work/gcivl_goal.py"
python3 - "$work" <<'PY'
import ast, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as jnp

root = Path(sys.argv[1])
shared = (root / 'gciql_arm.py').read_text()
agent = (root / 'gcivl_goal.py').read_text()
for node in ast.parse(shared).body:
    if getattr(node, 'name', '') in ('task_goal', 'drop_arm', 'drop_orientation', 'value_goal'):
        exec(ast.get_source_segment(shared, node))
    if isinstance(node, ast.Assign) and node.targets[0].id.startswith('MASK_'):
        exec(ast.get_source_segment(shared, node).replace('ARM_MODE', "'arm-task-both'"))
assert MASK_ACTOR and MASK_VALUE
for node in ast.walk(ast.parse(agent)):
    if isinstance(node, ast.FunctionDef) and node.name in ('value_loss', 'actor_loss', 'sample_actions', 'expectile_loss'):
        node.decorator_list = []
        exec(ast.unparse(node))

def select(name):
    def forward(obs, goal, **kwargs):
        calls.append((name, obs, goal))
        if name == 'actor':
            return SimpleNamespace(log_prob=lambda a: jnp.zeros(2), sample=lambda seed: jnp.zeros(2))
        return jnp.ones(2), jnp.ones(2)
    return forward

probe = SimpleNamespace(network=SimpleNamespace(select=select), expectile_loss=expectile_loss,
                        config=dict(alpha=10., discount=.99, expectile=.9, discrete=True))
for width in (37, 46, 83, 40):
    batch = {key: jnp.full((2,width), i + 1.) for i,key in enumerate(
        ('observations', 'next_observations', 'value_goals', 'actor_goals'))}
    batch.update(rewards=jnp.zeros(2), masks=jnp.ones(2), actions=jnp.zeros(2))
    modes = [('arm-task-actor', True, False), ('arm-task-value', False, True), ('arm-task-both', True, True),
             ('arm-drop-value', False, True)]
    for ARM_MODE, MASK_ACTOR, MASK_VALUE in modes:
        calls = []
        value_loss(probe, batch, None)
        actor_loss(probe, batch, None)
        sample_actions(probe, batch['observations'], batch['actor_goals'])
        assert [c[0] for c in calls] == ['target_value', 'target_value', 'value', 'value', 'value', 'actor', 'actor']
        for i,(name, obs, goal) in enumerate(calls):
            assert obs is batch['next_observations' if i in (0,4) else 'observations']
            raw = batch['value_goals' if i < 3 else 'actor_goals']
            masked = MASK_ACTOR if name == 'actor' else MASK_VALUE
            jnp.testing.assert_array_equal(goal, (task_goal(raw) if name == "actor" else value_goal(raw)) if masked else raw)
print('GCIVL goal routing passed for all tasks and masks.')
PY
