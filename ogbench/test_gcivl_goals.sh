#!/bin/bash
set -euo pipefail
bash -n cubes.sh
work=$(mktemp -d)
patch -s -o "$work/gciql_arm.py" upstream/impls/agents/gciql.py < arm_shuffle.patch
patch -s -o "$work/gcivl_goal.py" upstream/impls/agents/gcivl.py < gcivl_goal.patch
if [[ "${1:-}" == --quadruple ]]; then
    patch -s -o "$work/gciql_her_task.py" upstream/impls/agents/gciql.py < her_task.patch
fi
python3 -m py_compile "$work/gciql_arm.py" "$work/gcivl_goal.py"
python3 - "$work" "${1:-}" <<'PY'
import ast, sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import numpy as jnp

root = Path(sys.argv[1])
shared = (root / 'gciql_arm.py').read_text()
flags = []
for node in ast.parse(shared).body:
    if getattr(node, 'name', '') in ('task_goal', 'drop_arm', 'drop_orientation', 'value_goal'):
        exec(ast.get_source_segment(shared, node))
    if isinstance(node, ast.Assign) and node.targets[0].id.startswith('MASK_'):
        flags.append(ast.get_source_segment(shared, node))
jax = SimpleNamespace(random=SimpleNamespace(split=lambda rng: (0, 1)),
                      lax=SimpleNamespace(stop_gradient=lambda value: value))


def select(name):
    def forward(obs, goal, *args, **kwargs):
        calls.append((name, obs, goal))
        values = jnp.ones(obs.shape[:-1])
        if name == 'actor':
            return SimpleNamespace(log_prob=lambda actions: values, sample=lambda seed: values,
                                   mode=lambda: values, scale_diag=values)
        if learner == 'gciql' and name == 'value':
            return values
        return values, values
    return forward


def refined_fields(name, archive):
    import gymnasium as gym
    import mujoco
    import ogbench.manipspace

    # Contact force is absent from the NPZ. Recompute it by replaying one
    # recorded action from the preceding raw state, following the collector.
    wrapped = gym.make(name + '-v0', mode='data_collection', terminate_at_goal=False, max_episode_steps=1001)
    wrapped.reset(seed=9)
    env = wrapped.unwrapped
    model, state = env._model, env._data
    observations = archive['observations'][:100]
    positions, velocities = archive['qpos'][:100], archive['qvel'][:100]
    actions = archive['actions'][:99]
    buttons = archive['button_states'][:99] if 'button_states' in archive else None
    assert not archive['terminals'][:99].any()
    force_values = []
    for idx, action in enumerate(actions):
        if buttons is not None:
            env._cur_button_states[:] = buttons[idx]
            env._apply_button_states()
        state.qpos[:] = positions[idx]
        state.qvel[:] = velocities[idx]
        mujoco.mj_forward(model, state)
        if idx and buttons is None:
            # Cube caches the site pose before the final integration substep.
            mujoco.mj_integratePos(model, state.qpos, state.qvel, -model.opt.timestep)
            mujoco.mj_kinematics(model, state)
            state.qpos[:] = positions[idx]
        env.set_control(action.astype(float))
        env.pre_step()
        mujoco.mj_step(model, state, nstep=env._n_steps)
        mujoco.mj_rnePostConstraint(model, state)
        env.post_step()
        xyz = (state.site_xpos[env._pinch_site_id] - [.425, 0, 0]) * 10
        rot = state.site_xmat[env._pinch_site_id].reshape(3, 3)
        yaw = jnp.arctan2(rot[1, 0], rot[0, 0])
        opening = 3 * jnp.clip(positions[idx+1, env._gripper_opening_joint_id] / .8, 0, 1)
        expected = jnp.r_[xyz, jnp.cos(yaw), jnp.sin(yaw), opening]
        jnp.testing.assert_allclose(observations[idx+1, 12:18], expected, atol=.001)
        force = jnp.linalg.norm(state.body('ur5e/robotiq/right_pad').cfrc_ext)
        force_values.append(jnp.clip(force / 50, 0, 1))
    measured = observations[1:, 18]
    error = jnp.abs(measured - force_values)
    assert measured.min() < .01 and measured.max() > .1
    assert error.max() < .02 and jnp.median(error) < .001, (name, error.max(), jnp.median(error))
    print(name, '99 replayed hand states, max/median normalized force error', error.max(), jnp.median(error))
    wrapped.close()


def raw_goals(env):
    with jnp.load(f'data/{env}-play-v0-val.npz') as data:
        if sys.argv[2] == '--refined':
            refined_fields(env, data)
        goals = data['observations'][::101].astype(float)
        qpos = data['qpos'][::101].astype(float)
        qvel = data['qvel'][::101].astype(float)
        jnp.testing.assert_allclose(goals[:, :6], qpos[:, :6], atol=2e-6)
        jnp.testing.assert_allclose(goals[:, 6:12], qvel[:, :6], atol=2e-6)
        world = jnp.zeros_like(goals)
        cubes = {'cube-double': 2, 'cube-triple': 3, 'cube-quadruple': 4, 'scene': 1, 'puzzle-4x4': 0}[env]
        for cube in range(cubes):
            start = 14 + 7 * cube
            output = 19 + 9 * cube
            world[:, output:output+3] = (qpos[:, start:start+3] - [0.425, 0, 0]) * 10
            quat = qpos[:, start+3:start+7]
            world[:, output+3:output+7] = quat
            w, x, y, z = quat.T
            projection = jnp.stack([1 - 2*(y*y + z*z), 2*(w*z + x*y)], axis=1)
            yaw = goals[:, output+7:output+9]
            jnp.testing.assert_allclose(jnp.linalg.norm(yaw, axis=1), 1, atol=2e-6)
            jnp.testing.assert_allclose(yaw * jnp.linalg.norm(projection, axis=1, keepdims=True), projection, atol=2e-6)
            world[:, output+7:output+9] = yaw
        if env in ('scene', 'puzzle-4x4'):
            for button, states in enumerate(data['button_states'][::101].T):
                output = 19 + 9*cubes + 4*button
                world[:, output:output+2] = jnp.eye(2)[states.astype(int)]
                world[:, output+2] = qpos[:, 14+7*cubes+button] * 120
                world[:, output+3] = qvel[:, 14+6*cubes+button]
        if env == 'scene':
            world[:, 36:40:2] = qpos[:, 23:25] * [18, 15]
            world[:, 37:40:2] = qvel[:, 22:24]
        if env == 'cube-quadruple':
            source = (root / 'gciql_her_task.py').read_text()
            function = next(node for node in ast.parse(source).body if getattr(node, 'name', '') == 'her_task_goal')
            namespace = {'jnp': jnp}
            exec(ast.get_source_segment(source, function), namespace)
            xyz = jnp.concatenate([(qpos[:, start:start+3] - [.425, 0, 0]) * 10 for start in (14,21,28,35)], axis=1)
            projected = jnp.zeros_like(goals)
            projected[:, :24] = jnp.column_stack((xyz[::-1], xyz))
            jnp.testing.assert_allclose(namespace['her_task_goal'](goals[::-1], goals), projected, atol=2e-6)
            jnp.testing.assert_allclose(namespace['her_task_goal'](goals[-1], goals[0]), projected[0], atol=2e-6)
        for raw, expected in ((goals, world), (goals[0], world[0])):
            jnp.testing.assert_allclose(drop_arm(raw), expected, atol=2e-6)
        print(env, len(goals), 'raw validation rows verified')
        return goals


environments = [('cube-double', 37), ('cube-triple', 46), ('puzzle-4x4', 83), ('scene', 40)]
if sys.argv[2] == '--quadruple':
    environments = [('cube-quadruple', 55)]
for env, width in environments:
    goals = raw_goals(env) if sys.argv[2] in ('--raw', '--quadruple', '--refined') else jnp.arange(1., 2*width+1).reshape(2, width)
    batch = dict(observations=goals + 1, next_observations=goals + 2, value_goals=goals, actor_goals=goals[::-1])
    batch.update(rewards=jnp.zeros(len(goals)), masks=jnp.ones(len(goals)), actions=jnp.zeros(len(goals)))
    for learner, filename in [('gciql', 'gciql_arm.py'), ('gcivl', 'gcivl_goal.py')]:
        probe = SimpleNamespace(network=SimpleNamespace(select=select), rng=0,
                                config=dict(alpha=10., discount=.99, expectile=.9, discrete=False,
                                            actor_loss='ddpgbc', const_std=True))
        for node in ast.walk(ast.parse((root / filename).read_text())):
            if isinstance(node, ast.FunctionDef) and node.name in (
                    'total_loss', 'value_loss', 'critic_loss', 'actor_loss', 'sample_actions', 'expectile_loss'):
                node.decorator_list = []
                exec(ast.unparse(node))
                method = globals()[node.name]
                setattr(probe, node.name, method if node.name == 'expectile_loss' else partial(method, probe))
        for ARM_MODE in ('arm-task-actor', 'arm-task-value', 'arm-task-both', 'arm-drop-value', 'arm-drop-both', 'joints-drop-value', 'joints-drop-both'):
            if width == 55 and ARM_MODE.startswith('arm-task-'):
                continue
            exec('\n'.join(flags))
            assert MASK_ACTOR == ARM_MODE.endswith(('-actor', '-both'))
            assert MASK_VALUE == ARM_MODE.endswith(('-value', '-both'))
            calls = []
            probe.total_loss(batch, {})
            probe.sample_actions(batch['observations'], batch['actor_goals'])
            probe.sample_actions(batch['observations'][0], batch['actor_goals'][0])
            if learner == 'gciql':
                names = ['target_critic', 'value', 'value', 'critic', 'actor', 'critic']
                next_indices, value_count = (2,), 4
            else:
                names = ['target_value', 'target_value', 'value', 'value', 'value', 'actor']
                next_indices, value_count = (0, 4), 3
            assert [call[0] for call in calls] == names + ['actor', 'actor']
            for index, (name, obs, goal) in enumerate(calls):
                current = batch['next_observations' if index in next_indices else 'observations']
                expected = batch['value_goals' if index < value_count else 'actor_goals'].copy()
                if MASK_ACTOR if name == 'actor' else MASK_VALUE:
                    if ARM_MODE.startswith('arm-drop-'):
                        expected[..., :19] = 0
                    elif ARM_MODE.startswith('joints-drop-'):
                        expected[..., :12] = 0
                    else:
                        expected = task_goal(expected)
                if index == len(calls)-1:
                    current, expected = current[0], expected[0]
                jnp.testing.assert_array_equal(obs, current)
                jnp.testing.assert_array_equal(goal, expected)
print('GCIQL and GCIVL goal routing passed for both input ranks in the selected environments.')
PY
