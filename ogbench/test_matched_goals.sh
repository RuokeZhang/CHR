#!/bin/bash
set -euo pipefail
bash -n cubes.sh
bash test_gcivl_goals.sh
root=$PWD
work=$(mktemp -d)
cd "$work"
for item in upstream data cubes.sh arm_shuffle.patch gcivl_goal.patch her_task.patch; do
    ln -s "$root/$item" "$item"
done
export OG_PYTHON=/bin/true OG_FIRST_SEED=17 SLURM_JOB_ID=check
for task in double triple scene puzzle-4x4; do
    for OG_AGENT in gciql gcivl; do
        export OG_AGENT SLURM_ARRAY_JOB_ID="$task-$OG_AGENT"
        export ARM_CONDITIONS="control arm-drop-value arm-drop-both"
        if [[ "$task" != puzzle-4x4 ]]; then ARM_CONDITIONS+=" oraclerep-fixed"; fi
        if [[ "$OG_AGENT" == gciql && "$task" != puzzle-4x4 ]]; then ARM_CONDITIONS+=" her-task"; fi
        read -ra arms <<< "$ARM_CONDITIONS"
        for index in "${!arms[@]}"; do
            SLURM_ARRAY_TASK_ID=$((7 * ${#arms[@]} + index)) bash cubes.sh "$task" arm-confirm >/dev/null
            entry="runs/confirm-$SLURM_ARRAY_JOB_ID/seed-24/${arms[index]}/main.py"
            grep -Fq 'i in (100000, 800000, 900000, 1000000)' "$entry"
            ! grep -Fq 'prefer_motion' "$entry" || exit 1
        done
    done
done
python3 -m compileall -q runs
python3 - <<'PY'
import ast
from pathlib import Path
import numpy as jnp
for task, width, indices in [('double',37,[19,20,21,28,29,30]), ('triple',46,[19,20,21,28,29,30,37,38,39]),
                             ('scene',40,[19,20,21,29,33,36,38])]:
    root = Path(f'runs/confirm-{task}-gciql/seed-24')
    source = (root/'her-task/gciql_her_task.py').read_text()
    node = next(node for node in ast.parse(source).body if getattr(node,'name','') == 'her_task_goal')
    exec(ast.get_source_segment(source, node))
    states = jnp.arange(2*width).reshape(2, width)
    goals = states + 100
    expected = jnp.zeros_like(states)
    expected[:, :2*len(indices)] = jnp.hstack((states[:,indices], goals[:,indices]))
    jnp.testing.assert_array_equal(her_task_goal(states, goals), expected)
    jnp.testing.assert_array_equal(her_task_goal(states[1], goals[1]), expected[1])
    assert "next_value_goals=her_task_goal(batch['next_observations'], batch['value_goals'])" in source
    assert "batch['next_observations'], batch['next_value_goals']" in source
    assert "goals = her_task_goal(observations, goals)" in source
    for agent in ('gciql','gcivl'):
        folder = Path(f'runs/confirm-{task}-{agent}/seed-24/oraclerep-fixed')
        assert (folder/'oracle_dataset.py').read_text().count("self.dataset['oracle_reps']") == 2
        assert 'np.pad' in (folder/'oracle_evaluation.py').read_text()
print("All 33 dry launches and HER-Task input checks passed.")
PY
