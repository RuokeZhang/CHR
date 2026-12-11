# Which network needs the full goal?

Exploratory protocol, 7 December 2026. The primary question is whether a policy and its value estimator benefit equally from removing task-irrelevant features of a hindsight goal. The second question is whether the timing of arm randomization matters at a fixed number of perturbed examples.

## Motivation

Eight paired training seeds on Cube Double gave 39.88% for uniform GCIQL, 43.87% for arm warmup and 44.55% for count-matched randomization. Warmup minus count-matched was −0.68 percentage points (paired 95% t interval −2.61 to +1.25). The count in that control matches the horizon-based treatment. It does not match warmup. The fixed 20% condition below targets warmup directly.

Two additional shared Tillicum runs motivate the network comparison. Array 581930 omitted the arm from the actor goal and kept object orientations, reaching 38.35%. Array 582533 used OGBench's compact XYZ goals throughout the network and reached 63.00%. The gap bundles together which network changed, whether orientation was removed, and the size of the input. On the second double pick-and-place task, warmup reached 47.83% and compact XYZ reached 85.00%. This task is an exploratory diagnostic selected after seeing results.

On Cube Triple, warmup reached 6.48% against 2.65% for uniform. Single pick-and-place accounted for 210 of the 230 extra successes. The remaining four tasks together had 35 successes against 15 in 4,800 rollouts per condition. Report those tasks separately before drawing conclusions about multi-object planning.

## Behavioral check

In the [Klone pose intervention](results/arm_probes.json), the same policy starts twice from an identical state with identical target cube positions. Only the arm pose in the goal input changes. These are development seeds 1–8, with 50 starts per seed, and the treatment is persistent 50% shuffling. Keep this sample separate from the warmup evaluation.

| Outcomes on paired starts | Uniform | Persistent shuffle | Paired difference in percentage points (95% t interval) |
| --- | ---: | ---: | ---: |
| Both succeed | 100/400 | 95/400 | −1.25 [−7.31, +4.81] |
| Outcome changes | 114/400 | 75/400 | −9.75 [−15.97, −3.53] |
| Both fail | 186/400 | 230/400 | +11.00 [+2.76, +19.24] |

Each interval uses eight paired seed differences and is unadjusted. Outcome changes fell by 39, while paired failures increased by 44 and paired successes fell by five. The lower flip rate provides no evidence of more starts succeeding under both inputs. Report all three outcomes when probing the new policies. Keep separate counts for arm pose changes and cube orientation changes.

## Design

Use the state-based play datasets and the [pinned OGBench implementation](https://github.com/seohongpark/ogbench/tree/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls). Keep the full current observation, reward, loss, goal indices and input widths fixed. The default actor uses DDPG+BC. XYZ preserves each cube's three position entries and zeroes the arm and orientation entries. The policy receives the same transformation at training and evaluation. The value intervention covers V, Q, target Q and the Q call used to update the policy.

| Double condition | Actor goal | Q and V goal | Source |
| --- | --- | --- | --- |
| control | Full | Full | 575186 with 580914 replacements |
| arm-xyz-actor | XYZ | Full | 585075 |
| arm-xyz-value | Full | XYZ | 585075 |
| arm-xyz-both | XYZ | XYZ | 585075 |

For each seed compute actor-only minus control, value-only minus control, and the interaction (both − actor-only − value-only + control). Compare both against the compact representation as a separate width and implementation check. A large joint gain alone cannot identify which path matters. Test orientation and arm separately before attributing an effect to either feature group.

Triple array 585077 adds four conditions to the control and warmup runs in 580921.

- `arm-matched` uses the number of selected rows with future offset above 300 and assigns that many perturbations at random.
- `arm-flat20` shuffles 205 rows on four of every five updates and 204 rows on the fifth. This gives 204.8 million reassigned rows over 1M updates, equal to 512 rows for the first 400k updates in warmup. Compare warmup minus flat20 first.
- `arm-shuffle` shuffles 512 rows every update. Compare against flat20 for the effect of increasing exposure.
- `arm-xyz-both` tests the fixed-width position goal on a harder member of the same family.

Use only seeds 9–12 for these paired screens. For these four seeds the existing Double control and warmup score 38.37% and 42.53%, and the Triple arms score 3.40% and 6.63%. Average the five task success rates over 800k, 900k and 1M steps within seed (50 episodes per task per checkpoint). Treat 100k as a learning-speed check. Report paired differences by training seed. A missing checkpoint makes the pair incomplete. The seeds and tasks have already informed development. Reserve fresh seeds and a different environment family for confirmation.

## Publication decision

The [OGBench paper, Appendix G.3](https://arxiv.org/pdf/2410.20092) already defines oracle goals. [GS-HER](https://arxiv.org/abs/2606.09476) studies partial goal predicates on Cube Double and other domains with five learners. Its public [GCIQL HER-Task branch](https://github.com/cvg25/gs_her/blob/main/src/agent/gciql.py) projects both the current state and the goal. Its [default configuration](https://github.com/cvg25/gs_her/blob/main/configs/train.yaml) uses 200k iterations and 20 evaluation episodes per task. Reproduce these controls under matched settings before comparing performance. [Recent navigation experiments](https://arxiv.org/abs/2609.39901) vary temporal geometry, a different intervention from suppressing nuisance features in manipulation.

A useful follow-up would isolate a reproducible actor–value asymmetry or interaction, check it with a second learner such as [GCIVL](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/agents/gcivl.py), and test a held-out environment such as Scene with its own success predicate. Include a behavioral test that holds target positions fixed while changing only the goal arm or orientation. If the only result is that known task coordinates help, stop the standalone method claim. A warmup advantage also requires evidence against the equal-exposure control.

## Checks and launch

For the original Cube patch at commit 2e521b5 in `/gpfs/projects/stf/cutecat/chr/ogbench/goal-factor-v1`, use the same upstream checkout and dependencies as in the [pilot](README.md). The local static check uses NumPy to exercise the indexing function. GPU smoke tests cover actual JAX execution.

```bash
set -e
bash -n cubes.sh
work=$(mktemp -d)
patch -s -o "$work/gciql_arm.py" upstream/impls/agents/gciql.py < arm_shuffle.patch
python3 -m py_compile "$work/gciql_arm.py"
python3 - "$work/gciql_arm.py" <<'PY'
import ast, sys
import numpy as jnp
source = open(sys.argv[1]).read()
mask = next(node for node in ast.parse(source).body if getattr(node, 'name', '') == 'positions_only')
exec(ast.get_source_segment(source, mask))
for width, kept in [(37, [19,20,21,28,29,30]), (46, [19,20,21,28,29,30,37,38,39])]:
    goals = jnp.arange(1, 2 * width + 1).reshape(2, width)
    expected = jnp.zeros_like(goals)
    expected[:, kept] = goals[:, kept]
    jnp.testing.assert_array_equal(positions_only(goals), expected)
    jnp.testing.assert_array_equal(positions_only(goals[0]), expected[0])
assert (4 * 205 + 204) * 200000 == 512 * 400000
print("Mask indices and replacement counts verified.")
PY
```

Smoke arrays 585074 and 585076 run ten updates and one rollout per condition. Each full array starts only after all of its smoke tasks succeed. The following commands submit new jobs, so check existing IDs before rerunning.

```bash
cd /gpfs/projects/stf/cutecat/chr/ogbench/goal-factor-v1
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
for cube in double triple; do
  if [[ "$cube" == double ]]; then
    export ARM_CONDITIONS="arm-xyz-actor arm-xyz-value arm-xyz-both"
    hours=3
  else
    export ARM_CONDITIONS="arm-matched arm-flat20 arm-shuffle arm-xyz-both"
    hours=4
  fi
  read -ra conditions <<< "$ARM_CONDITIONS"
  modes=${#conditions[@]}
  smoke=$(sbatch --parsable --export=ALL --array=0-$((modes-1)) --qos=debug -t 00:08:00 -J "chr-$cube-check" cubes.sh "$cube" arm-confirm smoke)
  sbatch --export=ALL --array=0-$((modes*4-1)) --dependency=afterok:${smoke%%;*} --kill-on-invalid-dep=yes -t "0$hours:00:00" -J "chr-$cube-goal" cubes.sh "$cube" arm-confirm
done
```

## Puzzle and Scene baselines

Submitted on 7 December 2026 under Tillicum STF. Use the official state-based play data, vanilla GCIQL with alpha 1.0 and expectile 0.9, and full current and goal observations. The launcher defaults to control on these two tasks. No Cube-specific transformation is applied.

| Dataset | Observation width | Smoke job | Baseline array | Time per seed requested |
| --- | ---: | ---: | ---: | ---: |
| puzzle-4x4-play-v0 | 83 | 585247 | 585248 | 3 h |
| scene-play-v0 | 40 | 585249 | 585250 | 4 h |

Each array index from 0 through 7 maps to training seed 9 through 16. Each seed runs 1M updates. Evaluate all five tasks for 50 episodes each at 100k, 800k, 900k and 1M. The first evaluation is diagnostic. Average the last three within seed, then report the mean and dispersion across seeds. Retain task-level results. Puzzle success depends on the button pattern. Scene also checks the cube, drawer and window. The goals differ from Cube, so future interventions must use the corresponding task definitions.

To reproduce from a fresh prepared directory with the [pilot dependencies](README.md), place the launcher alongside `upstream/`, `support/`, `extra/`, `data/`, `search/`, `logs/` and `runs/`. The original run used `/gpfs/projects/stf/cutecat/chr/ogbench/task-baseline-v1`. The commands below validate the four official files, submit a ten-update smoke test with one rollout for each environment, then gate each full run on its own test. The ID files prevent duplicate submissions.

```bash
set -euo pipefail
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
bash -n cubes.sh
export ARM_CONDITIONS=control
for dataset in puzzle-4x4-play-v0 scene-play-v0; do
  for suffix in -val ''; do
    file="$dataset$suffix.npz"
    if [[ ! -s "data/$file" ]]; then
      curl -fsSL --retry 2 --connect-timeout 18 --max-time 380 -o "$file.part" "https://rail.eecs.berkeley.edu/datasets/ogbench/$file"
      unzip -tq "$file.part"
      mv -n "$file.part" "data/$file"
    else
      unzip -tq "data/$file"
    fi
  done
done
for task in puzzle-4x4 scene; do
  if [[ "$task" == scene ]]; then hours=4; else hours=3; fi
  test ! -e "$task.smoke" && test ! -e "$task.full" || exit 1
  smoke=$(sbatch --parsable --export=ALL --array=0 --qos=debug -t 00:08:00 -J "chr-$task-check" cubes.sh "$task" arm-confirm smoke)
  echo "${smoke%%;*}" | tee "$task.smoke"
  full=$(sbatch --parsable --export=ALL --array=0-7 --dependency="afterok:${smoke%%;*}" --kill-on-invalid-dep=yes -t "0$hours:00:00" -J "chr-$task-base" cubes.sh "$task" arm-confirm)
  echo "${full%%;*}" | tee "$task.full"
done
```

## First evaluation of the four environments

The [Double array](results/double_585075.csv) completed all 12 runs on 7 December 2026. All runs have all four evaluations and a 1M checkpoint. The comparison uses the same seeds 9–12 for each condition, including the historical control. The primary score is the within-seed mean over 800k, 900k and 1M, averaged over seeds.

| Double goal inputs | 100k | Primary | Difference from control |
| --- | ---: | ---: | ---: |
| Full goals | 11.60% | 38.37% | — |
| XYZ for the actor | 41.00% | 52.00% | +13.63 pp |
| XYZ for Q and V | 49.00% | 62.43% | +24.07 pp |
| XYZ for both | 58.90% | 62.40% | +24.03 pp |

Value-only exceeded actor-only on all four seeds by 10.43 percentage points on average. Masking both accelerated early learning relative to masking only Q and V, but their late averages differed by just 0.03 points. This exploratory result does not establish equivalence. The masks exploit known task semantics and leave current observations intact.

The remaining three arrays were running at 13:14 PST on 7 December. All 16 [Triple runs](results/triple_585077.csv) reached 100k. The four-seed averages were 5.40% for XYZ on both paths, 1.00% for persistent 50% shuffling, 0.60% for count-matched shuffling and 0.30% for flat 20%. At 800k, the first two XYZ seeds (9 and 10) each scored 44.40%, against 2.40% and 3.60% for the [corresponding controls](results/triple_580921.csv). These are interim, incomplete comparisons. The eight-seed control means at 100k were 20.55% on [Puzzle](results/puzzle_4x4_585248.csv) and 36.50% on [Scene](results/scene_585250.csv).

## Actor-only and value-only transfer

Submitted 7 December 2026. Each environment uses four matched seeds (9–12) and two treatments. The primary comparison is the late score of value-only minus actor-only within seed. Also report both differences from the original control on the same seeds. Do not pool the eight baseline seeds into a four-seed comparison. All 24 runs use 1M updates and the schedule above. The 100k result is diagnostic. The four seeds form a screen, with no claim of equivalence.

| Environment | Retained goal features | Control | Smoke | Full |
| --- | --- | ---: | ---: | ---: |
| Cube Triple | Three cube positions | 580921 | 586071 | 586073 |
| Puzzle 4×4 | Sixteen binary button states in their original one-hot representation | 585248 | 586074 | 586075 |
| Scene | Cube position, two one-hot lock states, drawer and window positions | 585250 | 586076 | 586077 |

Even array indices mask the actor goal at training and evaluation. Odd indices mask the goal for Q, target Q and V, including the critic call in the actor loss. The actor still sees the full goal in the value-only condition. All current observations, network widths, sampled indices and reward targets are unchanged. These masks use knowledge of the success predicate. Neither treatment learns which features to select.

The check below reconstructs the retained inputs from raw simulator fields in the validation files, independently of the flattened observation layout. The extended check also checks quaternions and the horizontal projection of yaw against simulator qpos, checks the arm boundary and tests single examples and batches. In the prepared Tillicum directory, the exact commands are

```bash
set -euo pipefail
cd /gpfs/projects/stf/cutecat/chr/ogbench/cube-split-v1
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
bash -n cubes.sh
check_dir=$(mktemp -d)
patch -s -o "$check_dir/gciql_arm.py" upstream/impls/agents/gciql.py < arm_shuffle.patch
"$OG_PYTHON" -m py_compile "$check_dir/gciql_arm.py"
"$OG_PYTHON" - "$check_dir/gciql_arm.py" <<'PY'
import ast, sys
import numpy as jnp
source = open(sys.argv[1]).read()
for node in ast.parse(source).body:
    if getattr(node, 'name', '') in ('task_goal', 'drop_arm', 'drop_orientation', 'value_goal'):
        exec(ast.get_source_segment(source, node))
for env in ('cube-double', 'cube-triple', 'puzzle-4x4', 'scene'):
    with jnp.load(f'data/{env}-play-v0-val.npz') as data:
        goals = data['observations'][::101].astype(float)
        qpos = data['qpos'][::101].astype(float)
        expected = jnp.zeros_like(goals)
        if env != 'puzzle-4x4':
            cubes = {'cube-double': 2, 'cube-triple': 3, 'scene': 1}[env]
            for cube in range(cubes):
                start = 14 + cube * 7
                output = 19 + cube * 9
                expected[:, output:output+3] = (qpos[:, start:start+3] - [0.425, 0, 0]) * 10
        if env.startswith('cube-'):
            world = expected.copy()
            for cube in range(cubes):
                start = 17 + 7 * cube
                output = 22 + 9 * cube
                quat = qpos[:, start:start+4]
                w, x, y, z = quat.T
                # Float32 qpos loses yaw near vertical. Compare the horizontal projection without dividing by its norm.
                projection = jnp.stack([1 - 2*(y*y + z*z), 2*(w*z + x*y)], axis=1)
                yaw_pair = goals[:, output+4:output+6]
                jnp.testing.assert_allclose(jnp.linalg.norm(yaw_pair, axis=1), 1, atol=2e-6)
                length = jnp.linalg.norm(projection, axis=1, keepdims=True)
                jnp.testing.assert_allclose(yaw_pair * length, projection, atol=2e-6)
                world[:, output:output+4] = quat
                world[:, output+4:output+6] = yaw_pair
            no_orientation = expected.copy()
            no_orientation[:, :19] = goals[:, :19]
            jnp.testing.assert_allclose(goals[:, :6], qpos[:, :6], atol=2e-6)
            for ARM_MODE, transform, target in [
                ('arm-drop-value', drop_arm, world),
                ('orient-drop-value', drop_orientation, no_orientation),
            ]:
                jnp.testing.assert_allclose(transform(goals), target, atol=2e-6)
                jnp.testing.assert_allclose(transform(goals[0]), target[0], atol=2e-6)
                jnp.testing.assert_array_equal(value_goal(goals), transform(goals))
                keep = (jnp.r_[jnp.zeros(19), jnp.ones(9*cubes)] if transform == drop_arm else
                        jnp.r_[jnp.ones(19), jnp.tile([1,1,1,0,0,0,0,0,0], cubes)])
                jnp.testing.assert_array_equal(transform(goals), goals * keep)
                jnp.testing.assert_array_equal(transform(jnp.ones_like(goals[0])), keep)
        if env in ('puzzle-4x4', 'scene'):
            start = 19 if env == 'puzzle-4x4' else 28
            for i, states in enumerate(data['button_states'][::101].T):
                expected[:, start+4*i:start+4*i+2] = jnp.eye(2)[states.astype(int)]
        if env == 'scene':
            jnp.testing.assert_array_equal(drop_arm(goals)[:, 19:], goals[:, 19:])
            jnp.testing.assert_array_equal(drop_arm(goals)[:, :19], 0)
            expected[:, 36] = qpos[:, 23] * 18
            expected[:, 38] = qpos[:, 24] * 15
        jnp.testing.assert_allclose(task_goal(goals), expected, atol=2e-6)
        jnp.testing.assert_allclose(task_goal(goals[0]), expected[0], atol=2e-6)
        print(env, len(goals), 'validation rows verified')
PY
```

Run the following only for a new submission from a prepared directory. Each array depends on both of its own smoke runs. The test runs perform ten updates and one rollout each.

```bash
set -euo pipefail
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
for task in triple puzzle-4x4 scene; do
  if [[ "$task" == triple ]]; then
    export ARM_CONDITIONS="arm-xyz-actor arm-xyz-value"
  else
    export ARM_CONDITIONS="arm-task-actor arm-task-value"
  fi
  if [[ "$task" == puzzle-4x4 ]]; then hours=3; else hours=4; fi
  test ! -e "$task.smoke" && test ! -e "$task.full" || exit 1
  smoke=$(sbatch --parsable --export=ALL --array=0-1 --qos=debug -t 00:08:00 -J "chr-$task-path-test" cubes.sh "$task" arm-confirm smoke)
  echo "${smoke%%;*}" | tee "$task.smoke"
  full=$(sbatch --parsable --export=ALL --array=0-7 --dependency="afterok:${smoke%%;*}" --kill-on-invalid-dep=yes -t "0$hours:00:00" -J "chr-$task-path" cubes.sh "$task" arm-confirm)
  echo "${full%%;*}" | tee "$task.full"
done
```

## Joint masking and baseline results

The fixed-width joint mask on Triple completed all four seeds. Each score is the mean of 800k, 900k and 1M evaluations per seed. The comparison uses seeds 9–12 from [the original runs](results/triple_580921.csv) and [array 585077](results/triple_585077.csv).

| Triple condition | Overall | Single pick-and-place | Triple pick-and-place | Pick from stack | Cycle | Stack |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full goal | 3.40% | 15.50% | 1.33% | 0.17% | 0.00% | 0.00% |
| Arm warmup | 6.63% | 31.17% | 0.67% | 1.00% | 0.00% | 0.33% |
| XYZ for actor and values | 47.00% | 90.00% | 68.00% | 57.17% | 5.17% | 14.67% |

The joint mask improved every seed over full goals. Its gain extends to multi-object tasks, although cycle and stack remain difficult. The 20% uniform shuffle scored 6.23%, within 0.40 points of warmup. The experiment gives little reason to privilege the early schedule. These comparisons use a hand-specified goal representation.

The eight-seed baseline means and between-seed standard deviations are 28.37% ± 2.00 points for [Puzzle](results/puzzle_4x4_585248.csv) and 51.37% ± 3.88 for [Scene](results/scene_585250.csv). Restrict the transfer comparisons to their four matched seeds.

## Final paired transfer results

All 24 transfer jobs finished on 7 December 2026 with exit code zero, four evaluations per run and a saved 1M checkpoint. The table compares the same four training seeds (9–12) in every column. Each entry averages the 800k, 900k and 1M checkpoints within seed before averaging over seeds. Each checkpoint has 50 episodes per task across five tasks. The last column gives unadjusted paired 95% Student t intervals with three degrees of freedom. These exploratory intervals do not account for prior development on the same seeds or multiple comparisons.

| Environment | Full goals | Actor only | Q and V only | Both | Q and V minus actor, pp (95% interval) | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Double](results/double_585075.csv) | 38.37% | 52.00% | 62.43% | 62.40% | +10.43 [3.72, 17.15] | 4/4 |
| [Triple](results/triple_586073.csv) | 3.40% | 13.40% | 35.53% | 47.00% | +22.13 [15.45, 28.82] | 4/4 |
| [Puzzle 4×4](results/puzzle_4x4_586075.csv) | 27.87% | 30.00% | 30.70% | Unmeasured | +0.70 [−6.52, 7.92] | 2/4 |
| [Scene](results/scene_586077.csv) | 51.67% | 54.57% | 58.87% | Unmeasured | +4.30 [2.42, 6.18] | 4/4 |

Control sources are [Double](results/arm_confirm_575186.csv) with [retries](results/double_580914.csv), [Triple](results/triple_580921.csv), [Puzzle](results/puzzle_4x4_585248.csv) and [Scene](results/scene_585250.csv). The [joint Triple condition](results/triple_585077.csv) used the same evaluation seeds. In all 2,400 matched training log rows across the 12 new actor-only runs, the logged critic and value losses matched their controls exactly.

Filtering the value inputs gave a larger gain than filtering the policy inputs on both Cube tasks and Scene. On Triple, filtering the actor as well added 11.47 points over value-only (paired interval 3.45 to 19.48), including a 26.33-point gain on picking from a stack. The same overall contrast was −0.03 points on Double (−3.82 to 3.76). The point estimates suggest that the benefit of changing both inputs depends on the task. Puzzle showed no clear ordering of the single-path interventions. On Scene, value-only led on the first three tasks, while actor-only led on putting the cube in the drawer and on hard rearrangement.

These results concern a known success predicate in state-based GCIQL. They do not separate Q from V or establish that learned goal selection would work. A follow-up should check joint masking on Puzzle and Scene, replicate the primary contrasts on fresh seeds, and test whether the effect survives a change of learner.

## Joint masks and GCIVL replication

The first two arrays complete the GCIQL design on Puzzle and Scene. The other four repeat the full factorial comparison on the same seeds with [OGBench GCIVL](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/agents/gcivl.py). Use the [published commands](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/hyperparameters.sh) for each agent's hyperparameters. GCIVL uses alpha 10 with advantage-weighted regression and no Q network. GCIQL uses alpha 1 with DDPG+BC. Both use expectile 0.9 and a batch size of 1,024.

GCIVL uses the original agent for control runs. The actor intervention filters only policy goal inputs in training and evaluation. The value intervention filters the goals supplied to both online and target V, including the current and next V calls used to weight policy updates. The joint intervention combines these two changes. The sampler, reward labels, full current observations and network widths stay fixed. The new GCIVL patch imports the same goal mask as the GCIQL runs. These interventions use known success features.

Use seeds 9–12 and compare value-only minus actor-only within each environment and algorithm. Report all four cells and the additional gain from joint masking over value-only. Keep 100k as an early diagnostic. Average success over five tasks, 50 episodes per task, at 800k, 900k and 1M updates within seed. Compare training seeds rather than individual episodes. These seeds test transfer to another learner and do not constitute an independent seed replication. A difference between agents cannot isolate the role of Q because the policy update also differs.

In a prepared directory containing the pinned upstream code, the two patch files and the launcher, run `bash test_gcivl_goals.sh` to check the calls made by the patched methods against a recording network using NumPy. This CPU check is separate from the JAX smoke runs. To submit from a new prepared Tillicum directory, run the following in Bash. Each array starts after all of its own ten-update, one-rollout smoke runs pass. The GCIQL arrays use one condition and GCIVL uses four conditions in the order shown below. Seed is 9 plus the array index divided by the number of conditions, rounded down.

```bash
set -euo pipefail
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
for spec in gciql:puzzle-4x4 gciql:scene gcivl:double gcivl:triple gcivl:puzzle-4x4 gcivl:scene; do
    export OG_AGENT="${spec%:*}"
    task="${spec#*:}"
    prefix="$OG_AGENT-$task"
    if [[ "$OG_AGENT" == gciql ]]; then
        export ARM_CONDITIONS=arm-task-both
        count=1
    else
        export ARM_CONDITIONS="control arm-task-actor arm-task-value arm-task-both"
        count=4
    fi
    if [[ "$task" == double || "$task" == puzzle-4x4 ]]; then hours=3; else hours=4; fi
    if [[ ! -s "$prefix.smoke" ]]; then
        smoke=$(sbatch --parsable --export=ALL --array=0-$((count-1)) --qos=debug -t 00:08:00 -J "$prefix-test" cubes.sh "$task" arm-confirm smoke)
        echo "${smoke%%;*}" > "$prefix.smoke"
    fi
    if [[ ! -s "$prefix.full" ]]; then
        full=$(sbatch --parsable --export=ALL --array=0-$((4*count-1)) --dependency="afterok:$(cat "$prefix.smoke")" --kill-on-invalid-dep=yes -t "0$hours:00:00" -J "$prefix" cubes.sh "$task" arm-confirm)
        echo "${full%%;*}" > "$prefix.full"
    fi
    echo "$prefix smoke=$(cat "$prefix.smoke") full=$(cat "$prefix.full")"
done
```

## Separating arm and orientation on Cube

Protocol fixed before submitting the screen on 7 December 2026. The [validation analysis](results/goal_persistence.json) used [within-episode lagged correlations](goal_persistence.py). At lag 100 and threshold 0.5 it retained all Cube orientation features but only 2/6 Double and 6/9 Triple XYZ features. None of the 28 tested lag and threshold pairs recovered either Cube mask. Removing the first 19 entries retained every task feature in all four environments. Recall alone does not tell us whether keeping orientation hurts learning.

Use GCIQL on Double and Triple with seeds 9–12. Compare the existing full goal and value-only XYZ runs above with two width-preserving value-only conditions. `arm-drop-value` zeros entries 0–18 and retains the entire world state. `orient-drop-value` zeros the four quaternion and two yaw entries at offsets 3–8 of every nine-entry cube block starting at 19. Both leave the policy goal intact during training and evaluation. Apply the transform to V, Q, target Q and the Q call in the DDPG+BC update. Current observations, reward relabeling, sampling, hidden layers, hyperparameters and evaluation remain fixed. Use 1M updates, five tasks and 50 rollouts per task at 100k, 800k, 900k and 1M. Average the last three within seed. Never use the 100k diagnostic for selection.

For each environment compute G as mean XYZ value-only success minus mean control success on the same four seeds. Divide each intervention's mean paired improvement over control by G, using unrounded scores. Advance **proprioception-free critic goals** only if arm removal recovers at least 75% of G in **each** environment. If arm removal fails and orientation removal accounts for most of the gain instead, stop the automatic time-scale selection line. If neither explains the gain consistently, report the mixed result without promoting a variant. Report both fractions even if they overlap. No mask or cutoff will be tuned using evaluation goals.

Seeds 1–16 are development data. Write down the screen decision before launching or inspecting confirmation. If the gate passes, use fresh paired seeds 17–24 on Double, Triple and Scene for both GCIQL and GCIVL. Compare control, task-mask value-only and arm-drop value-only. GCIVL masks online and target V and the current and next V inputs for AWR weights. On Scene arm removal retains cube orientation, button positions and velocities, and drawer and window velocities. The task mask drops them. Report seed differences, unadjusted paired 95% t intervals and per-task results separately from screening. Use the same evaluation and training budget for the compact OGBench oracle and the GCIQL HER-Task comparison.

Use the extended NumPy check in the actor-only and value-only section above in `/gpfs/projects/stf/cutecat/chr/ogbench/cube-split-v1`, then run `bash test_gcivl_goals.sh` with the same Python environment on PATH. Submit only after both checks pass. Even indices remove the arm and odd indices remove orientation. Each pair uses seed 9 plus the integer quotient of the index and two.

```bash
set -euo pipefail
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
export OG_AGENT=gciql ARM_CONDITIONS="arm-drop-value orient-drop-value"
for task in double triple; do
    hours=3
    if [[ "$task" == triple ]]; then hours=4; fi
    if [[ ! -s "$task.smoke" ]]; then
        smoke=$(sbatch --parsable --export=ALL --array=0-1 --qos=debug -t 00:08:00 -J "split-$task-test" cubes.sh "$task" arm-confirm smoke)
        echo "${smoke%%;*}" > "$task.smoke"
    fi
    if [[ ! -s "$task.full" ]]; then
        full=$(sbatch --parsable --export=ALL --array=0-7 --dependency="afterok:$(cat "$task.smoke")" --kill-on-invalid-dep=yes -t "0$hours:00:00" -J "split-$task" cubes.sh "$task" arm-confirm)
        echo "${full%%;*}" > "$task.full"
    fi
    echo "$task smoke=$(cat "$task.smoke") full=$(cat "$task.full")"
done
```

The screen was registered in [355df70](https://github.com/RuokeZhang/goal-learning-lab/commit/355df70f3ca21ce52673b9e259e16fd792060422) before submission. The raw-field check passed on 992 Double, 2,974 Triple, 992 Puzzle and 992 Scene validation rows. Near a vertical cube axis, float32 qpos cannot uniquely recover yaw. The check verifies the unit yaw vector and its unnormalized horizontal projection, then checks the exact stored coordinates under both masks. All four GPU smoke jobs exited successfully before their respective full arrays could run.

| GCIQL screen | Smoke | Full | Runs | Seeds |
| --- | ---: | ---: | ---: | --- |
| Double | 590345 | 590346 | 8 | 9–12 |
| Triple | 590347 | 590348 | 8 | 9–12 |

The earlier joint and learner transfer arrays use the same development seeds. Their smoke and full job IDs are GCIQL Puzzle 590262/590263, GCIQL Scene 590264/590265, GCIVL Double 590266/590267, GCIVL Triple 590268/590269, GCIVL Puzzle 590270/590271 and GCIVL Scene 590272/590273. Keep all of these runs separate from confirmation.

## Matched baseline design

Use the pinned OGBench learners and full current observations throughout. Both external representations use task knowledge. Right-pad each goal vector with zeros to the original observation width. This preserves first-layer dimensions, hidden widths and initialization. Separate the historical compact oracle results from this matched comparison.

- `oraclerep-fixed` uses [OGBench oracle representations](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/ogbench/relabel_utils.py#L93-L155) from the dataset at the original sampled indices and the corresponding oracle environment at evaluation. The simulator provides six values on Double, nine on Triple and seven on Scene. Pad both training and evaluation goals for GCIQL and GCIVL.
- `her-task` ports the [GCIQL HER-Task representation](https://github.com/cvg25/gs_her/blob/7dfcde2b73884a78464f766037cebc7462afd69f/src/agent/gciql.py#L142-L143) to the pinned OGBench learner. The goal input concatenates the projected current state and projected goal. Recompute the current-state part from the next observation when bootstrapping. The [separate full-state input](https://github.com/cvg25/gs_her/blob/7dfcde2b73884a78464f766037cebc7462afd69f/src/agent/networks/gc_mlp.py) remains available. Use the [published Double and Scene indices](https://github.com/cvg25/gs_her/blob/7dfcde2b73884a78464f766037cebc7462afd69f/src/data/ogbench.py#L80-L100), including just the on-bit per Scene switch. Triple is an extension that adds the third cube's XYZ. This tests the input rule under matched training. It does not reproduce the authors' separate PyTorch optimizer, goal encoder, two V heads or demonstration bound on Q targets.

In `/gpfs/projects/stf/cutecat/chr/ogbench/matched-goals-v1` run `PATH=/gpfs/projects/stf/cutecat/cooking/env/bin:$PATH bash test_matched_goals.sh`. The check generates all 27 job-local configurations with a no-op runner in a temporary directory. It never loads a model or starts training.

### Overnight execution boundary

The subsequent overnight plan supersedes the conditional launch described above. The screen determines eligibility only. Fresh confirmation, new transfer runs, GCIVL and external baselines require later human approval. Previously submitted jobs remain untouched. The [Cube Double search](SEARCH_V2.md) uses only development seeds and can start its references independently of this screen.

From the repository root, run `python3 -B ogbench/cube_split_report.py ogbench/results` after both screening CSVs are present. The collector runs `/gpfs/projects/stf/cutecat/cooking/env/bin/python3 -B cube_split_report.py screen-inputs ../runs` in the prepared Tillicum search-v2 directory after Slurm reports all 16 full runs completed successfully. It checks the seed, condition, horizon, task scores, flags and final checkpoint before creating the new CSVs. It refuses to replace a different file.

### Completed joint conditions and first GCIVL comparison

All eight GCIQL joint runs and the 16 GCIVL Double runs completed. These development comparisons use seeds 9–12 and the mean of the final three evaluations. Intervals are paired, unadjusted 95% t intervals in percentage points.

| Learner and environment | Control | Actor only | Value only | Both | Both minus value (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [GCIQL Puzzle](results/puzzle_4x4_joint_590263.csv) | 27.87% | 30.00% | 30.70% | 30.30% | −0.40 [−7.69, 6.89] |
| [GCIQL Scene](results/scene_joint_590265.csv) | 51.67% | 54.57% | 58.87% | 60.13% | +1.27 [−1.09, 3.62] |
| [GCIVL Double](results/gcivl_double_590267.csv) | 36.70% | 55.30% | 50.70% | 59.20% | +8.50 [−6.59, 23.59] |

The two new joint masks complete the previously unmeasured cells. Neither establishes a clear gain over value-only. On Double the ordering of the single-path interventions reversed across learners. GCIVL value-only minus actor-only was −4.60 points [−20.67, 11.47], with one win in four seeds. The GCIQL estimate was +10.43 points. The GCIVL interval is wide. Neither an advantage of actor-only nor a learner-independent value advantage follows from these four seeds. All 1,600 paired GCIQL log records agreed on value and critic losses when adding the actor mask. All 1,600 paired GCIVL Double records agreed on value loss and mean advantage when only the actor mask changed.

### GCIVL transfer results

All 64 GCIVL runs completed with four evaluations and a saved 1M checkpoint. The corresponding eight GCIQL joint runs also completed. The 6,400 paired GCIVL training records matched exactly on value loss and mean advantage when only the actor input changed. All entries use seeds 9–12. The two contrast columns show percentage points with paired, unadjusted 95% t intervals.

| Environment | Full goals | Actor only | Value only | Both | Value minus actor | Both minus value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Double](results/gcivl_double_590267.csv) | 36.70% | 55.30% | 50.70% | 59.20% | −4.60 [−20.67, 11.47] | +8.50 [−6.59, 23.59] |
| [Triple](results/gcivl_triple_590269.csv) | 0.70% | 7.60% | 11.67% | 17.50% | +4.07 [−0.30, 8.44] | +5.83 [1.47, 10.20] |
| [Puzzle](results/gcivl_puzzle_4x4_590271.csv) | 11.63% | 0.77% | 5.57% | 4.67% | +4.80 [3.19, 6.41] | −0.90 [−4.28, 2.48] |
| [Scene](results/gcivl_scene_590273.csv) | 45.23% | 56.60% | 64.80% | 66.97% | +8.20 [−8.62, 25.02] | +2.17 [−7.72, 12.05] |

The strongest shared pattern is the additional benefit of the actor mask on Triple after value masking. On both learners it improved every paired seed. GCIVL on Puzzle illustrates why a positive value-minus-actor contrast can mislead. All three interventions scored below full goals, with the joint condition losing 6.97 points [−9.39, −4.55]. A universal advantage for value-only filtering is unsupported.

## Cube screen decision

The preregistered statistic is the ratio of mean paired gains. Each seed score averages five tasks at 800k, 900k and 1M. The 100k diagnostic is excluded. Percentages below use the same four development seeds in every cell.

| Environment | Seed | Control | XYZ value | Arm removed | Orientation removed | G (pp) | Arm recovery | Orientation recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Double](results/double_split_590346.csv) | 9 | 38.93% | 61.33% | 54.67% | 42.80% | 22.40 | 70.24% | 17.26% |
| [Double](results/double_split_590346.csv) | 10 | 33.47% | 62.67% | 45.33% | 48.53% | 29.20 | 40.64% | 51.60% |
| [Double](results/double_split_590346.csv) | 11 | 36.93% | 62.93% | 37.07% | 46.80% | 26.00 | 0.51% | 37.95% |
| [Double](results/double_split_590346.csv) | 12 | 44.13% | 62.80% | 39.33% | 40.80% | 18.67 | -25.71% | -17.86% |
| [Double](results/double_split_590346.csv) | Mean | 38.37% | 62.43% | 44.10% | 44.73% | 24.07 | 23.82% | 26.45% |
| [Triple](results/triple_split_590348.csv) | 9 | 2.27% | 33.73% | 29.33% | 3.60% | 31.47 | 86.02% | 4.24% |
| [Triple](results/triple_split_590348.csv) | 10 | 4.67% | 34.27% | 36.40% | 6.67% | 29.60 | 107.21% | 6.76% |
| [Triple](results/triple_split_590348.csv) | 11 | 2.40% | 40.27% | 23.20% | 6.80% | 37.87 | 54.93% | 11.62% |
| [Triple](results/triple_split_590348.csv) | 12 | 4.27% | 33.87% | 30.80% | 9.87% | 29.60 | 89.64% | 18.92% |
| [Triple](results/triple_split_590348.csv) | Mean | 3.40% | 35.53% | 29.93% | 6.73% | 32.13 | 82.57% | 10.37% |

Paired 95% t intervals use three degrees of freedom. The recovery column in each mean row divides the mean improvement by mean G. Its interval in the next table inverts the paired t test (Fieller). The final column averages individual seed ratios and gives their paired t interval. These exploratory intervals are unadjusted. Recovery can exceed 100% or be negative.

| Environment | Removed | Gain vs control (pp) | Gain vs XYZ (pp) | Ratio of means (%) | Mean of ratios (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| Double | Arm | 5.73 [-9.64, 21.10] | -18.33 [-31.97, -4.70] | 23.82% [-47.83, 80.71] | 21.42 [-46.16, 89.00] |
| Double | Orientation | 6.37 [-6.24, 18.97] | -17.70 [-23.09, -12.31] | 26.45% [-37.06, 60.63] | 22.24 [-25.86, 70.34] |
| Triple | Arm | 26.53 [19.41, 33.66] | -5.60 [-18.56, 7.36] | 82.57% [51.27, 128.24] | 84.45 [49.84, 119.05] |
| Triple | Orientation | 3.33 [0.14, 6.52] | -28.80 [-35.17, -22.43] | 10.37% [0.47, 20.23] | 10.38 [0.10, 20.67] |

**Decision.** Arm removal missed the two-environment gate. Orientation removal did not consistently explain most of the gain instead. No automatic-selection method advances. No fresh-seed confirmation was launched. These marginal effects can interact and are not additive shares.

## Fresh-seed confirmation

**Origin and scope.** We formed H1 **after** seeing Step 1 on development seeds 9–12. The 75% recovery gate failed on Double (23.82%) and passed on Triple (82.57%). The original two-environment decision remains a failure. This study tests a narrower Triple hypothesis on seeds 17–24, unused in development. Seeds 1–16 never enter these estimates. Search v2 must be paused on Tillicum before submission. No change to masks, methods, seeds or stopping rules may follow interim evaluations.

**Primary H1.** On `cube-triple-play-v0`, GCIQL with `arm-drop-value` improves success over full-goal `control`. Zero exactly goal entries 0–18 in V, Q, target Q and the Q call in the DDPG+BC loss. Keep full goals for the actor at training and evaluation. For GCIVL, apply the same transform to online and target V and to both current and next V inputs for AWR weights. In `arm-drop-both` additionally zero goal entries 0–18 for the actor at training and evaluation. All variants preserve the entire current and next observations, goal width, sampled indices, reward relabeling, networks, losses and pinned hyperparameters. The arm split requires knowledge of the robot boundary only. Cube orientations remain available. Scene retains those orientations, button positions and velocities, and drawer and window velocities. Puzzle retains button positions and velocities.

**Endpoint and decision.** Train for 1M updates. At 100k, 800k, 900k and 1M reset with `1000000 + 100 * seed + step // 100000` before evaluating all five tasks with 50 episodes each. The 100k score is diagnostic only. Average the five equal-weight task success rates at each of the final three checkpoints, then average those checkpoints within seed (750 episodes). Compute treatment minus reference in percentage points within each of the eight seeds. Report mean difference, strict wins out of eight, the eight paired differences, per-task and overall success, a two-sided paired t test and a 95% paired t interval (df 7). H1 requires the interval to exclude zero in the positive direction. An entirely negative interval is evidence against H1. An interval covering zero is inconclusive. For identical seed differences report the point interval and limiting p of 1 at zero or 0 otherwise. Report adverse, null and favorable effects alike.

**Single secondary family.** Use two-sided paired tests and unadjusted 95% intervals for all 15 contrasts, with Holm adjustment at familywise 0.05. Seven compare `arm-drop-value` against control on GCIQL Double, Scene and Puzzle 4×4 and on GCIVL Triple, Double, Scene and Puzzle 4×4. Eight compare `arm-drop-both` against `arm-drop-value` for both learners on all four environments. Publish Tier 2 descriptive outcomes when complete. Compute all 15 adjusted p-values together after Tier 3. Compare the paired 5k-step logs exactly when adding the actor mask. Count records matching on both value and critic loss for GCIQL and on both value loss and mean advantage for GCIVL, out of 6,400 per learner. Report discrepancies even if the success comparison is favorable.

**Context.** Reuse the [matched-goals-v1 definitions](#matched-baseline-design) unchanged on Double, Triple and Scene. Run `oraclerep-fixed` with GCIQL and GCIVL and `her-task` with GCIQL only, including our documented three-cube extension. Same seeds, budget and endpoints. No retuning, tests or multiple-comparison claims for these nine cells.

### Published protocol and comparability

[OGBench Table 2 and Appendix E.4](https://arxiv.org/pdf/2410.20092) report state-based success as the mean ± standard deviation across eight seeds. Each seed averages five goals × 50 episodes at 800k, 900k and 1M. The [pinned Triple commands](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/hyperparameters.sh#L625-L630) override the generic 20-episode default with 50. The [evaluation loop](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/main.py#L113-L149) averages tasks. The paper specifies the across-seed and checkpoint aggregation.

The published Triple-play success figures use this endpoint. GCIQL scored 3 ± 1% in OGBench, LAVL 11 ± 2% in [LAVL Table 1 and Appendix A.2](https://arxiv.org/pdf/2605.25740), and CTA 17 ± 1% in [CTA Table 1 and its evaluation protocol](https://arxiv.org/pdf/2605.20609). The [CTA Triple command](https://github.com/rllab-snu/CTA/blob/e9f348f074576294e0493c8dfea3651135894e46/impls/hyperparameters.sh#L5) inherits [1M updates, 100k spacing and 50 episodes per task](https://github.com/rllab-snu/CTA/blob/e9f348f074576294e0493c8dfea3651135894e46/impls/main.py#L31-L37). These are descriptive references only. We omit step 1 and 200k–700k evaluations and explicitly seed resets. The [evaluation routine](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/utils/evaluation.py#L64) draws from NumPy, so RNG consumption can differ. We make no assumption of identical rollouts or shared seeds with published runs. Use our fresh control for inference. Published SDs and paired confidence intervals measure different quantities.

### Execution and reporting

The [frozen analysis](confirm_report.py) checks Slurm success for all array elements through the requested tier, unique receipts, run identity, four complete evaluation rows and a nonempty final checkpoint before emitting results. CSVs are write-once with identical reruns permitted. The [status log](CONFIRM_STATUS.md) records execution and problems. No partial Tier 1 scores enter scheduling. Thirty-three separate 10-update, one-rollout smoke jobs use development seed 9. Every full array requires its own successful smoke and all prior smoke checks. Tiers contain 16, 112, 64 and 72 full runs respectively. Four lanes of eight full runs leave room for smoke jobs. Tier 2 may smoke 14 cells alongside the 16 primary runs. A fifth full lane opens only after all smoke tests pass. Maximum concurrency is 40 MIG slices.

### Primary result

Overall success is mean ± sample SD across seeds. T1–T5 are mean success rates in benchmark order (%).

| Learner | Environment | Condition | Overall (%) | T1 | T2 | T3 | T4 | T5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gciql | triple | control | 3.15 ± 1.37 | 14.17 | 1.08 | 0.17 | 0.00 | 0.33 |
| gciql | triple | arm-drop-value | 21.20 ± 4.12 | 66.17 | 21.50 | 9.92 | 3.17 | 5.25 |

| Learner | Environment | Difference | Mean pp [unadjusted 95% CI] | Wins | Two-sided p | Holm p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| gciql | triple | arm-drop-value − control | +18.05 [+14.00, +22.10] | 8/8 | 1.5229e-05 | — |

H1 is supported.

[Evaluations](results/confirm_v1_tier1_evaluations.csv)

[Paired](results/confirm_v1_tier1_paired.csv)

### Secondary outcomes before family correction

Overall success is mean ± sample SD across seeds. T1–T5 are mean success rates in benchmark order (%).

| Learner | Environment | Condition | Overall (%) | T1 | T2 | T3 | T4 | T5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gciql | double | control | 38.28 ± 4.08 | 64.33 | 55.67 | 42.83 | 4.83 | 23.75 |
| gciql | double | arm-drop-value | 43.80 ± 8.10 | 74.42 | 52.50 | 53.92 | 6.50 | 31.67 |
| gciql | scene | control | 52.20 ± 2.81 | 93.42 | 84.50 | 77.25 | 5.42 | 0.42 |
| gciql | scene | arm-drop-value | 41.43 ± 3.77 | 82.50 | 60.67 | 60.33 | 3.25 | 0.42 |
| gciql | puzzle-4x4 | control | 26.62 ± 2.57 | 43.00 | 2.00 | 43.00 | 19.75 | 25.33 |
| gciql | puzzle-4x4 | arm-drop-value | 32.57 ± 2.18 | 46.33 | 1.08 | 54.42 | 29.25 | 31.75 |
| gcivl | triple | control | 0.75 ± 0.38 | 3.58 | 0.00 | 0.17 | 0.00 | 0.00 |
| gcivl | triple | arm-drop-value | 5.32 ± 1.08 | 24.00 | 0.42 | 1.67 | 0.00 | 0.50 |
| gcivl | double | control | 36.55 ± 3.71 | 58.33 | 54.17 | 43.00 | 6.33 | 20.92 |
| gcivl | double | arm-drop-value | 32.67 ± 5.40 | 61.33 | 40.50 | 35.08 | 4.75 | 21.67 |
| gcivl | scene | control | 40.87 ± 4.65 | 76.33 | 59.33 | 58.92 | 6.67 | 3.08 |
| gcivl | scene | arm-drop-value | 44.93 ± 3.27 | 82.33 | 68.25 | 62.92 | 8.25 | 2.92 |
| gcivl | puzzle-4x4 | control | 12.95 ± 1.70 | 17.83 | 13.42 | 12.42 | 12.00 | 9.08 |
| gcivl | puzzle-4x4 | arm-drop-value | 7.78 ± 2.52 | 12.17 | 6.75 | 7.92 | 7.08 | 5.00 |

The next table of paired contrasts reports the joint Holm correction for all 15 secondary comparisons.

[Evaluations](results/confirm_v1_tier2_evaluations.csv)

### Secondary tests and training invariance

Overall success is mean ± sample SD across seeds. T1–T5 are mean success rates in benchmark order (%).

| Learner | Environment | Condition | Overall (%) | T1 | T2 | T3 | T4 | T5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gciql | triple | arm-drop-both | 33.97 ± 7.36 | 86.92 | 53.17 | 18.67 | 4.83 | 6.25 |
| gciql | double | arm-drop-both | 42.93 ± 4.61 | 76.17 | 52.25 | 54.92 | 4.50 | 26.83 |
| gciql | scene | arm-drop-both | 45.37 ± 3.62 | 86.17 | 67.75 | 64.58 | 7.58 | 0.75 |
| gciql | puzzle-4x4 | arm-drop-both | 32.48 ± 4.59 | 47.08 | 1.42 | 57.17 | 25.92 | 30.83 |
| gcivl | triple | arm-drop-both | 6.22 ± 2.52 | 28.25 | 0.08 | 2.50 | 0.08 | 0.17 |
| gcivl | double | arm-drop-both | 34.80 ± 3.39 | 64.00 | 40.33 | 40.67 | 4.50 | 24.50 |
| gcivl | scene | arm-drop-both | 43.23 ± 4.00 | 79.25 | 65.33 | 59.00 | 9.42 | 3.17 |
| gcivl | puzzle-4x4 | arm-drop-both | 6.78 ± 1.42 | 11.25 | 5.92 | 6.50 | 5.42 | 4.83 |

| Learner | Environment | Difference | Mean pp [unadjusted 95% CI] | Wins | Two-sided p | Holm p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| gciql | double | arm-drop-value − control | +5.52 [-2.00, +13.03] | 6/8 | 0.12608 | 1 |
| gciql | scene | arm-drop-value − control | -10.77 [-12.92, -8.61] | 0/8 | 7.0719e-06 | 0.00010608 |
| gciql | puzzle-4x4 | arm-drop-value − control | +5.95 [+3.06, +8.84] | 8/8 | 0.0018205 | 0.021846 |
| gcivl | triple | arm-drop-value − control | +4.57 [+3.47, +5.67] | 8/8 | 2.4379e-05 | 0.00034131 |
| gcivl | double | arm-drop-value − control | -3.88 [-10.19, +2.43] | 2/8 | 0.18892 | 1 |
| gcivl | scene | arm-drop-value − control | +4.07 [-1.33, +9.46] | 3/8 | 0.11789 | 1 |
| gcivl | puzzle-4x4 | arm-drop-value − control | -5.17 [-7.76, -2.57] | 0/8 | 0.0022004 | 0.024205 |
| gciql | triple | arm-drop-both − arm-drop-value | +12.77 [+6.74, +18.79] | 8/8 | 0.0015475 | 0.020118 |
| gciql | double | arm-drop-both − arm-drop-value | -0.87 [-7.48, +5.74] | 4/8 | 0.76557 | 1 |
| gciql | scene | arm-drop-both − arm-drop-value | +3.93 [+0.50, +7.37] | 8/8 | 0.030344 | 0.30344 |
| gciql | puzzle-4x4 | arm-drop-both − arm-drop-value | -0.08 [-3.02, +2.86] | 4/8 | 0.94843 | 1 |
| gcivl | triple | arm-drop-both − arm-drop-value | +0.90 [-0.82, +2.62] | 5/8 | 0.25598 | 1 |
| gcivl | double | arm-drop-both − arm-drop-value | +2.13 [-2.59, +6.85] | 5/8 | 0.32067 | 1 |
| gcivl | scene | arm-drop-both − arm-drop-value | -1.70 [-6.38, +2.98] | 2/8 | 0.41875 | 1 |
| gcivl | puzzle-4x4 | arm-drop-both − arm-drop-value | -1.00 [-2.43, +0.43] | 2/8 | 0.14278 | 1 |

GCIQL matched exactly on 4,800 of 6,400 paired training records.

GCIVL matched exactly on 6,400 of 6,400 paired training records.

**Invariance failed. Investigate before attributing changes to the actor input.**

[Evaluations](results/confirm_v1_tier3_evaluations.csv)

[Paired](results/confirm_v1_tier3_paired.csv)

[Invariance](results/confirm_v1_tier3_invariance.csv)

All 1,600 discrepancies came from GCIQL on Puzzle 4×4. Value and critic losses already differed at the first logged step (5k) in every seed. The largest absolute differences over training were 0.05442 for value loss and 0.55981 for critic loss. The paired flags matched apart from output paths, and generated sources matched apart from the condition constant. The cause is unresolved. On Triple, all 1,600 paired GCIQL records matched exactly.

### Matched context

Overall success is mean ± sample SD across seeds. T1–T5 are mean success rates in benchmark order (%).

| Learner | Environment | Condition | Overall (%) | T1 | T2 | T3 | T4 | T5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gciql | triple | oraclerep-fixed | 50.15 ± 4.49 | 94.58 | 79.42 | 57.00 | 5.33 | 14.42 |
| gciql | triple | her-task | 47.08 ± 4.99 | 90.67 | 71.42 | 54.00 | 6.67 | 12.67 |
| gciql | double | oraclerep-fixed | 62.43 ± 2.26 | 94.08 | 80.25 | 83.50 | 8.92 | 45.42 |
| gciql | double | her-task | 64.85 ± 1.74 | 93.92 | 83.58 | 84.75 | 12.17 | 49.83 |
| gciql | scene | oraclerep-fixed | 60.35 ± 2.46 | 98.58 | 93.67 | 92.67 | 12.83 | 4.00 |
| gciql | scene | her-task | 58.07 ± 1.36 | 98.42 | 93.58 | 90.50 | 7.42 | 0.42 |
| gcivl | triple | oraclerep-fixed | 20.27 ± 3.66 | 69.75 | 3.17 | 22.58 | 0.83 | 5.00 |
| gcivl | double | oraclerep-fixed | 61.80 ± 3.71 | 91.00 | 76.00 | 77.17 | 6.75 | 58.08 |
| gcivl | scene | oraclerep-fixed | 65.52 ± 5.49 | 98.50 | 91.42 | 87.33 | 33.17 | 17.17 |

Context only. No significance tests were performed.

[Evaluations](results/confirm_v1_tier4_evaluations.csv)

The same-seed overall means (%) below place each supported context method next to the three goal conditions. Both context methods use task-specific representations.

| Learner | Environment | Control | Drop arm from critic goal | Drop arm from both goals | OGBench oracle | HER-Task |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GCIQL | triple | 3.15 | 21.20 | 33.97 | 50.15 | 47.08 |
| GCIQL | double | 38.28 | 43.80 | 42.93 | 62.43 | 64.85 |
| GCIQL | scene | 52.20 | 41.43 | 45.37 | 60.35 | 58.07 |
| GCIVL | triple | 0.75 | 5.32 | 6.22 | 20.27 | — |
| GCIVL | double | 36.55 | 32.67 | 34.80 | 61.80 | — |
| GCIVL | scene | 40.87 | 44.93 | 43.23 | 65.52 | — |

## Cube Quadruple preregistration

The method was developed on the fixed evaluation tasks of Double, Triple, Puzzle and Scene. No Quadruple data, evaluation result from our own runs, or tuning on Quadruple was used during method development. This is our first test on these unseen evaluation tasks. We checked published baselines and fixed the comparisons before inspecting our own Quadruple scores. The dataset verification, mask checks and timing runs serve operational purposes.

Use the standard state dataset `cube-quadruple-play-v0`. OGBench lists 5M transitions (5,000 training episodes of horizon 1,000), observation width 55 and action width 5. Table 2 gives both GCIQL and GCIVL 0 ± 0% after rounding. The [paper, Tables 2 and appendix dataset statistics](https://arxiv.org/pdf/2410.20092), [generation command](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/data_gen_scripts/commands.sh#L118) and [learner commands](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/hyperparameters.sh#L638-L643) specify the standard version, 50 episodes per task and policy coefficients 1.0 (GCIQL DDPG+BC) and 10.0 (GCIVL AWR). Use the pinned full-state learner settings, including expectile 0.9, batch size 1,024 and 1M updates.

**HQ.** GCIQL with `arm-drop-both` improves over full-goal control. Use fresh paired seeds 25–32. At 100k, 800k, 900k and 1M apply the confirmation reset formula and evaluate five tasks × 50 episodes. Average the last three evaluations within seed. Report all eight paired differences, strict wins, per-task rates, mean difference in percentage points and two-sided paired t interval and test (df 7). HQ requires the 95% interval to lie above zero. Report an interval below zero as an adverse result and an interval containing zero as inconclusive. Apply the previously specified constant-difference convention.

**Secondary family.** Apply Holm adjustment across exactly three two-sided paired comparisons against each learner's own control. These are GCIQL value-only, GCIVL value-only and GCIVL both. Also report unadjusted intervals. Retain full current observations in every condition. In `arm-drop-value` zero goal indices 0–18 for GCIQL V, Q, target Q and the critic call in the actor update, or for GCIVL online/target V and the two V calls determining AWR weights. In `arm-drop-both` also zero those entries on actor inputs during training and evaluation. Leave all 36 goal-world features intact.

**Context and descriptive comparisons.** Run the fixed-width official oracle on both learners. GCIQL HER-Task extends directly by appending the fourth cube's XYZ to the existing projection. Its 12 current and 12 goal features fit in width 55. Neither context method enters hypothesis tests. Report GCIQL both minus control together for Double and Triple (archived seeds 17–24) and Quadruple (25–32). These estimates use different seed cohorts and task sets and support no significance claim about scaling. Near-zero control success limits the observable size of losses. Report absolute success and per-task counts at floor. Timing and smoke jobs use development seed 9. Keep at most 40 MIG slices in use across these follow-ups. See the [execution log](NEXT_STATUS.md).

### Cube Quadruple results on held-out tasks

All 72 runs completed at 1M updates. The preregistered GCIQL comparison supports HQ. Removing arm features from both goals produced 35 successes in 6,000 endpoint episodes, compared with zero for control. The paired differences on seeds 25–32 were 0.00, +0.13, +0.93, +0.27, +0.67, +1.33, +1.07 and +0.27 percentage points. Seven seeds improved and one tied. The paired mean gain was +0.58 percentage points (95% CI +0.18 to +0.99, two-sided p = .0118). Each task contributed 1,200 episodes per condition. Success counts by task were 34, 1, 0, 0 and 0 for arm-drop-both and zero on every task for control. Almost all of the gain came from picking and placing two cubes in the four-cube scene.

Success is the mean across eight seeds with sample SD in parentheses. Each seed contributes the mean at 800k, 900k and 1M. Task columns give percentages. The oracle and HER-Task use task-specific inputs and are included for context.

| Learner | Goal condition | Overall % (SD) | Double pick-and-place | Quadruple pick-and-place | Pick-and-place from square | Cycle | Stack |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GCIQL | control | 0.00 (0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| GCIQL | arm-drop-value | 0.17 (0.29) | 0.83 | 0.00 | 0.00 | 0.00 | 0.00 |
| GCIQL | arm-drop-both | 0.58 (0.49) | 2.83 | 0.08 | 0.00 | 0.00 | 0.00 |
| GCIQL | oraclerep-fixed | 6.13 (3.73) | 25.17 | 4.17 | 1.08 | 0.08 | 0.17 |
| GCIQL | her-task | 6.47 (3.73) | 26.33 | 4.25 | 1.58 | 0.08 | 0.08 |
| GCIVL | control | 0.00 (0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| GCIVL | arm-drop-value | 0.00 (0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| GCIVL | arm-drop-both | 0.00 (0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| GCIVL | oraclerep-fixed | 0.00 (0.00) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

| Learner | Goal condition vs. control | Mean pp [95% CI] | Strict wins | Two-sided p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| GCIQL | arm-drop-both | +0.58 [+0.18, +0.99] | 7/8 | 0.01177 | — |
| GCIQL | arm-drop-value | +0.17 [-0.08, +0.41] | 3/8 | 0.1501 | 0.4503 |
| GCIVL | arm-drop-value | +0.00 [+0.00, +0.00] | 0/8 | 1 | 1 |
| GCIVL | arm-drop-both | +0.00 [+0.00, +0.00] | 0/8 | 1 | 1 |

None of the three secondary contrasts passed Holm correction. For GCIVL, all eight paired differences were zero in each contrast. The [0, 0] sample intervals follow the preregistered constant-difference convention. Zero observed control success limits the ability to detect further losses. For GCIQL, the task-aware oracle reached 6.13% and HER-Task reached 6.47%.

| GCIQL environment | Seeds | Control % | Arm-drop-both % | Gain (pp) |
| --- | --- | ---: | ---: | ---: |
| Cube Double | 17–24, archived | 38.28 | 42.93 | +4.65 |
| Cube Triple | 17–24, archived | 3.15 | 33.97 | +30.82 |
| Cube Quadruple | 25–32, held out | 0.00 | 0.58 | +0.58 |

GCIQL arm-drop-both reached 67.7% of the matched oracle success on Triple (33.97/50.15) and 9.5% on Quadruple (0.5833/6.1333). The Quadruple effect has the same direction. Control recorded zero successes and GCIVL scored zero under every condition, including the official oracle representation. Quadruple is too close to the floor to test generalisation or scaling. The pinned task name for the 34 of 35 successes is double pick-and-place (two target positions change).

Observed endpoint success counts out of 1,200 per task and condition follow in benchmark order.

| Learner | Goal condition | T1 | T2 | T3 | T4 | T5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GCIQL | arm-drop-both | 34 | 1 | 0 | 0 | 0 |
| GCIQL | control | 0 | 0 | 0 | 0 | 0 |
| GCIQL | arm-drop-value | 10 | 0 | 0 | 0 | 0 |
| GCIQL | oraclerep-fixed | 302 | 50 | 13 | 1 | 2 |
| GCIQL | her-task | 316 | 51 | 19 | 1 | 1 |
| GCIVL | arm-drop-both | 0 | 0 | 0 | 0 | 0 |
| GCIVL | control | 0 | 0 | 0 | 0 | 0 |
| GCIVL | arm-drop-value | 0 | 0 | 0 | 0 | 0 |
| GCIVL | oraclerep-fixed | 0 | 0 | 0 | 0 | 0 |

[All checkpoint evaluations](results/quadruple_evaluations.csv) · [All eight seed differences per contrast and paired tests](results/quadruple_paired.csv)

### Scene diagnosis predictions and measurement plan

Before diagnostic inference, we predict that removing goal-arm coordinates improves held-out temporal ordering on Triple. A decrease on Scene would support the use of goal-arm information as a temporal cue in that environment. This is a diagnostic reuse of the saved GCIQL 1M models from seeds 17–24. It contributes no new confirmation seeds. Use identical validation examples for all checkpoints, a common start within each episode, and future goals at lags 10, 50, 100, 200 and 400. Compare V with negative lag using Spearman correlation and score same-start near/far goal rankings separated by at least 50 steps (ties get half credit). Restrict the same pairs by low world distance and high arm distance and conversely. Define distances as RMS standardized coordinate differences, with per-group lower and upper quartiles on the validation pair pool, fixed without critic outputs. Report coverage and ties for each group. For restricted Spearman, pool the two endpoints of each selected pair with equal pair weight.

On disjoint training episodes, predict the most displaced object between start and goal (including a stationary class) from goal-world features, goal effector XYZ and gripper, and their combination. Use the same split for all inputs, with isolated XYZ and gripper additions to world inputs. Report balanced accuracy, accuracy and class counts. The features available to the classifier exclude the start state to avoid revealing the displacement label. Trigger the four-run exploratory Scene screen only if Scene loses both overall ranking and correlation, loses ranking for similar-world/different-arm pairs, and adding XYZ to world features improves held-out balanced accuracy over world alone and over adding just gripper. These diagnostics assess a cue, not causation.

## Information used by each condition

Arm removal assumes that (1) the observation layout identifies the robot/world boundary and (2) goals concern objects rather than robot pose. We developed the choice using OGBench's fixed Double, Triple, Puzzle and Scene evaluation tasks. Quadruple was held out from this development. A method can avoid calling the success predicate at runtime while encoding human knowledge about what the benchmark rewards.

All rows use the full current observation. During training the pinned sampler draws observed goals from replay and computes its base reward and continuation mask from equality of the sampled indices. During evaluation the benchmark uses its success predicate to score the resulting trajectory. The predicate column below describes information used to construct learner inputs or training targets. The simulator-fields column specifies extra access beyond the ordinary published observation. [Sampler](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/utils/datasets.py#L235-L245)

| Condition | Reads during training | Reads at policy evaluation | Use of success predicate | Extra simulator fields | Task indices and human prior |
| --- | --- | --- | --- | --- | --- |
| Control | Full state and full sampled goal on every path | Full state and goal | None for input construction or reward relabeling | None | No hand-selected goal coordinates |
| Arm-drop-value | Full state and full actor goal. Zeros the first 19 goal coordinates in all value calls | Full state and full actor goal | None | None | Uses the robot/world boundary at 19 and the object-goal assumption |
| Arm-drop-both | Same value inputs and same zeroed goal for the actor | Full state and goal with the first 19 entries zeroed | None | None | Same robot/world and object-goal assumptions |
| Arm-joints-value (exploratory Scene) | Full state and actor goal. Critic goals omit joint positions and velocities (indices 0–11) and retain the end-effector and gripper (12–18) | Full state and full actor goal | None | None | Uses the published robot layout and the hypothesis that the hand location helps identify the manipulated object |
| Joints-drop-value | Full state and actor goal. All value paths omit goal entries 0–11 and keep 12 onward | Full state and full actor goal | None | None | Assumes a known robot layout and object goals. The joint/hand split was chosen after the Scene diagnosis |
| Joints-drop-both | Same value inputs and same masked actor goal | Full state and goal with entries 0–11 zeroed | None | None | Same chosen joint/hand split and object-goal assumption |
| CRL control | Full state/action for φ, full goal for ψ and the policy | Full state and goal | None | None | No selected coordinates |
| CRL arm-drop-value | Full state/action. Zero goal 0–18 on critic scoring and its in-batch negatives. Actor receives full goal | Full state and goal | None | None | Robot/world boundary and object-goal assumption |
| CRL arm-drop-both | Same critic inputs, also zero goal 0–18 for actor | Full state and masked goal | None | None | Same boundary and object-goal assumption |
| CRL joints-drop-both | Full state/action, zero goal 0–11 on the critic and actor, keep hand and world features | Full state and masked goal | None | None | Joint/hand layout chosen after the Scene diagnosis |
| Task masks (actor, value or both) | Only the specified paths get selected fields from a full-width goal. Cube XYZ, Puzzle button states, or selected Scene object states | Actor-masked variants use the same selection. Value-only uses the full actor goal | Task definition guides mask design. No predicate call in the mask | None beyond observation coordinates | Environment-specific index lists encode which state matters for success |
| OGBench oraclerep-fixed | Official oracle vector at the same replay goal index, padded to full width | Corresponding oracle goal from the environment, padded identically | Uses the benchmark's task-aware goal representation | Cube positions from simulator qpos, plus button states and slide coordinates where applicable | Official environment-specific projection exposes designated object state |
| HER-Task | Selected current and goal fields concatenated and padded, with the next-state part recomputed for bootstrapping | Same projection on current state and goal | Task knowledge selects components. No direct predicate call | None beyond the observation vector in this port | Published Double/Scene indices and explicit extrapolation of cube XYZ to Triple/Quadruple |
| Search-v2 candidates | Current/next observations, sampled goals, training-split means, spreads and one-step motion, and optional seeded noise. Some candidates change reward/mask via an approximate match | Full state and raw actor goal | Optional learned-by-search match changes the training reward. Proposal selection uses official development-task outcomes | None | The robot/world boundary, a hand-specified expression space, and adaptation to repeated Cube Double evaluations |

The raw-state checks read qpos, qvel and button-state metadata to validate the implementation. These checks do not supply inputs to the arm-removal learners. [Goal transforms](arm_shuffle.patch) · [Official oracle code](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/ogbench/relabel_utils.py#L93-L155) · [HER-Task port](her_task.patch) · [Search inputs](search_v2_agent.py)

## Why arm removal hurts on Scene

The archived GCIQL comparison on seeds 17–24 gave Scene success of 52.20% for control and 41.43% for value-only arm removal. The five task rates (control → arm removal) were 93.42 → 82.50% on open, 84.50 → 60.67% on unlock-and-lock, 77.25 → 60.33% on rearrange-medium, 5.42 → 3.25% on put-in-drawer, and 0.42 → 0.42% on rearrange-hard. These are earlier confirmation outcomes. The following measurements reuse those checkpoints.

Sixteen starts per validation episode gave 1,600 Scene starts and 4,800 Triple starts. Each model evaluated the same five future goals per start. For each subset the table reports mean metrics across eight archived checkpoints per condition. Pair counts are distinct goal pairs per checkpoint. The two restricted subsets use opposite quartiles of standardized distance between goal endpoints, stratified by environment. Long-lag goals can be reached by winding trajectories, so these metrics measure temporal ordering in the data.

| Environment | Subset | Pairs | Spearman, control → drop | Ranking %, control → drop |
| --- | --- | ---: | ---: | ---: |
| Scene | All | 14,400 | .8780 → .8480 | 92.49 → 91.16 |
| Scene | Similar world, different arm | 736 | .7839 → .7003 | 90.00 → 84.38 |
| Scene | Similar arm, different world | 639 | .8516 → .8341 | 90.69 → 88.93 |
| Triple | All | 43,200 | .8708 → .8800 | 92.19 → 93.07 |
| Triple | Similar world, different arm | 1,427 | .7827 → .8020 | 89.02 → 90.47 |
| Triple | Similar arm, different world | 1,556 | .8990 → .9111 | 97.06 → 98.32 |

**Object identity from the goal.** We trained a class-balanced multinomial logistic regression on 80% of play-data episodes and tested on the other 20% (200 Scene and 600 Triple episodes). The label is the largest normalized endpoint displacement. One unit is 4 cm for a cube, 2 cm for a slide and one state change for a button. Values below one give the stationary class. Equal maxima use dataset object order. All five classifiers share examples and labels. The goal inputs exclude the start state. Balanced accuracy is mean recall across object and stationary classes.

| Goal features | Scene balanced accuracy (%) | Triple balanced accuracy (%) |
| --- | ---: | ---: |
| World | 33.09 | 47.85 |
| Effector XYZ and gripper | 33.91 | 31.47 |
| World + gripper | 34.13 | 48.07 |
| World + effector XYZ | 37.18 | 47.92 |
| World + effector XYZ and gripper | 37.23 | 48.05 |

Both predicted temporal directions were observed. Endpoint effector location adds information about which object changes in Scene, with a smaller contribution from gripper features alone. Triple showed little additional object predictability from XYZ. These results support an effector cue on Scene. Whether that cue accounts for the policy's success loss remains open. The prespecified exploratory screen keeps goal indices 12–18 (XYZ, yaw and gripper) and removes only the 12 joint positions and velocities from value goals. [Scene temporal metrics](results/scene_value_diagnosis.csv) · [Triple temporal metrics](results/triple_value_diagnosis.csv) · [Scene classification](results/scene_object_diagnosis.csv) · [Triple classification](results/triple_object_diagnosis.csv)

**Exploratory Scene screen on development seeds 9–12.** Each rate is the mean success percentage at 800k, 900k and 1M updates, averaged within seed and then over four seeds. Full current observations and actor goals were used throughout. We reused the four archived controls. The matching full-arm-removal runs were missing at these seeds, so job 603132 ran those four references alongside the four joint-removal runs.

| Critic goal | Overall | Open | Unlock and lock | Rearrange medium | Put in drawer | Rearrange hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full goal | 51.67 | 94.67 | 84.00 | 74.67 | 4.33 | 0.67 |
| Remove all 19 arm features | 47.00 | 90.67 | 72.17 | 61.17 | 10.67 | 0.33 |
| Remove 12 joint features, keep the hand | 51.57 | 90.50 | 77.83 | 77.17 | 11.17 | 1.17 |

Keeping the seven hand features improved success over full arm removal on every seed (+4.80, +1.60, +5.07 and +6.80 pp, mean +4.57 pp). The mean difference from control was −0.10 pp. The largest task gain over full removal was on rearrange-medium (+16.00 pp). This supports the hypothesis that the retained hand features provide a useful goal cue on Scene and argues against the claim that joint positions and velocities are necessary to recover the average score here. The near-equal overall means do not establish equivalence. XYZ, yaw and gripper were retained together, so the policy-level contribution of XYZ alone and performance on unseen seeds remain open. [Per-seed comparisons](results/scene_development_screen.csv) · [New evaluations](results/scene_development_evaluations.csv) · [Archived controls](results/scene_585250.csv)

## Puzzle training invariance diagnosis

On Puzzle with GCIQL, adding an actor goal mask can change the numerical implementation of a value-network matrix multiplication. We traced this to `modules_value/value_net/Dense_0/dot_general` in the compiled joint update. The archived value-only program used cuBLAS. The archived both-path program used a Triton GEMM with tiles 128 × 64 × 32. This was the only backend choice difference among the named non-actor GEMMs we compared. The programs used identical initial parameters and minibatch bytes in the replay (hashes archived). The first update already gave value losses of 0.7389452 and 0.7389690 and critic losses of 5.8399329 and 5.8399010. Some first-step value and critic parameter differences approached 0.0006. After ten steps each historical binary reproduced its own original development smoke checkpoint **exactly** across actor, value, critic and target critic. The seed-9 replay explicitly selected archived binaries. The requested and archived cache keys are recorded. The full 1M jobs did not log the binary hash for each process, so individual historical assignments cannot be audited at that granularity. [Compiled kernel choices](results/puzzle_archived_kernels.csv) · [Binary and batch provenance](results/puzzle_archived_provenance.csv) · [First-update parameter differences](results/puzzle_archived_update.csv) · [Ten-step cross-check](results/puzzle_archived_step10.csv)

**New seed-9 repeat checks (development only).** We ran 20k updates without evaluation, twice per condition, and compared training records every 1k steps and every final parameter. Under default compilation, control and both-path identical repeats agreed exactly. The two identical value-only runs agreed on V/Q and disagreed on the actor at all 20 logs (maximum final actor parameter difference 0.14885). Freshly compiled value-only and both-path runs also agreed on V/Q throughout this short test. This contrasts with the historical binaries' first-step discrepancy. With the joint settings `--xla_gpu_deterministic_ops=true --xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, every identical-condition repeat agreed on all logged losses and final parameters. Both cross-mask pairs agreed exactly on V/Q and target Q. The combined settings were tested together. [Default repeats](results/puzzle_seed9_default.csv) · [Deterministic repeats](results/puzzle_seed9_deterministic.csv)

**Affected contrast.** The fresh GCIQL Puzzle both-minus-value-only contrast was −0.08 pp [−3.02, +2.86] on seeds 17–24. It measures two end-to-end configurations, with 0/1,600 identical paired V/Q training records. It cannot isolate a policy-input effect at fixed learned critic parameters. The earlier GCIQL Puzzle value-only versus control gain of +5.95 pp remains an observed end-to-end result. The other three GCIQL environments had 4,800/4,800 matching paired records and GCIVL had 6,400/6,400. The older task-mask comparisons on seeds 9–12 have their own recorded log checks. We reused archival evidence and trained only seed 9 for this diagnosis.

## Fresh-seed confirmation of the refined joint and hand split

The Scene diagnosis on development seeds 9–12 and archived checkpoints from seeds 17–24 motivated keeping the hand when removing arm joints. The exploratory value-only screen informed this choice. This is the first confirmation of the refined goal. Freeze all comparisons and code before submitting any jobs. Use eight previously unused seeds 33–40 on the standard state-based Cube Double, Cube Triple, Scene and Puzzle 4×4 play datasets. The same seeds pair conditions within an environment and learner. No older seed enters an endpoint.

**Conditions.** Full-goal control, `arm-drop-both` (zero 0–18 for value and actor), `joints-drop-value` (zero 0–11 on every value path) and `joints-drop-both` (also apply that mask to the actor in training and evaluation). Coordinates 0–5 are the six joint positions and 6–11 the six velocities. Coordinates 12–18 retain effector XYZ, cosine and sine of yaw, gripper opening and right-pad contact. Keep every world coordinate and the full current and next observations. For GCIQL mask V, Q, target Q and the actor loss's Q call. For GCIVL mask online and target V plus both V calls for the AWR weights. The dataset, sampler, reward relabeling, widths, hyperparameters and evaluation protocol follow the original confirmation.

**Primary method claim.** For GCIQL, compare joints-drop-both with control on Triple (P1) and on Scene (P2). For P1 the lower bound of the paired two-sided 95% t interval must strictly exceed zero. For P2 the lower bound must strictly exceed −3.0 percentage points. A tie with either boundary fails that criterion. The intersection-union claim requires both criteria at the prespecified thresholds, with no further correction. An inconclusive non-inferiority result leaves the Scene question open. The printed two-sided p-values test zero. The Scene decision uses the interval against its margin.

**Endpoint.** Train 1M updates and evaluate five tasks × 50 episodes at 100k, 800k, 900k and 1M with the pinned reset `1000000 + 100 * seed + step // 100000`. Average the last three scores within seed. Report eight paired differences in percentage points, a paired t interval (df 7), strict wins and individual task means. Keep complete-case and constant-difference rules from the earlier confirmation. Every run in a tier must exit successfully, have all four checkpoint evaluations and a nonempty 1M checkpoint. Also verify the deterministic flags and the goal routing before analysis.

**Secondary family.** Apply Holm at familywise 0.05 to 16 two-sided paired contrasts. GCIQL contributes joints-drop-both vs control on Double and Puzzle (2), joints-drop-value vs control on all four environments (4), and joints-drop-both vs arm-drop-both on Triple and Scene (2). GCIVL contributes both refined conditions vs control on all four environments (8). Report unadjusted 95% intervals. Finalize Holm once all funded tiers finish. If the budget precludes a tier, mark its contrasts unmeasured and leave their 16-family slots at p = 1 for adjustment only. Report GCIQL arm-drop-both vs control in all funded environments descriptively. Count exact 5k-step value-loss and mean-advantage pairs for GCIVL. For GCIQL check value and critic losses and restrict fixed-critic interpretation to exact agreement. Each environment contributes 1,600 log pairs. Report failures and uncertainty alongside supported effects.

**Throughput and cost gates.** Every new GPU job, including the controls, uses `XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_exclude_nondeterministic_ops=true --xla_gpu_autotune_level=0"` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Before submission, validate the raw joints, hand signals and both learners' routing on all four validation files. Smoke every learner/environment/condition for 10 updates and one rollout (development seed 9). Measure one deterministic 100k control for each learner/environment. Compare per-update elapsed time over steps 10k–95k to the median of the same window in that cell's eight archived full controls. Stop before any full submission if any cell exceeds 50% slowdown. Smoke and timing outcomes are excluded from hypothesis tests.

Tier 1 contains 64 GCIQL Triple and Scene runs, Tier 2 contains 64 GCIQL Double and Puzzle runs, and Tier 3 contains 128 GCIVL runs. Schedule in that order using timing and budget alone. Price each tier from measured update and evaluation time and reserve at least USD 20 of the personal account. Cap walltimes by environment and learner and use at most five eight-element full arrays concurrently, with every cell gated on its own smoke. New jobs use an isolated `refined-v1` work directory. [Frozen analysis](refined_report.py) · [Synthetic tests](test_refined_report.py) · [Submission and budget](refined_submit.py) · [Execution log](REFINED_STATUS.md)


### Protocol amendment before any full training

The deterministic timing gate stopped the original protocol. Across the eight learner/environment cells the measured per-update penalty was 88–94%, exceeding the prespecified 50% threshold. All work up to this decision used development seed 9. No full jobs had been submitted and no confirmatory outcomes had been generated or inspected. At the account holder's request we amended the protocol at this point.

All 1M runs, including every matched control, now use the default compilation environment of the earlier seeds 17–24 (unset XLA_FLAGS and CUBLAS_WORKSPACE_CONFIG). The P1/P2 paired tests keep their original seeds, endpoint, margins and decision rules. Default compilation need not produce bitwise-identical critics. We retain 5k-step full-run log checks as descriptive diagnostics and move the controlled bitwise comparison to separate deterministic 20k runs on development seed 9, pairing joints-drop-value and joints-drop-both for each learner and all four environments. Log each 1k updates and exclude these runs from all efficacy estimates.

Submit refined Tiers 1 and 2 to Tillicum after fresh cost checks. Reserve at least USD 20. Refined Tier 3 is reserved for a separately provisioned GPU. An unfunded tier is pending on the other platform. Keep the planned 16-test family intact and defer final Holm inference until all planned tiers are available. Every run records its platform and device model. Reject any tier with mixed platforms or GPU models, including its controls. Different tiers can run on different platforms. The CRL confirmation uses the same default compilation and resource policy, with Tillicum priority given to these two refined tiers.

**Deterministic development diagnostic.** The 20k seed-9 comparison matched jointly on both recorded value-path metrics at all 20 checkpoints for GCIVL in all four environments and GCIQL in Triple, Scene and Double. GCIQL Puzzle matched at 0/20 checkpoints, diverging by the first 1k log. Its largest metric difference was 0.25225. The controlled check therefore does not support a fixed-critic interpretation for this pair on Puzzle. The training flags and device identity were verified in both runs. These short diagnostics do not enter P1 or P2. [Per-cell counts](results/refined_v1_seed9_20k_invariance.csv)

### Refined Tier 1 results on seeds 33–40

All 64 GCIQL runs on Triple and Scene completed the four scheduled evaluations on Tillicum. With the joint features removed from both goal inputs and all seven hand features retained, Triple reached 3.97% success versus 3.05% for control. The paired gain was 0.92 percentage points (95% CI −0.20 to +2.04, 6/8 seeds improved). P1 missed its superiority criterion. On Scene the same intervention reached 45.57% versus 49.68%, a difference of −4.12 points (95% CI −9.16 to +0.93, 2/8 seeds improved). The lower bound crossed the −3-point margin, so P2 missed its non-inferiority criterion. The interval also includes zero. The joint method claim did not pass. [Primary contrasts and paired seed differences](results/refined_v1_tier1_primary.csv)

In the descriptive comparison, removing all 19 arm features from both goals reproduced the strong Triple gain, reaching 34.20% (+31.15 points, 95% CI +26.96 to +35.34, 8/8 wins). On Scene it reached 47.37% (−2.32 points, 95% CI −8.40 to +3.77). The mean Scene score with the hand retained was 1.80 points below the full-removal score. Final Holm-adjusted secondary comparisons await the remaining tiers. [Per-task rates and training checks](results/refined_v1_tier1.md) · [Per-checkpoint evaluations](results/refined_v1_tier1_evaluations.csv)

### Refined Tier 2 completion

All 13 timeout replacements completed under the original seed and condition assignments. All 64 Tier 2 runs now pass the four-evaluation, checkpoint and hardware gates. The final secondary family awaits GCIVL Tier 3. [Tier 2 results](results/refined_v1_tier2.md)

## Contrastive critic (CRL)

The pinned state-based CRL uses two bilinear critics. Each head embeds the full state and action as φ(s,a) and the goal as ψ(g), with raw score φ·ψ/√512. For each 1,024-example batch the matching indices form the positive diagonal. All 1,023 off-diagonal goals per anchor are negatives in a sigmoid binary cross-entropy. Their indices are unchanged when goals are masked. Goals that differ only on discarded coordinates become identical inputs to ψ, so the intervention changes which negatives the critic can distinguish. The actor uses DDPG+BC with coefficient 3.0 on all four datasets. Its Q term uses the smaller critic head at the policy action and divides by the stopped-gradient absolute mean Q. This configuration has no separate V or target critic. The optional AWR implementation has a V network. [Pinned CRL](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/agents/crl.py) · [Bilinear network](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/utils/networks.py#L327-L389)

Both goal samplers use probabilities (current, trajectory, random) = (0, 1, 0). Critic future offsets are geometric with discount 0.99 and clipped at the episode end. Actor future goals are sampled uniformly along the remaining trajectory using the pinned rounding rule. Use Adam at 0.0003, three 512-unit hidden layers for actor and critic, layer normalization in the critic, latent width 512, continuous actions, constant policy standard deviation, state observations and no image augmentation. Primary evaluation averages 800k, 900k and 1M within seed, five tasks × 50 rollouts per evaluation. [Sampler](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/utils/datasets.py) · [Published commands](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/hyperparameters.sh)

Published CRL success (mean ± SD, percentage points, state play) is **10 ± 2** on Cube Double, **4 ± 1** on Cube Triple, **19 ± 2** on Scene and **0 ± 0** on Puzzle 4×4. The paper rounds to whole percentages. Experimental contrasts use a freshly trained CRL control for the same environment and seed. [OGBench Table 2](https://arxiv.org/pdf/2410.20092)

### CRL preregistration before full submission

Use previously unused seeds 41–48, paired within CRL and environment. All 1M jobs use default compilation as amended. Keep the published configuration and the confirmation reset formula. Evaluate all five tasks with 50 episodes at 100k, 800k, 900k and 1M. Average the last three checkpoint means within each seed. The four conditions are control, arm-drop-value (critic goal indices 0–18 zeroed), arm-drop-both (also on actor goals), and joints-drop-both (0–11 zeroed on both). In all conditions retain the full current state and action. The actor intervention applies at training and evaluation. Each tier must use one platform, one GPU model and the same GPU profile across all runs. Refuse incomplete or heterogeneous tiers.

**C1.** On Triple compare arm-drop-both to control using a two-sided paired t test (df 7). The 95% interval must lie above zero. A control endpoint below 2% on an environment makes every comparison there uninformative about the phenomenon, regardless of the sign or significance. Still publish the estimate, interval, seed differences and corrected p-value. The floor uses the eight-seed mean full-control success before rounding. This is a generalisation test of the goal-input phenomenon under a contrastive critic.

**Secondary family.** Use Holm over seven two-sided tests, with unadjusted 95% paired intervals. Compare arm-drop-value vs control on Triple, joints-drop-both vs control on Triple and Scene, arm-drop-both vs control on Scene, Double and Puzzle, and arm-drop-both vs arm-drop-value on Triple. Finalize the family after both planned tiers. Report mean success, sample SD, per-task means and each paired seed difference. Compare learners' archived cohorts descriptively, preserving missing cells. Refined Tier 3 and CRL Tier 2 are assigned to future rental hardware.

**Diagnostics and scheduling.** Compare all training/critic metrics at every 5k update for matched value-only and both-path runs. Verify compiler and input identity before any attribution if logs differ. For development-independent inference on the final Scene and Triple checkpoints, reuse identical held-out starts, lags, pair definitions and quartile thresholds from the GCIQL diagnostic. Use the two-head mean raw bilinear logit, with the archived action at the anchor state, as the value proxy. Report control and arm-drop-value per seed and subset alongside archived GCIQL metrics. These diagnostics are descriptive.

Tier 1 covers Triple and Scene (64 runs), Tier 2 covers Double and Puzzle (64 runs). Fix both regardless of interim performance. Submit Tier 1 to Tillicum only after the two refined tiers are submitted and the measured CRL costs fit above the USD 20 reserve and refined commitments. Use independent seed-9 smoke checks and timing. The first CRL pilots use deterministic compilation per the original request. Estimate the full-run cost with the new default-compilation pilots. If capacity is insufficient, leave Tier 1 for the rental platform. [Analysis](crl_report.py) · [Tests](test_crl_report.py) · [Execution log](CRL_STATUS.md)

The [standalone GPU bundle](goal-learning-gpu.tar.gz) includes the pinned source, patches, verified data manifest and analysis commands. Use separate work and export directories for each study. A tier export requires all four scheduled evaluations and every final checkpoint on a single platform, GPU model and profile. [Portable run instructions](PORTABLE_GPU.md)

**Funding decision, December 9.** All 16 default-compilation CRL smokes passed. The default Triple and Scene pilots took 451.9 and 446.4 seconds per 100k updates and 987.4 and 712.0 seconds per 250-rollout evaluation. Forecast one 1M run as ten steady training windows plus four evaluations plus the measured one-time overhead. The 64-run CRL Tier 1 estimate is USD 18.46. After pilot settlement, personal headroom was USD 67.32. Outstanding refined work was projected at USD 29.03, leaving USD 18.29 above the USD 20 reserve. The estimated shortfall was USD 0.17. Both CRL tiers and refined Tier 3 are assigned to future rental hardware. No CRL confirmation seeds were launched on Tillicum. [Measured pilot times](results/crl_v1_timing.csv) · [Budget decision](results/crl_v1_budget.csv) · [Default smoke receipts](results/crl_v1_default_smokes.csv)

## Robot-goal dropout screen

**Development only, frozen before submission.** Test whether a single GCIQL critic trained on both full and robot-masked goals can retain the Triple gain while limiting the Scene loss. Use the pinned state-based play setup, published GCIQL settings, default compilation, seeds 9–12 and one Tillicum H200 MIG 1g.18gb slice per run. Keep current and next observations, rewards, sampling and network widths unchanged. Train for 1M updates. Evaluate five tasks with 50 episodes each at 100k, 800k, 900k and 1M using the confirmation reset formula. Average 800k, 900k and 1M within each seed, then average the four paired seeds.

**Conditions.** At each update draw independent Bernoulli masks at fixed probability 0.5 for each row of the value-goal and actor-goal tensors, using a dedicated RNG stream. A selected row has goal entries 0–18 zeroed. Reuse the masked value goal for V, target Q, next V and online Q. Use the masked actor goal for the Q call in the actor loss. In `robot-dropout-value` the actor itself always receives the full goal. In `robot-dropout-both` it uses the same actor-goal draw as its Q term during training and receives the full goal at evaluation. Both variants keep every world feature. Run both variants and deterministic `arm-drop-both` on both environments. Include exploratory `hand-drop-both` in the Triple array, zeroing only 12–18 for both paths at training and evaluation. This gives 16 Triple and 12 Scene runs before any fresh controls.

**Controls and gates.** Audit the archived full-goal controls from Triple 580921 and Scene 585250 against the current control entry, learner and flags, data, hardware, reset formula and evaluation/checkpoint schedule. If either archive differs, run new controls for both environments on the same seeds and hardware. Before full submission, validate raw fields and recording-network routing and require successful 10-update, one-rollout smokes for the conditions. Price each submission at the live personal balance, leave USD 20 and keep at most 40 MIG slices in use. Refined Tier 2 retries take precedence, followed by this screen and then CRL Tier 1 if affordable.

**Decision rule.** Express success differences in percentage points. Set D to Triple mean arm-drop-both success minus Triple mean control success on these four seeds. Score each dropout variant separately. It passes if its Triple gain is at least 0.5 × D, its Triple success is strictly greater than control on at least three of four paired seeds, and its Scene mean difference from control is at least −3.0 points. Use unrounded estimates. Publish per-seed and per-task scores and paired differences against arm-drop-both. Stop the dropout line if neither passes. A passing variant receives a written recommendation for fresh-seed confirmation, which requires separate approval.

### Robot-goal dropout development results

Seeds 9–12. Triple D = 25.67 pp. Required recovery = 12.83 pp.

| Variant | Triple gain (pp) | Triple wins | Scene gain (pp) | Pass |
|---|---:|---:|---:|---|
| robot-dropout-value | +8.40 | 4/4 | -7.17 | False |
| robot-dropout-both | +14.20 | 4/4 | -5.47 | False |

| Environment | Condition | Success % | vs. control (pp) | vs. arm-drop-both (pp) | T1 | T2 | T3 | T4 | T5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| triple | control | 3.23 | 0.00 | -25.67 | 14.33 | 1.00 | 0.83 | 0.00 | 0.00 |
| triple | arm-drop-both | 28.90 | 25.67 | 0.00 | 86.33 | 35.50 | 12.00 | 3.17 | 7.50 |
| triple | robot-dropout-value | 11.63 | 8.40 | -17.27 | 47.00 | 5.67 | 3.50 | 0.17 | 1.83 |
| triple | robot-dropout-both | 17.43 | 14.20 | -11.47 | 57.83 | 13.33 | 10.33 | 0.50 | 5.17 |
| triple | hand-drop-both | 5.13 | 1.90 | -23.77 | 22.83 | 1.17 | 1.00 | 0.00 | 0.67 |
| scene | control | 51.20 | 0.00 | 3.40 | 94.33 | 83.33 | 72.33 | 5.50 | 0.50 |
| scene | arm-drop-both | 47.80 | -3.40 | 0.00 | 90.67 | 76.33 | 66.83 | 3.83 | 1.33 |
| scene | robot-dropout-value | 44.03 | -7.17 | -3.77 | 84.17 | 66.33 | 65.33 | 2.50 | 1.83 |
| scene | robot-dropout-both | 45.73 | -5.47 | -2.07 | 87.67 | 71.00 | 61.67 | 8.00 | 0.33 |

Neither variant passed. The dropout compromise failed this development screen. Stop this line.

[Per-seed and per-task results](results/robot_screen_seeds.csv) · [Pass criteria by variant](results/robot_screen_decisions.csv) · [Checkpoint evaluations](results/robot_screen_evaluations.csv)

## Why GCIQL is most affected

### Predictions registered before checkpoint inference

The DDPG+BC term differentiates the smaller GCIQL critic head with respect to action. We predict that retaining robot goals pulls this gradient toward the goal hand on Triple. GCIVL trains its actor by advantage-weighted regression and lacks this direct action-gradient path. The pinned manipspace controller unnormalizes action 0–2 with the same positive 0.05 m scale and adds it to world-frame effector XYZ. Actions 3 and 4 control yaw and gripper. In both environments the goal and current effector position in metres is observation[12:15]/10 + (0.425, 0, 0). The cube XYZ blocks start at 19, 28 and 37 on Triple and at 19 on Scene, with the same units. Use the environment's 0.04 m inclusive cube tolerance. [Controller](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/ogbench/manipspace/envs/manipspace_env.py#L364-L385)

Use archived 1M checkpoints and seeds 17–24. For offline metrics reuse the fixed validation anchor selection (NumPy seed 9, up to 16 starts per episode, same-trajectory lags 10/50/100/200/400) for every model. The next state is the subsequent observation of that trajectory. Report means per training seed and two-sided 95% t intervals over seeds (df 7), including paired intervals for condition differences. Rows and episodes do not count as independent training seeds.

- **M1, critic gradients.** At each clipped deterministic policy action, differentiate min(Q1,Q2) w.r.t. the five action components. Report mean cosine of its first three components with (a) goal minus current effector and (b) direction to the nearest unfinished cube from the current effector. Exclude undefined cosines, including states without an unfinished cube for (b), and record coverage. Compare GCIQL control and arm-drop-value, with full actor inputs in both. Predict a larger goal-effector cosine for control on Triple (595281 vs 595282). Also evaluate both critics at the same control actor actions to isolate critic differences. Report Scene as a comparison without a separate directional criterion.
- **M2, advantage coupling.** On the same Triple transitions use the recorded action and the full or masked critic goal appropriate to each archived model. Compute GCIQL min(Q1,Q2) − V and GCIVL r + 0.99 V(next) − V(current) using the mean online V heads. The sparse reward on strictly future-index goals is −1. This TD diagnostic differs from the pinned GCIVL actor's un-discounted V(next) − V(current) weight. Per seed, regress advantage and one-step hand progress separately on an intercept and total signed cube progress, then correlate their residuals. Progress is before minus after Euclidean distance to the same future goal. Predict GCIQL control exceeds GCIQL arm-drop-value and GCIVL control. Include GCIVL arm-drop-value.
- **M3, rollouts.** Use 20 episodes for each of five official tasks per seed with reset seed 1000000 + 10000 × training seed + 100 × task ID + zero-based episode index, shared across conditions. Use deterministic evaluation actions and retain XYZ in metres for the hand, goal hand, each cube and its goal at every frame, including reset and final. Per episode report minimum and final hand distance, fraction of post-action steps within 0.05 m of the hand goal with any unfinished cube, final number of cubes at goal and reduction in summed cube distance since reset. Average equally across episodes and tasks within seed. On Triple, compare GCIQL control to arm-drop-value and arm-drop-both, and GCIVL control to arm-drop-value. Predict more near-goal-hand time and less cube progress for GCIQL control than both masked conditions, with a smaller control–value contrast for GCIVL. Report GCIQL control and arm-drop-value on Scene; cube progress captures only part of the official Scene task.

Show each estimate, uncertainty and direction even when predictions disagree across measures. Intervals covering zero leave the direction uncertain. M2 and M3 are correlational. The shared-action M1 comparison intervenes on the critic used to score identical inputs and actions, but does not identify the cause of a difference in policy success. No fitted model is updated in this mechanism study.

### M1 and M2 results on frozen checkpoints

The hand-direction analysis retained all 24,000 Triple validation state–goal pairs and all 8,000 Scene pairs. At least one unfinished cube provided a direction on 20,726 Triple and 4,674 Scene pairs. Intervals below are paired over eight training seeds.

| M1 at each policy's action | Full critic | Arm-drop-value critic | Full minus masked, 95% CI |
| --- | ---: | ---: | ---: |
| Triple, toward goal effector | 0.2732 | 0.2183 | +0.0549 [+0.0450, +0.0648] |
| Triple, toward nearest unfinished cube | 0.0983 | 0.1446 | −0.0463 [−0.0516, −0.0410] |
| Scene, toward goal effector | 0.2097 | 0.1484 | +0.0614 [+0.0516, +0.0711] |
| Scene, toward nearest unfinished cube | 0.1019 | 0.1203 | −0.0184 [−0.0318, −0.0051] |

**M1 held on Triple.** At identical control-policy actions, the hand contrast was +0.0578 [+0.0473, +0.0683] on Triple and +0.0648 [+0.0552, +0.0744] on Scene. Masking also increased alignment toward unfinished cubes in both environments. This local critic effect generalizes to Scene even though the success effect differs between environments.

**M2 was partially supported.** On Triple the partial correlations were 0.0648 (GCIQL control), 0.0534 (GCIQL arm-drop-value), 0.0452 (GCIVL control) and −0.0222 (GCIVL arm-drop-value). GCIQL control exceeded GCIVL control by +0.0197 [+0.0080, +0.0313]. The within-GCIQL comparison was +0.0114 [−0.0070, +0.0298], leaving the predicted masking effect unresolved. GCIVL's own control-minus-mask difference was +0.0674 [+0.0619, +0.0730]. A direct actor gradient and a learned association between advantage and hand progress measure distinct parts of the proposed explanation.

[Seed estimates and intervals](results/mechanism_offline_estimates.csv) · [Paired contrasts](results/mechanism_offline_contrasts.csv) · [Triple coverage](results/mechanism_triple_offline.csv) · [Scene coverage](results/mechanism_scene_offline.csv)

### M3 rollout results

All 5,600 episodes used paired reset seeds, 20 per official task and training seed. Values below are paired differences over seeds 17–24 with 95% t intervals. Distances and summed cube progress are in metres. Near-hand occupancy is a fraction of steps. Final cubes is a count. The cross-learner row subtracts the GCIVL control-minus-value contrast from the GCIQL contrast.

The largest absolute coordinate discrepancy at reset across matched conditions was 0 m for the initial geometry and 0 m for the goals.

| Environment | Paired contrast | Near hand with unfinished cube | Final cubes | Cube progress (m) | Minimum hand distance (m) | Final hand distance (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| triple | gciql control minus arm-drop-value | +0.0015 [-0.0003, +0.0033] | -0.5587 [-0.7431, -0.3744] | -0.1668 [-0.2385, -0.0951] | -0.0044 [-0.0101, +0.0013] | -0.0223 [-0.0333, -0.0112] |
| triple | gciql control minus arm-drop-both | +0.0014 [-0.0002, +0.0031] | -1.0750 [-1.1869, -0.9631] | -0.2973 [-0.3516, -0.2430] | -0.0038 [-0.0120, +0.0044] | -0.0173 [-0.0243, -0.0103] |
| triple | gcivl control minus arm-drop-value | -0.0003 [-0.0009, +0.0003] | -0.1125 [-0.1766, -0.0484] | -0.0319 [-0.0533, -0.0105] | +0.0011 [-0.0163, +0.0186] | -0.0115 [-0.0252, +0.0022] |
| scene | gciql control minus arm-drop-value | +0.0002 [-0.0009, +0.0014] | +0.0650 [+0.0455, +0.0845] | +0.0150 [-0.0058, +0.0358] | -0.0017 [-0.0067, +0.0033] | -0.0082 [-0.0137, -0.0027] |
| triple | gciql minus gcivl control-minus-value contrasts | +0.0018 [-0.0002, +0.0039] | -0.4462 [-0.6556, -0.2369] | -0.1349 [-0.2140, -0.0558] | -0.0055 [-0.0216, +0.0107] | -0.0108 [-0.0258, +0.0043] |

**M3 predictions on Triple.** Each direction is assessed separately using its paired interval.

- gciql control minus arm-drop-value. Near-goal-hand occupancy: inconclusive. Final cube count: supported. Summed cube progress: supported.
- gciql control minus arm-drop-both. Near-goal-hand occupancy: inconclusive. Final cube count: supported. Summed cube progress: supported.
- gciql minus gcivl control-minus-value contrasts. Near-goal-hand occupancy: inconclusive. Final cube count: supported. Summed cube progress: supported.

On Triple, near-goal-hand occupancy did not support the attraction prediction, and the performance gap appeared as reduced cube progress, with GCIQL control moving the cubes a summed 29.7 cm less toward their goals and placing 1.075 fewer cubes per episode than arm-drop-both.

Scene cube metrics measure only one part of its task. Rollout associations alone do not identify the training mechanism. [Condition means and seed intervals](results/mechanism_m3_estimates.csv) · [Task-level metrics](results/mechanism_m3_tasks.csv) · [Episode-level metrics](results/mechanism_m3_episodes.csv) · [Trace checksums](results/mechanism_m3_manifest.csv)

### CRL amendment before any full run

No CRL full results or full submissions exist at amendment. The GCIQL refined joint-only hypothesis failed, and removing joint coordinates retains explicit effector and gripper pose information. Remove joints-drop-both and its two comparisons to control on Triple and Scene. Both tiers now have three conditions (control, arm-drop-value and arm-drop-both), eight paired seeds and 48 runs each. C1, its 2% floor, the endpoint and per-task evaluation remain as preregistered. Keep five secondary contrasts: Triple value minus control, Scene/Double/Puzzle both minus control, and Triple both minus value. Apply Holm jointly to the five. For Tier 1 report conservative interim adjusted values by assigning the two unobserved tests p=1 for adjustment only; leave their actual estimates and p-values missing. Final family inference awaits Tier 2. The USD 5 reserve applies solely to this authorized round. The earlier four-condition budget and portable archive describe the pre-amendment design.

## Controllable versus uncontrollable goal distractors

### Design and predictions registered before submission

The held-out self-motion rule returned `not_supported`, including failures on single-cube data and Scene. We treat the robot/world split as embodiment knowledge. This development study tests whether adding an easily controlled goal feature can impair performance even after arm goals are removed.

Use GCIQL Cube Triple, paired development seeds 9–12, the pinned play data, published settings, default compilation and Tillicum H200 MIG 1g.18gb. Both conditions have 49 inputs. Append three coordinates to every current observation, next observation and goal. Retain the full current state. Zero goal entries 0–18 throughout the actor and value pathways, including target Q, the actor-loss Q call, and evaluation. The three new goal coordinates remain visible. Retain index-based relabeling, rewards, masks, optimizer and sampler. Train for 1M updates. Evaluate all five tasks for 50 episodes at 100k, 800k, 900k and 1M using the existing confirmation reset formula. Average the last three within seed.

Each real episode starts with raw z=0. The recurrence is z(t+1)=0.95 z(t)+u(t), using the first three normalized action coordinates. Controllable uses the episode's own action. Uncontrollable uses another episode's sequence at the same within-episode time. Use separate fixed random streams for the training and validation permutations (NumPy SeedSequence with root 20261210 and split IDs 0 and 1). Within equal-length groups, randomly permute episode IDs and pair each with the next ID on the resulting cycle. For singleton lengths, cycle the leftovers; if only one remains, insert it into another cycle. Wrap a donor's usable actions if needed. Padding/terminal dummy actions never drive z. A permutation of complete equal-length traces preserves marginal and temporal statistics exactly; with wrapping, test the match empirically. Divide each dimension by its population standard deviation over all controllable training observation frames, including the zero reset and final frame. No centering; both conditions and evaluation use these same three constants.

At evaluation reset z to zero. Update from the executed action or an independent training donor episode. Draw each full goal-z vector from the empirical joint distribution of controllable training frames and hold it fixed until reset. Index dedicated random streams by the existing evaluation reset seed, official task ID and episode counter; separate the donor and goal streams. Verify identical paired goal draws without consuming sampler, policy or simulator RNG.

**Pre-training checks.** On within-episode validation transitions, compute partial R² per z dimension by adding the recipient's own three action coordinates to a linear model with intercept and z(t). Compare residual sums of squares. Require each controllable R² ≥ 0.99 and each uncontrollable R² ≤ 0.05. Report per-axis within-episode lag-1 and lag-50 Pearson autocorrelations for both conditions; require absolute paired differences ≤ 0.01. Verify the training-range bounds and exact pairing of all 4,000 evaluation goal vectors per condition across the scheduled seeds, tasks, episodes and checkpoints. Report wrap counts, standardization constants, and validation marginal differences. An invalid manipulation prevents training and yields no performance verdict. These fixed tolerances are engineering checks.

**Primary reading.** D is controllable minus uncontrollable success in percentage points, calculated from unrounded episode counts. Supported if D ≤ −5 pp, not supported if D ≥ −2 pp, otherwise inconclusive. Report both means, seed and task rates, all four paired differences, and a two-sided paired 95% t interval (df 3). Compare uncontrollable descriptively with the separately trained width-46 arm-drop-both reference (28.90%).

**Checkpoint mechanism.** At 1M use the fixed M1 validation anchors (up to 16 per episode, seed 9 and lags 10/50/100/200/400). At each policy's clipped mode action, hold the action fixed and differentiate the smaller online Q head with respect to its masked goal. For each seed calculate mean Euclidean gradient norm on z (46–48) divided by mean norm on the nine cube XYZ inputs (19–21, 28–30, 37–39). Report both norms, ratios and their paired difference. Prediction: the ratio is larger for controllable. A positive paired interval supports the direction, a negative interval opposes it and an interval spanning zero is inconclusive. The ratio is in network-input units. For controllable, also report the mean cosine of the translation action gradient with the raw action direction needed to move z to the target in one step, scale × (goal_z − 0.95 current_z), excluding zero-norm vectors and reporting coverage.

### Interpretation amendment before any distractor submission (December 11)

M3 motivates testing whether irrelevant goal inputs dilute the critic’s action gradient toward object progress. Use the unrounded four-seed mean success percentages for the two width-49 conditions. If controllable scores below uncontrollable and uncontrollable is within 5 percentage points of 28.90% (23.90% through 33.90%, inclusive), the pattern favours attraction by controllable features. If both conditions score strictly below 23.90%, the pattern favours dilution. Other outcomes leave these accounts unresolved. This reading is secondary and descriptive because the 28.90% arm-drop-both reference used a separate array and width-46 inputs. The primary contrast uses its original registered thresholds.

At 1M, place the controllable and uncontrollable z-to-cube gradient-norm ratios side by side for each seed and for their four-seed means. Describe whether the uncontrollable gradient is near zero relative to the cube gradient using its magnitude across seeds. A ratio of one denotes equal gradient norms. Report this descriptive assessment alongside the registered paired ratio contrast.

Run only after the earlier CRL, M3, goal-hand and current-state-goal work is reported or has received its registered budget disposition. Check the live ledger, unsettled charges, queued liabilities and wall costs for the complete study before reserving compute. Preserve USD 5. If the study does not fit, archive the portable configuration without renting hardware. These four development seeds do not provide independent confirmation for a paper claim.

### Distractor study outcomes

The validate stage did not fit the USD 5 reserve. Live USD 7.28, unsettled-charge cap USD 7.28, other queued wall costs USD 0.00, remaining study allowance USD 4.00, projected remainder USD 3.28. No additional Slurm allocation was requested. The portable run is ready. The primary and gradient predictions remain untested.

### CRL temporal ordering

The two-head mean raw contrastive score was evaluated on the archived actions at identical held-out starts. The table gives the eight-seed means over all eligible pairs. The complete tables include restricted pair sets, coverage and ties.

| Environment | Condition | GCIQL rank accuracy | CRL rank accuracy | GCIQL Spearman | CRL Spearman |
| --- | --- | ---: | ---: | ---: | ---: |
| triple | control | 0.922 | 0.936 | 0.871 | 0.815 |
| triple | arm-drop-value | 0.931 | 0.929 | 0.880 | 0.796 |
| scene | control | 0.925 | 0.903 | 0.878 | 0.780 |
| scene | arm-drop-value | 0.912 | 0.885 | 0.848 | 0.731 |

[Triple subsets](results/crl_v1_triple_ordering_comparison.csv) · [Scene subsets](results/crl_v1_scene_ordering_comparison.csv)

### Amended CRL Tier 1 results

| Learner | Environment | Treatment − reference | Mean pp [95% CI] | Wins | Two-sided p vs zero | Holm p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| crl | triple | arm-drop-both − control | +0.10 [-0.91, +1.11] | 3/8 | 0.8211 | — |

C1 is inconclusive.

Interim Holm across five planned tests, with missing tests assigned p=1 only for adjustment.

| Learner | Environment | Treatment − reference | Mean pp [95% CI] | Wins | Two-sided p vs zero | Holm p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| crl | triple | arm-drop-value − control | +0.75 [-0.69, +2.19] | 4/8 | 0.25707 | 1 |
| crl | scene | arm-drop-both − control | -3.27 [-5.04, -1.49] | 0/8 | 0.0033528 | 0.016764 |
| crl | triple | arm-drop-both − arm-drop-value | -0.65 [-2.26, +0.96] | 3/8 | 0.37102 | 1 |

| Environment | Condition | Overall % (SD) | T1 | T2 | T3 | T4 | T5 | Control floor |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| triple | control | 5.73 (1.08) | 26.33 | 1.00 | 1.08 | 0.00 | 0.25 | above floor |
| triple | arm-drop-value | 6.48 (2.03) | 27.50 | 1.83 | 2.58 | 0.00 | 0.50 | above floor |
| triple | arm-drop-both | 5.83 (0.75) | 25.00 | 1.67 | 2.00 | 0.08 | 0.42 | above floor |
| scene | control | 19.33 (2.09) | 46.83 | 15.67 | 30.33 | 3.42 | 0.42 | above floor |
| scene | arm-drop-value | 17.30 (1.45) | 46.00 | 9.50 | 25.67 | 4.75 | 0.58 | above floor |
| scene | arm-drop-both | 16.07 (1.03) | 43.17 | 12.17 | 20.67 | 3.75 | 0.58 | above floor |

triple: 1600/1600 exact critic-log pairs.

scene: 1600/1600 exact critic-log pairs.

| Environment | Condition | GCIQL (17–24) | GCIVL (17–24) | CRL (41–48) |
| --- | --- | ---: | ---: | ---: |
| triple | control | 3.15 | 0.75 | 5.73 |
| triple | arm-drop-value | 21.20 | 5.32 | 6.48 |
| triple | arm-drop-both | 33.97 | 6.22 | 5.83 |
| scene | control | 52.20 | 40.87 | 19.33 |
| scene | arm-drop-value | 41.43 | 44.93 | 17.30 |
| scene | arm-drop-both | 45.37 | 43.23 | 16.07 |

Entries are endpoint success percentages. Differences between learner cohorts are descriptive.

[Seed differences for C1](results/crl_v1_tier1_primary.csv) · [Secondary family](results/crl_v1_tier1_secondary.csv) · [Checkpoint evaluations](results/crl_v1_tier1_evaluations.csv) · [Paired critic records](results/crl_v1_tier1_invariance.csv)

## Goal-hand relevance and the current-state goal

### Predictions registered before new measurements

**A1.** Scene will have a higher probability than Triple that the goal hand lies within 10 cm of an endpoint-changed object. Use all validation pairs as the denominator. Pairs with zero changed objects contribute zero to proximity indicators and have undefined nearest distance. Also report the change-conditional probability. **A2.** On Triple, the hand will be closer to the last-changed cube than to the first-changed cube. Report first minus last in metres with a paired episode-bootstrap interval, and express its magnitude relative to the existing 4 cm cube tolerance. A positive interval supports the direction; describe whether the estimate reaches one tolerance as the practical meaning of “much closer.” **A3.** Compare descending observed GCIQL both-path gains (Triple, Puzzle, Double, Scene) with ascending 10 cm proximity and, separately, descending mean number changed. Report both rankings and their rank correlations. Treat an exact match on both as a match, on one as partial, and on neither as a mismatch. This is descriptive across four environments.

Use the pinned state-based validation trajectories for Cube Double, Cube Triple, Scene and Puzzle 4×4. Reuse M1's NumPy seed-9 anchor selection at up to 16 starts per episode, with the same 400-step availability restriction. Score lags 50, 100, 200 and 400. Convert hand and cube coordinates to world metres. Use MuJoCo button-top and moving handle sites for diagnostic geometry only, evaluated at the goal articulation. An endpoint change means cube XYZ displacement strictly over 0.04 m, a changed binary button state, or drawer/window displacement strictly over 0.02 m. Count each changed button separately, including simultaneous puzzle flips. For endpoint-changed objects, first change is the earliest exit from the start tolerance and last change is the latest final entry into the endpoint tolerance, measured on every intervening frame. Average distances across simultaneous extrema. A rehandled object may be both first and last. Report ties, coverage and same-object extrema.

Report nearest distance, indicators within 5 and 10 cm, object count, first and last distances and their paired difference. Use 5,000 percentile bootstrap draws over whole episodes (NumPy seed 20261210), retaining all starts and lags within the sampled episode. Use independent episode draws between environments for the Scene-minus-Triple contrast. For official tasks use the five unmodified tasks per environment and 20 matched M3 reset indices per task (the seed-17 reset block). Report task-specific and equally weighted environment results with reset-episode bootstraps stratified by task. Official resets supply endpoints only; first/last order is unobserved. Report the fixed five-task scope. The official-goal analysis does not select masks, thresholds or training settings.

**B.** Removing GCIQL's explicit current-index goal branch may improve the full-state learner and reduce the benefit of arm masking. CRL motivates the question but differs in several respects. On Triple run control-nocur and arm-drop-both-nocur together on development seeds 9–12. Set only value current probability from 0.2 to 0 and trajectory probability from 0.5 to 0.7; keep random probability 0.3, actor goal sampling, reward and mask rules, GCIQL, default compilation, and full current observations. Exact index matches can still occur through other sampling branches. Train 1M updates on the same Tillicum H200 MIG 1g.18gb profile; use the confirmation reset formula, five tasks × 50 episodes at 100k, 800k, 900k and 1M, and average the last three evaluations per seed. Compare against dropout-array 611396 control and arm-drop-both after matching the code, flags, data, evaluation and hardware. Include both current-enabled references in the same array if the audit fails. A portable run on different hardware must include its own references.

Use unrounded four-seed means: G_orig = original both minus original control, G_nocur = nocur both minus nocur control. **Supported** requires G_nocur ≤ 0.5 G_orig and nocur control minus original control ≥ 5.0 pp. **Not supported** if G_nocur ≥ 0.8 G_orig. Otherwise **partial**. Report all four conditions, per-seed and per-task rates, and the decision. This development evidence requires fresh-seed confirmation before a paper claim. No confirmation is part of this round.

### Goal-hand relevance results

- validation Scene minus Triple 10 cm proximity: -17.16 pp [-19.08, -15.26]. Direction: opposite.
- Triple first minus last distance: 12.81 cm [12.27, 13.33]. A2 direction supported; estimate reaches the 4 cm cube tolerance.
- validation within_10cm ranking: scene, puzzle-4x4, cube-triple, cube-double (rank correlation -0.40).
- validation objects ranking: puzzle-4x4, scene, cube-triple, cube-double (rank correlation 0.00).
- validation A3: neither ranking matched.
- official Scene minus Triple 10 cm proximity: +3.00 pp [+0.00, +7.00]. Direction: inconclusive.
- official within_10cm ranking: cube-triple, cube-double, scene, puzzle-4x4 (rank correlation 0.21).
- official objects ranking: puzzle-4x4, cube-triple, scene, cube-double (rank correlation 0.60).
- official A3: neither ranking matched.

| Source | Environment | Changed objects | Hand within 5 cm | Hand within 10 cm | Nearest changed object (cm) | First / last (cm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| validation | cube-double | 1.39 [1.36, 1.41] | 59.94 [58.73, 61.12] | 66.88 [65.64, 68.14] | 7.55 [7.22, 7.89] | 18.68 [17.75, 19.66] / 7.14 [6.68, 7.62] |
| validation | cube-triple | 1.62 [1.59, 1.64] | 57.22 [56.48, 57.94] | 64.53 [63.85, 65.20] | 8.05 [7.88, 8.21] | 20.41 [19.89, 20.94] / 7.60 [7.34, 7.87] |
| validation | scene | 1.91 [1.84, 1.97] | 38.11 [36.22, 40.06] | 47.38 [45.58, 49.20] | 12.04 [11.51, 12.58] | 23.03 [22.15, 23.86] / 13.45 [12.83, 14.09] |
| validation | puzzle-4x4 | 6.79 [6.70, 6.88] | 19.42 [18.50, 20.34] | 59.50 [58.20, 60.83] | 9.01 [8.88, 9.15] | 19.89 [19.65, 20.14] / 15.03 [14.82, 15.24] |
| official | cube-double | 1.80 [1.80, 1.80] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 31.29 [30.01, 32.61] | unobserved |
| official | cube-triple | 2.60 [2.60, 2.60] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 29.87 [28.56, 31.23] | unobserved |
| official | scene | 2.40 [2.40, 2.40] | 0.00 [0.00, 0.00] | 3.00 [0.00, 7.00] | 23.91 [22.48, 25.28] | unobserved |
| official | puzzle-4x4 | 8.60 [8.60, 8.60] | 3.00 [0.00, 7.00] | 31.00 [23.00, 40.00] | 12.24 [11.53, 12.92] | unobserved |

Proximity columns are percentages of all pairs. Distances condition on a changed object; temporal order requires at least two. Official endpoints do not identify order. Intervals resample episodes. The four-environment ranking is descriptive. The summary includes individual official tasks, change-conditional fractions, simultaneous extrema, and eligible denominators.

[Summary and per-task intervals](results/goal_hand_summary.csv) · [Per-pair measurements](results/goal_hand_pairs.csv.gz)

### Current-state goal screen results

| Condition | Overall % | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 3.23 | 14.33 | 1.00 | 0.83 | 0.00 | 0.00 |
| arm-drop-both | 28.90 | 86.33 | 35.50 | 12.00 | 3.17 | 7.50 |
| control-nocur | 0.97 | 4.83 | 0.00 | 0.00 | 0.00 | 0.00 |
| arm-drop-both-nocur | 5.20 | 25.33 | 0.50 | 0.17 | 0.00 | 0.00 |

The prespecified reading is **partial**. The original masking gain was +25.67 pp and the gain without current-goal sampling was +4.23 pp. Full-goal control changed by -2.27 pp. The decision uses integer rollout counts before rounding. Development seeds 9–12 require independent confirmation before a paper claim.

[Per-seed and per-task rates](results/nocur_seed_tasks.csv) · [Decision](results/nocur_decision.csv)

**Correction to the interpretation (December 11).** The pinned sampler marks a value sample as successful only when its goal index equals its current index. Future goals advance by at least one transition except at a trajectory’s final index, and a random goal can match by chance. On the Cube Triple training split, 100 batches of 1,024 samples per setting contained 20,552 successes under the original mixture (20.0703%) and 75 under nocur (0.0732%). Successful index matches supply the zero reward in this sparse 0/−1 task. Removing current-state goals therefore also removed almost all successful reward signals. The registered “partial” reading above cannot be interpreted as evidence about the proposed robot-pose shortcut. The confound was a design error in the experimental prompt. The runs implemented the specified sampler settings. [Sampler audit](results/current_goal_frequency.csv)

## Test-time goal-robot replacement

### Design and predictions registered before rollouts

In Phase A, the goal hand was within 10 cm of a changed object on 64.53% of Cube Triple validation pairs sampled along play trajectories. Across official task resets this fraction was 0%, and the mean distance to the nearest changed object was 29.87 cm. A full-goal actor may have learned a hand-position cue during training that is misleading in the official tasks.

Restore the M3 GCIQL 1M checkpoints for Triple control (primary) and Scene control (secondary), seeds 17–24. Evaluate each frozen actor deterministically for 50 episodes on each of the five official tasks. Within each environment, seed and task, evaluate all conditions in the same job using the M3 paired reset, including its seeded settling actions. Episode seeds are 1,000,000 + 10,000 × training seed + 100 × task ID + episode (0–49). Success is the simulator’s official end-of-episode success. Report equal-weighted task means within seed. E0 at 1M is the paired reference.

- **E0, official.** Pass the official goal to the actor unchanged.
- **E1, current robot.** Before every action, copy entries 0–18 from the current observation into the actor’s goal. This requires only the robot/world boundary.
- **E2, placed hand (Triple only).** At reset find the changed cube with the largest Euclidean start-to-goal displacement (changed means over 4 cm, lowest cube index breaks an exact tie). Select the Cube Triple training frame with the nearest hand to that cube’s official goal XYZ among frames strictly above the median training gripper-opening feature (entry 17). Break exact distance ties by lowest training frame index. Hold its entire 19-entry robot block fixed as the actor’s goal robot block. Record the frame index, chosen cube and selected Euclidean distance in metres. This diagnostic supplies task information.

Keep current observations, world-goal entries, weights, simulator goals, success criteria and dynamics fixed. Measure final cube count, summed cube progress and minimum/final hand distance with respect to the original official goal using the M3 geometry. From E0 resets report, by task, the distance between the initial and official goal hand in metres and the root-mean-square difference of the six joint angles (entries 0–5, radians). This describes proximity to the episode’s reset configuration. For Triple arm-drop-both seed 17, independently replay E0 and E1 on episode zero of each task through the archived masked actor. Compare actions at every step and episode lengths exactly. Publish mismatches and halt the screen if any occur.

The primary difference is Triple E1 minus E0 in success percentage points, paired across the eight training seeds with a two-sided 95% t interval (df 7). Supported requires an unrounded mean of at least +10 pp and a strictly positive lower bound. A mean of at most +2 pp is not supported. Other values are inconclusive. A null E1 leaves the distribution-shift account open because matching the current robot state may itself be off-distribution for the actor. E2 minus E0, E1 relative to the trained arm-drop-both reference of 33.97% (800k/900k/1M average), and Scene E1 minus E0 are descriptive. There is no directional prediction for Scene.

M3 used at most 212 s per 100 episodes for the eight Triple control checkpoints and 154 s for Scene control. Allow 8 minutes for the invariance gate and training-frame index preparation. A seed/task element pairs its 50 episodes per condition. Allow 1.5 times the longest applicable measured rate plus 90 s for setup per element, rounded up to minutes. Using the largest applicable limit across a single array gives 10 minutes per element with E2 or 7 minutes without E2. At USD 0.1287 per slice-hour, the full 80-element array and gate cost at most USD 1.73. Recheck live and unsettled liabilities before submission, preserving USD 5. Drop Scene first and then E2 if necessary. Triple E0/E1 and the invariance gate are mandatory. An unaffordable primary goes into the rental bundle.

### Frozen-checkpoint results

**Primary Triple reading: not supported.** Across eight paired seeds, E1 minus E0 was +1.60 pp (95% t interval [+0.74, +2.46]). The rule was applied before rounding.

All 10,000 episodes from full-goal control checkpoints completed. The masked-actor gate compared 3,523 aligned actions across five paired episodes and found zero mismatches.

| Environment | Actor goal | Success % | Final cubes | Summed cube progress, m | Minimum hand distance, m | Final hand distance, m |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| triple | E0 | 2.55 | 0.4715 | 0.0822 | 0.1103 | 0.3148 |
| triple | E1 | 4.15 | 0.5095 | 0.0901 | 0.1146 | 0.3371 |
| triple | E2 | 9.85 | 0.5555 | 0.0894 | 0.1192 | 0.3338 |
| scene | E0 | 50.30 | 0.5590 | 0.1203 | 0.0781 | 0.2782 |
| scene | E1 | 50.05 | 0.5510 | 0.1211 | 0.0785 | 0.2815 |

| Descriptive contrast | Difference, pp | Paired 95% interval, pp |
| --- | ---: | --- |
| triple E2 − E0 | +7.30 | [+5.24, +9.36] |
| scene E1 − E0 | -0.25 | [-2.73, +2.23] |

Triple E1 differs by -29.82 pp from the separately trained arm-drop-both reference (33.97%, averaged over 800k, 900k and 1M). E2 supplies the intended cube location. Scene has no registered direction. A null E1 would leave the cue-shift account open because the replacement itself may be atypical for the actor.

**Triple success by seed (%)**

| Seed | E0 | E1 | E2 |
| --- | ---: | ---: | ---: |
| 17 | 2.40 | 5.20 | 11.60 |
| 18 | 2.40 | 4.40 | 8.80 |
| 19 | 4.40 | 7.20 | 13.20 |
| 20 | 2.40 | 4.00 | 8.00 |
| 21 | 0.80 | 2.00 | 6.40 |
| 22 | 3.60 | 4.00 | 6.80 |
| 23 | 1.20 | 1.20 | 11.60 |
| 24 | 3.20 | 5.20 | 12.40 |

**Triple success by task (%)**

| Task | E0 | E1 | E2 |
| --- | ---: | ---: | ---: |
| 1 | 11.25 | 20.50 | 49.00 |
| 2 | 0.75 | 0.25 | 0.00 |
| 3 | 0.50 | 0.00 | 0.00 |
| 4 | 0.00 | 0.00 | 0.00 |
| 5 | 0.25 | 0.00 | 0.25 |

**Scene success by seed (%)**

| Seed | E0 | E1 |
| --- | ---: | ---: |
| 17 | 50.00 | 55.20 |
| 18 | 45.20 | 43.20 |
| 19 | 48.40 | 45.20 |
| 20 | 55.20 | 53.60 |
| 21 | 49.60 | 52.00 |
| 22 | 54.80 | 54.00 |
| 23 | 49.60 | 46.40 |
| 24 | 49.60 | 50.80 |

**Scene success by task (%)**

| Task | E0 | E1 |
| --- | ---: | ---: |
| 1 | 94.25 | 92.75 |
| 2 | 80.50 | 81.00 |
| 3 | 72.50 | 68.75 |
| 4 | 4.00 | 6.75 |
| 5 | 0.25 | 1.00 |

**Official goal versus reset and E2 frame selection**

| Environment | Task | Mean hand distance, m | Mean joint RMS, rad | E2 mean selected distance, m |
| --- | ---: | ---: | ---: | ---: |
| triple | 1 | 0.2922 | 0.9659 | 0.00084 |
| triple | 2 | 0.2707 | 0.9524 | 0.00119 |
| triple | 3 | 0.2701 | 0.9465 | 0.00119 |
| triple | 4 | 0.2811 | 1.0263 | 0.00084 |
| triple | 5 | 0.2860 | 0.9191 | 0.00232 |
| scene | 1 | 0.2157 | 0.9853 | — |
| scene | 2 | 0.2205 | 0.9537 | — |
| scene | 3 | 0.2153 | 0.9055 | — |
| scene | 4 | 0.2188 | 0.9680 | — |
| scene | 5 | 0.2173 | 0.9313 | — |

[Paired contrasts](results/robot_eval_contrasts.csv) · [Seed metrics](results/robot_eval_seeds.csv) · [Task metrics](results/robot_eval_tasks.csv) · [Reset and selected distances](results/robot_eval_distances.csv) · [All episodes and E2 frames](results/robot_eval_episodes.csv.gz) · [Action invariance](results/robot_eval_invariance.csv)

The Triple improvement was concentrated in the single-cube pick-and-place task (task 1). On that task, E0 succeeded on 11.25% of episodes, E1 on 20.50%, and E2 on 49.00%. None of the other four task means improved with E2. This pattern is consistent with the actor using the supplied location cue for a single placement. The small E1 gain cannot account for the gain from masking during training. The official goal hand and reset hand were separated by 27.0–29.2 cm on Triple and 21.5–22.1 cm on Scene across task means. The official goals therefore did not simply copy the reset hand position. This comparison alone does not identify a fixed home pose.

Independent aggregation of the 10,000 episode records reproduced all three paired contrasts. The 1,600 E0 episodes that overlap M3 exactly reproduced its episode lengths, final cube counts and recorded cube-progress and hand-distance metrics.

## Actor sensitivity to goal coordinates

### Design and predictions registered before computing results

The shortcut account predicts that an actor trained on the full goal can rely on goal-hand position as a cue to the last cube placement and under-learn the cube coordinates. Phase A found a changed object within 10 cm of the goal hand on 64.53% of the sampled Triple validation play pairs. Replacing goal robot coordinates with current coordinates at test time added 1.60 pp, whereas arm-drop-both reached 33.97% under the previously reported multi-checkpoint endpoint. These observations motivate a diagnostic of the learned policy at fixed states.

Restore the archived GCIQL Cube Triple 1M actors for control, arm-drop-value and arm-drop-both, paired by training seeds 17–24. The primary input set uses the fixed M1 validation starts (RNG seed 9, up to 16 starts per episode) and lags 10, 50, 100, 200 and 400. The secondary set contains 20 official resets for each of the five tasks, using the M3 settling procedure and reset seed 1,000,000 + 10,000 × 17 + 100 × task ID + episode (0–19) for every checkpoint. Retain pairs with at least one cube whose start-to-goal XYZ displacement is strictly greater than 4 cm. Report retained and total counts, including by lag or official task. Evaluate the clipped deterministic mode action on all five action dimensions. Control and arm-drop-value actors receive full goals. Arm-drop-both zeroes entries 0–18 after every goal perturbation.

At each retained pair, compare each perturbed action to the same checkpoint's action on that unperturbed pair. The pinned state encoder in `ogbench/manipspace/envs/cube_env.py` uses (world XYZ − [0.425, 0, 0]) × 10 for both effector and cube positions. A 5 cm shift therefore has length 0.5 in each feature group's encoded XY plane. For the cube shift, uniformly select one changed cube and add a length-5-cm XY vector with a uniform angle. For the hand shift, independently draw a uniform angle and shift hand entries 12–13 by the same physical length. Preserve Z and all other goal entries in both cases. For the reference perturbation replace the entire goal with a uniformly sampled full future goal from the M1 validation goal pool before the change filter. Sample with replacement across anchors and redraw any reference identical to the original full goal. Generate the perturbation schedule before loading any checkpoint. Use NumPy SeedSequence keys (20261211, set ID, stream ID), with set IDs 0/1 for validation/official and stream IDs 0/1/2 for cube, hand and reference. Use the cube stream for both the cube selection and the angle. Every actor sees identical perturbations on a given set.

For each checkpoint calculate D as the arithmetic mean over retained pairs of the Euclidean norm of the five-dimensional action change. For cube and hand also average the cosine of the XY translation-action change (action dimensions 0 and 1) with the XY shift direction. Exclude only zero-XY-change pairs from the cosine and report its denominator. Verify elementwise equality of all five actions before and after hand perturbation for arm-drop-both. Its hand cosine has no defined observations.

For each input set report per-seed values and paired two-sided 95% t intervals (eight log ratios, df 7). For P1 use log(D_cube_control / D_cube_arm-drop-both). An interval wholly below zero supports P1, wholly above zero is opposite, and an interval containing zero is inconclusive. Repeat after normalising D_cube by its own checkpoint's D_reference. If the readings disagree, P1 is unresolved and both are reported. P2 uses log(D_hand_control / D_cube_control) and is supported only if its interval is wholly above zero. Report zero denominators or undefined logs explicitly without an epsilon. Only the validation set determines the registered interpretation. All official-set results, comparisons involving arm-drop-value, and cosine measurements are descriptive.

Joint support for P1 and P2 favours the shortcut account. P1 alone supports under-learning of cube goals while leaving the proposed hand substitution unestablished. Neither prediction supported, or an opposite P1, counts against the account. A P2-only result establishes hand dominance in the full-goal actor without demonstrating under-learning relative to arm-drop-both. Disagreement on P1 robustness leaves the joint reading unresolved. The analysis describes archived actors and cannot establish a causal effect of a cue on learning.

### Archived-checkpoint results

**Primary validation reading.** Raw P1 was opposite, reference-normalised P1 was inconclusive, and P2 was opposite. P1 is unresolved. The primary and reference-normalised readings did not jointly establish a direction.

Ratios below are geometric means of eight seed-paired ratios. Intervals are two-sided 95% t intervals in natural-log units. Every official-set comparison is descriptive. Its direction labels apply the validation rule for reference.

| Set | Log contrast | Mean | 95% interval | Geometric ratio | Direction |
| --- | --- | ---: | --- | ---: | --- |
| validation | P1 | 0.0639 | [0.0382, 0.0896] | 1.0660 | opposite |
| validation | P1_normalized | 0.0076 | [-0.0243, 0.0395] | 1.0076 | inconclusive |
| validation | P2 | -0.3650 | [-0.3836, -0.3464] | 0.6942 | opposite |
| validation | value_over_control | 0.0356 | [-0.0027, 0.0739] | 1.0362 | descriptive |
| validation | value_over_both | 0.0995 | [0.0681, 0.1309] | 1.1046 | descriptive |
| official | P1 | 0.1418 | [-0.0557, 0.3394] | 1.1524 | inconclusive |
| official | P1_normalized | -0.2968 | [-0.4429, -0.1507] | 0.7432 | supported |
| official | P2 | -0.1438 | [-0.2261, -0.0615] | 0.8661 | opposite |
| official | value_over_control | -0.0197 | [-0.1871, 0.1477] | 0.9805 | descriptive |
| official | value_over_both | 0.1221 | [-0.0460, 0.2903] | 1.1299 | descriptive |

P1 compares cube sensitivity in control to arm-drop-both. P1_normalized first divides each cube sensitivity by its own full-goal replacement sensitivity. P2 compares hand to cube within control. The two value-only contrasts use cube sensitivity.

| Input set | Actor condition | Mean D cube | Mean D hand | Mean D reference | Cube XY cosine | Hand XY cosine |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| validation | control | 0.0374 | 0.0260 | 0.0980 | 0.0021 | 0.2436 |
| validation | arm-drop-value | 0.0388 | 0.0077 | 0.0995 | 0.1145 | 0.1355 |
| validation | arm-drop-both | 0.0351 | 0.0000 | 0.0927 | 0.1434 | undefined |
| official | control | 0.0126 | 0.0109 | 0.1755 | -0.1680 | 0.1936 |
| official | arm-drop-value | 0.0124 | 0.0075 | 0.1558 | -0.1464 | 0.1300 |
| official | arm-drop-both | 0.0111 | 0.0000 | 0.1133 | -0.1613 | undefined |

The means in this table weight checkpoints equally. A positive cosine indicates that the translation response points along the applied shift. All five action dimensions were exactly invariant to the hand shift for every retained pair and every arm-drop-both checkpoint. The corresponding hand cosine has a zero denominator.

| Set | Lag (validation) or task (official) | Retained | Total | Coverage |
| --- | --- | ---: | ---: | ---: |
| validation | all | 20726 | 24000 | 86.36% |
| validation | 10 | 2191 | 4800 | 45.65% |
| validation | 50 | 4265 | 4800 | 88.85% |
| validation | 100 | 4712 | 4800 | 98.17% |
| validation | 200 | 4760 | 4800 | 99.17% |
| validation | 400 | 4798 | 4800 | 99.96% |
| official | all | 100 | 100 | 100.00% |
| official | 1 | 20 | 20 | 100.00% |
| official | 2 | 20 | 20 | 100.00% |
| official | 3 | 20 | 20 | 100.00% |
| official | 4 | 20 | 20 | 100.00% |
| official | 5 | 20 | 20 | 100.00% |

**Validation sensitivity by training seed**

| Seed | Condition | D cube | D hand | D reference | Cube cosine (n) | Hand cosine (n) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 17 | control | 0.0367 | 0.0243 | 0.0972 | 0.0084 (20715) | 0.2561 (20713) |
| 17 | arm-drop-value | 0.0384 | 0.0060 | 0.0993 | 0.1212 (20681) | 0.1173 (20680) |
| 17 | arm-drop-both | 0.0342 | 0.0000 | 0.0909 | 0.1331 (20716) | undefined (0) |
| 18 | control | 0.0371 | 0.0266 | 0.0965 | 0.0159 (20702) | 0.2387 (20703) |
| 18 | arm-drop-value | 0.0377 | 0.0087 | 0.0980 | 0.1358 (20690) | 0.0523 (20692) |
| 18 | arm-drop-both | 0.0347 | 0.0000 | 0.0930 | 0.1598 (20687) | undefined (0) |
| 19 | control | 0.0376 | 0.0259 | 0.0996 | -0.0036 (20697) | 0.2125 (20699) |
| 19 | arm-drop-value | 0.0399 | 0.0103 | 0.0991 | 0.1100 (20702) | 0.1798 (20701) |
| 19 | arm-drop-both | 0.0353 | 0.0000 | 0.0946 | 0.1397 (20711) | undefined (0) |
| 20 | control | 0.0375 | 0.0259 | 0.0978 | -0.0038 (20696) | 0.2691 (20694) |
| 20 | arm-drop-value | 0.0390 | 0.0065 | 0.0992 | 0.1301 (20707) | 0.1692 (20707) |
| 20 | arm-drop-both | 0.0373 | 0.0000 | 0.0928 | 0.1590 (20677) | undefined (0) |
| 21 | control | 0.0379 | 0.0264 | 0.0976 | 0.0068 (20707) | 0.2369 (20706) |
| 21 | arm-drop-value | 0.0383 | 0.0055 | 0.1007 | 0.0950 (20706) | 0.1517 (20706) |
| 21 | arm-drop-both | 0.0353 | 0.0000 | 0.0958 | 0.1233 (20712) | undefined (0) |
| 22 | control | 0.0366 | 0.0255 | 0.0963 | -0.0123 (20700) | 0.2352 (20700) |
| 22 | arm-drop-value | 0.0396 | 0.0089 | 0.1024 | 0.0980 (20699) | 0.1533 (20696) |
| 22 | arm-drop-both | 0.0339 | 0.0000 | 0.0937 | 0.1410 (20708) | undefined (0) |
| 23 | control | 0.0387 | 0.0272 | 0.0997 | -0.0162 (20706) | 0.2758 (20706) |
| 23 | arm-drop-value | 0.0366 | 0.0044 | 0.1000 | 0.1204 (20712) | 0.1521 (20711) |
| 23 | arm-drop-both | 0.0344 | 0.0000 | 0.0902 | 0.1420 (20709) | undefined (0) |
| 24 | control | 0.0372 | 0.0259 | 0.0994 | 0.0212 (20702) | 0.2246 (20704) |
| 24 | arm-drop-value | 0.0406 | 0.0113 | 0.0969 | 0.1051 (20696) | 0.1083 (20697) |
| 24 | arm-drop-both | 0.0356 | 0.0000 | 0.0904 | 0.1492 (20687) | undefined (0) |

**Official sensitivity by training seed**

| Seed | Condition | D cube | D hand | D reference | Cube cosine (n) | Hand cosine (n) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 17 | control | 0.0131 | 0.0102 | 0.1588 | -0.1759 (100) | 0.2375 (100) |
| 17 | arm-drop-value | 0.0110 | 0.0065 | 0.1812 | -0.1471 (100) | 0.2044 (100) |
| 17 | arm-drop-both | 0.0111 | 0.0000 | 0.1101 | -0.1665 (100) | undefined (0) |
| 18 | control | 0.0134 | 0.0108 | 0.1838 | -0.0735 (100) | 0.1753 (100) |
| 18 | arm-drop-value | 0.0106 | 0.0074 | 0.1398 | -0.2956 (100) | 0.1458 (100) |
| 18 | arm-drop-both | 0.0095 | 0.0000 | 0.1087 | -0.0740 (100) | undefined (0) |
| 19 | control | 0.0128 | 0.0109 | 0.1717 | -0.1564 (100) | 0.0589 (100) |
| 19 | arm-drop-value | 0.0131 | 0.0092 | 0.1314 | -0.1729 (100) | 0.0810 (100) |
| 19 | arm-drop-both | 0.0079 | 0.0000 | 0.0949 | -0.2444 (100) | undefined (0) |
| 20 | control | 0.0119 | 0.0092 | 0.1654 | -0.1712 (100) | 0.2178 (100) |
| 20 | arm-drop-value | 0.0134 | 0.0069 | 0.1388 | -0.0292 (100) | 0.1895 (100) |
| 20 | arm-drop-both | 0.0142 | 0.0000 | 0.1125 | -0.1711 (100) | undefined (0) |
| 21 | control | 0.0113 | 0.0100 | 0.1859 | -0.1652 (100) | 0.0938 (100) |
| 21 | arm-drop-value | 0.0138 | 0.0074 | 0.1816 | 0.0222 (100) | 0.1186 (100) |
| 21 | arm-drop-both | 0.0119 | 0.0000 | 0.1228 | -0.2012 (100) | undefined (0) |
| 22 | control | 0.0118 | 0.0119 | 0.1859 | -0.2005 (100) | 0.2379 (100) |
| 22 | arm-drop-value | 0.0155 | 0.0096 | 0.1712 | -0.2958 (100) | 0.0667 (100) |
| 22 | arm-drop-both | 0.0116 | 0.0000 | 0.1229 | -0.1104 (100) | undefined (0) |
| 23 | control | 0.0130 | 0.0115 | 0.1853 | -0.2041 (100) | 0.1265 (100) |
| 23 | arm-drop-value | 0.0101 | 0.0054 | 0.1595 | -0.0837 (100) | 0.1344 (100) |
| 23 | arm-drop-both | 0.0090 | 0.0000 | 0.1169 | -0.1365 (100) | undefined (0) |
| 24 | control | 0.0130 | 0.0127 | 0.1672 | -0.1976 (100) | 0.4014 (100) |
| 24 | arm-drop-value | 0.0118 | 0.0077 | 0.1431 | -0.1686 (100) | 0.0996 (100) |
| 24 | arm-drop-both | 0.0134 | 0.0000 | 0.1179 | -0.1859 (100) | undefined (0) |

The conditional action responses describe the archived policies. They do not establish which training signals caused these differences.

[Unrounded seed measurements](results/actor_sensitivity_seeds.csv) · [Seed log ratios](results/actor_sensitivity_paired_seeds.csv) · [Paired intervals](results/actor_sensitivity_contrasts.csv) · [Coverage](results/actor_sensitivity_coverage.csv) · [Shared perturbation schedule](results/actor_sensitivity_schedule.npz)

On validation pairs, the full-goal actor’s raw cube response was 1.066 times that of arm-drop-both. After normalising by whole-goal sensitivity the ratio was 1.008. Within the full-goal actor the hand response was 0.694 times the cube response. Thus the two predicted signatures of the proposed shortcut were not jointly observed. Response direction differed from response magnitude: the control actor’s mean XY cosine was 0.002 for a cube shift and 0.244 for a hand shift; the arm-drop-both cube cosine was 0.143. These descriptive comparisons distinguish sensitivity to a coordinate from moving the translation action along its displacement. On official resets the raw cube ratio was 1.152 and the normalised ratio was 0.743, again giving different readings. The official result does not override the validation decision.

## Confirmation of directed responses to cube goals

### Preregistration

The Triple 17–24 diagnostic selected the actor direction measure after inspection. Its magnitude tests were opposite or unresolved. The revised prediction concerns the **direction** in which a frozen actor responds to a moved cube goal, and the direction in which its critic changes the local incentive to act. The reference implementation of the actor measure is the unchanged `ogbench/actor_sensitivity.py` from `c489f6e14bfa8fc6374e2e0075bf47e9f76d1c6c`, also present at the discovery report commit `ea30030352c3c6159f00de3b31369c425a15b957`. Inventory commit `16e72ad` established that both primary conditions are available for every seed.

- **Inputs.** Use the original fixed validation anchors (sampling seed 9, lags 10/50/100/200/400). On Triple, call the original input and actor-response functions and check all validation schedule fields against the discovery schedule. Keep anchors where at least one cube moved more than 4 cm in 3D. Select one changed cube with the original stream and shift its goal XY by 5 cm in its seeded direction. All models for an environment see exactly the same pairs and perturbations.
- **Actor A.** At each anchor, subtract the original clipped mode action from the clipped mode action for the perturbed goal. Average the cosine of its translation XY change with the shift direction over nonzero XY changes.
- **Critic C.** Fix all five action coordinates to the condition’s own clipped mode action at the original goal. At that same action, differentiate the minimum of the two online Q values with respect to the action, first for the original goal and then for the perturbed goal. Average the cosine of the latter gradient minus the former (XY coordinates) with the shift direction. Use each checkpoint’s training-time goal routing on both branches. The actor masks entries 0–18 only for arm-drop-both. The critic masks them for both arm-drop conditions. Current observations stay full. Report eligible anchors and nonzero XY-change counts separately for A and C. A zero change has undefined direction and is excluded from the corresponding cosine.
- **Primary.** Use only the independent Triple 1M GCIQL seed pairs 33–40. H1 is the paired arm-drop-both minus control difference in A. H2 is the same difference in C. For each, take the equal-weight mean of the eight within-seed differences and an ordinary two-sided 95% paired t interval. Holm-adjust the two two-sided paired t-test p values against zero. Supported requires a mean of at least 0.05, a strictly positive lower bound and adjusted p below 0.05. Opposite requires a strictly negative upper bound. All other outcomes are inconclusive. Decisions use unrounded quantities.
- **Secondary.** Repeat the readings on development seeds 9–12 and adjust those two p values as a separate Holm family. Report value-only contrasts against each available condition descriptively. Primary Triple has no archived value-only checkpoints.
- **Across environments.** Use Double, Scene and Puzzle 4×4 seeds 17–24, with paired control, arm-drop-value and arm-drop-both files for each. Double and Scene use the same physical shift and changed-cube filter, with two cubes and one cube respectively. Use seeded streams with root 20261211 and environment IDs 1 (Double), 2 (Scene) and 3 (Puzzle), preserving Triple’s original ID 0. For Puzzle, uniformly select one button whose start state equals its goal state and flip the two goal-state one-hot entries. The direction is the unit XY vector from the current hand to that button’s current MuJoCo site. Coordinates from the model are used only to score the response. Omit anchors without an eligible button or with zero XY distance to it. Use the same fixed-action C definition. Tabulate paired A and C gaps alongside the archived arm-drop-both minus control success gain on the same seeds (mean of 800k, 900k and 1M within seed). Puzzle tests button approach. The four environments are descriptive and do not establish a ranking.
- **Interpretation.** Joint support ties the actor’s directed response to the critic’s action-gradient response. H1 alone replicates the actor pattern without critic-side support. H2 alone supports the critic pattern only. If neither is supported, the pattern from seeds 17–24 does not replicate under the registered joint study. These frozen-checkpoint comparisons do not identify what caused the policies to learn their responses.

### Independent direction results

H1 and H2 are supported. Masking the arm goal during training is associated with more directed responses to the cube shift in both the actor and the critic’s local action gradient.

| Triple set | Measure (both minus control) | Paired mean | 95% paired t interval | Two-sided p | Holm p | Reading |
|---|---|---:|---:|---:|---:|---|
| Triple confirmation | A | +0.1436 | [+0.1211, +0.1662] | 1.373e-06 | 1.373e-06 | supported |
| Triple confirmation | C | +0.1752 | [+0.1617, +0.1886] | 9.89e-09 | 1.978e-08 | supported |
| Triple development | A | +0.1503 | [+0.0929, +0.2077] | 0.003621 | 0.003621 | supported |
| Triple development | C | +0.1713 | [+0.1474, +0.1952] | 0.0001843 | 0.0003686 | supported |

A and C are mean cosines. Positive values indicate alignment with the perturbation. The seed is the unit of inference. Development results use a separate two-test Holm family. These comparisons cannot establish a training mechanism.

#### Cross-environment comparison

| Environment | Seeds | Control A | Both A | A gap | Control C | Both C | C gap | Confirmed success gain (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Triple confirmation | 33–40 | -0.0067 | 0.1369 | +0.1436 | 0.0067 | 0.1819 | +0.1752 | +31.15 |
| Double | 17–24 | 0.0613 | 0.2010 | +0.1396 | 0.0144 | 0.2035 | +0.1891 | +4.65 |
| Scene | 17–24 | 0.2618 | 0.3005 | +0.0387 | 0.1608 | 0.2155 | +0.0547 | -6.83 |
| Puzzle 4×4 | 17–24 | 0.1658 | 0.1802 | +0.0144 | 0.0903 | 0.1087 | +0.0185 | +5.87 |

The success differences use archived evaluations on the listed seed pairs. Puzzle uses the direction from the hand to a toggled button. The other environments use a translated cube goal. These four comparisons are descriptive.

#### Value-only contrasts

Paired mean differences on the available seed sets. The first two columns compare value-only with control. The last two compare value-only with both.

| Set | A vs control | C vs control | A vs both | C vs both |
|---|---:|---:|---:|---:|
| Triple confirmation | — | — | — | — |
| Triple development | +0.1070 | +0.1709 | -0.0434 | -0.0004 |
| Double | +0.1130 | +0.1874 | -0.0266 | -0.0017 |
| Scene | +0.0287 | +0.0519 | -0.0101 | -0.0028 |
| Puzzle 4×4 | +0.0105 | +0.0205 | -0.0039 | +0.0021 |

The eight primary Triple value-only checkpoints were unavailable.

#### Anchor coverage

Nonzero counts are ranges across checkpoints. Each reported cosine averages only the anchors with a defined XY direction.

| Set | Eligible / total | Nonzero actor change | Nonzero critic change |
|---|---:|---:|---:|
| Triple confirmation | 20726 / 24000 | 20687–20715 | 20726–20726 |
| Triple development | 20726 / 24000 | 20684–20714 | 20726–20726 |
| Double | 6903 / 8000 | 6883–6903 | 6903–6903 |
| Scene | 4674 / 8000 | 4653–4672 | 4674–4674 |
| Puzzle 4×4 | 8000 / 8000 | 7976–8000 | 8000–8000 |

#### Per-seed direction measures

Each entry gives A / C. Full-precision measures, eligible and nonzero counts, and checkpoint hashes are in the linked seed tables.

**Triple confirmation** · [Seed measurements](results/directed_response_triple.csv)

| Seed | Control A / C | Value-only A / C | Both A / C |
|---:|---:|---:|---:|
| 33 | -0.0207 / -0.0012 | — | 0.1261 / 0.1875 |
| 34 | -0.0250 / -0.0088 | — | 0.1711 / 0.1710 |
| 35 | -0.0220 / -0.0040 | — | 0.1393 / 0.1913 |
| 36 | 0.0018 / 0.0107 | — | 0.1425 / 0.1913 |
| 37 | 0.0055 / 0.0256 | — | 0.1230 / 0.1708 |
| 38 | -0.0049 / 0.0230 | — | 0.1306 / 0.1825 |
| 39 | -0.0157 / -0.0040 | — | 0.1277 / 0.1756 |
| 40 | 0.0272 / 0.0120 | — | 0.1351 / 0.1846 |

**Triple development** · [Seed measurements](results/directed_response_triple.csv)

| Seed | Control A / C | Value-only A / C | Both A / C |
|---:|---:|---:|---:|
| 9 | 0.0343 / 0.0250 | 0.0840 / 0.1739 | 0.1512 / 0.1740 |
| 10 | -0.0107 / 0.0008 | 0.0576 / 0.1788 | 0.1240 / 0.1771 |
| 11 | 0.0026 / 0.0095 | 0.1344 / 0.1917 | 0.1515 / 0.1913 |
| 12 | -0.0595 / -0.0030 | 0.1184 / 0.1715 | 0.1412 / 0.1751 |

**Double** · [Seed measurements](results/directed_response_double.csv)

| Seed | Control A / C | Value-only A / C | Both A / C |
|---:|---:|---:|---:|
| 17 | 0.0605 / 0.0263 | 0.1634 / 0.2164 | 0.1888 / 0.2162 |
| 18 | 0.0446 / 0.0308 | 0.1642 / 0.1982 | 0.1643 / 0.1998 |
| 19 | 0.0862 / 0.0156 | 0.1536 / 0.1980 | 0.2275 / 0.2041 |
| 20 | 0.0635 / 0.0154 | 0.1881 / 0.2139 | 0.2211 / 0.2144 |
| 21 | 0.0738 / 0.0263 | 0.1393 / 0.1971 | 0.1717 / 0.2047 |
| 22 | 0.0591 / 0.0251 | 0.2005 / 0.2062 | 0.2391 / 0.2004 |
| 23 | 0.0691 / -0.0121 | 0.1824 / 0.2021 | 0.2236 / 0.2042 |
| 24 | 0.0339 / -0.0120 | 0.2033 / 0.1829 | 0.1715 / 0.1844 |

**Scene** · [Seed measurements](results/directed_response_scene.csv)

| Seed | Control A / C | Value-only A / C | Both A / C |
|---:|---:|---:|---:|
| 17 | 0.2478 / 0.1483 | 0.3126 / 0.2296 | 0.2649 / 0.2325 |
| 18 | 0.2773 / 0.1681 | 0.3193 / 0.2028 | 0.2992 / 0.2020 |
| 19 | 0.2896 / 0.1738 | 0.3062 / 0.2252 | 0.2913 / 0.2114 |
| 20 | 0.2863 / 0.1594 | 0.2703 / 0.2194 | 0.3315 / 0.2356 |
| 21 | 0.2559 / 0.1751 | 0.2678 / 0.2051 | 0.2795 / 0.2128 |
| 22 | 0.2565 / 0.1590 | 0.2876 / 0.2321 | 0.3211 / 0.2218 |
| 23 | 0.2435 / 0.1417 | 0.2917 / 0.1895 | 0.3118 / 0.1978 |
| 24 | 0.2371 / 0.1609 | 0.2680 / 0.1978 | 0.3048 / 0.2101 |

**Puzzle 4×4** · [Seed measurements](results/directed_response_puzzle-4x4.csv)

| Seed | Control A / C | Value-only A / C | Both A / C |
|---:|---:|---:|---:|
| 17 | 0.1627 / 0.0808 | 0.1778 / 0.1119 | 0.1937 / 0.1142 |
| 18 | 0.1681 / 0.0718 | 0.1834 / 0.1099 | 0.1961 / 0.1066 |
| 19 | 0.1638 / 0.0866 | 0.1970 / 0.1018 | 0.1753 / 0.1027 |
| 20 | 0.1740 / 0.1021 | 0.1494 / 0.1132 | 0.1695 / 0.1110 |
| 21 | 0.1501 / 0.0830 | 0.1639 / 0.1048 | 0.1833 / 0.1163 |
| 22 | 0.1547 / 0.0969 | 0.1826 / 0.1082 | 0.1806 / 0.1053 |
| 23 | 0.1797 / 0.0951 | 0.1735 / 0.1083 | 0.1789 / 0.1138 |
| 24 | 0.1735 / 0.1059 | 0.1832 / 0.1282 | 0.1645 / 0.0998 |

Across the eight independent Triple pairs, both gaps were positive for every seed. The critic had a nonzero XY gradient change on all 20,726 eligible anchors in every primary checkpoint. On Scene, the cube-direction gaps were positive while success on the full task fell by 6.83 pp. A stronger response to one object can coexist with lower success on a multi-object task. On the four Triple development seeds, value-only masking reproduced nearly all of the critic direction gap (+0.1709 versus +0.1713 for both). It also increased the actor direction measure by 0.1070 even though the actor continued to receive the full goal.

## Direction measures across learners

### Preregistration

Does CRL already supply a directed action gradient to a full-goal actor? In the earlier GCIQL confirmation the Triple control critic had mean cosine 0.007 and arm-drop-both had 0.182. The CRL success comparison on Triple was +0.10 percentage points [−0.91, +1.11] for arm-drop-both minus control. The proposed explanation predicts a directed CRL control critic and a small incremental direction gain from masking. Inventory commit `6a1d3d4` verified all requested files before registration.

**Frozen measures.** Reuse the measurement code at `2c564941667db5b47a6d44cd8d759c41fbbc73d9` with learner-specific restoration and score availability. Reuse the Triple M1 validation anchors, the >4 cm changed-cube filter, the original seeded choice of cube and XY direction (stream ID 0) and the 5 cm goal shift. Verify the Triple schedule against the original archive. Scene uses its previously registered one-cube schedule (stream ID 2). The actor measure A averages the cosine between the change in clipped mode action XY and the shift direction. For C hold the original five-dimensional action fixed for both critic evaluations. Average the cosine between the change in the XY action gradient of the online minimum-Q score and that same shift direction. Exclude zero XY changes only from their respective cosine and report counts. Each checkpoint uses its training-time goal routing. Arm-drop-value masks the first 19 entries for the critic or value. Arm-drop-both additionally masks those entries for the actor. Current observations remain full.

**Critic code check.** The pinned CRL continuous critic enables two heads and sets `value_exp=False`. Each head returns a logit. The encoder computes `v = (phi * psi / jnp.sqrt(self.latent_dim)).sum(axis=-1)`. The actor branch reads as follows. [Bilinear network, lines 351–389](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/utils/networks.py#L351-L389) · [Critic configuration, lines 236–243](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/agents/crl.py#L236-L243) · [Actor loss, lines 106–120](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/agents/crl.py#L106-L120)

```python
q1, q2 = self.network.select('critic')(batch['observations'], batch['actor_goals'], q_actions)
q = jnp.minimum(q1, q2)

# Normalize Q values by the absolute mean to make the loss scale invariant.
q_loss = -q.mean() / jax.lax.stop_gradient(jnp.abs(q).mean() + 1e-6)
```

The masked version supplies `critic_goals` to the same two-head call. C differentiates the per-anchor score `q` used in this loss. The denominator rescales the batch objective and has stopped gradients. A common positive rescaling of both gradients leaves the registered direction unchanged. Recomputing a separate batch multiplier for each perturbation would change the measure. There is no log-sigmoid, exponentiation or head averaging in the actor score. The contrastive classifier uses sigmoid cross-entropy during critic fitting. GCIVL uses AWR on dataset actions and has no action-value critic, so only A is defined for GCIVL.

**Primary tests.** Use CRL Triple seeds 41–48 and equal weight per seed. Report ordinary two-sided 95% Student t intervals over the eight seed values for H3 and eight paired differences for H4. Holm-adjust the two prespecified one-sided p values together at 0.05. Show the estimate-and-interval reading and the adjusted p separately. A confirmatory claim requires both the stated numerical rule and the Holm gate. Use unrounded values throughout.

| Test | Estimate and interval rule | One-sided alternative |
|---|---|---|
| H3, directed control critic | Mean C(control) ≥ 0.09 and lower bound > 0 | Mean C(control) > 0.09 |
| H4, small masking gain | Upper bound of paired C(both) − C(control) < 0.0875 supports H4. Lower bound ≥ 0.0875 counts against H4. Other intervals are inconclusive. | Mean paired difference < 0.0875 |

If both pass, the results support the proposed explanation for the small CRL success difference. If H3 fails and its full-goal critic is also undirected, the direction account does not explain learner specificity. If the control response is detectably positive yet falls short of the registered level, distinguish that case from an undirected response. Report any other combination as observed. These checkpoint comparisons do not identify why CRL Triple success is only about 6%.

**Secondary descriptions.** Report per-seed A for all three CRL conditions, value-only C on Triple, A and C on Scene, and A for Triple GCIVL control and arm-drop-value on seeds 17–24. Tabulate CRL alongside the prior GCIQL confirmation (Triple 33–40 and Scene 17–24). Differences across learners are unpaired, and no cross-learner significance test is registered.

### Cross-learner direction results

**Both preregistered predictions were supported on CRL Triple seeds 41–48.** With full goals, every CRL control critic exceeded the 0.09 alignment benchmark. Masking the arm goals increased C by 0.0062 on average. Even the upper confidence limit (0.0177) was below the 0.0875 margin. This supplies evidence for a learner-specific explanation of the masking result. GCIQL acquired a much more directed local response after masking, while CRL already had that response with full goals. The earlier success gains were +31.15 pp for GCIQL and +0.10 pp for CRL (CRL 95% interval −0.91 to +1.11 pp). These frozen-checkpoint comparisons support an association. They do not establish mediation or explain CRL’s low absolute success (5.73% control, 5.83% arm-drop-both).

| CRL Triple test | Estimate | Two-sided 95% t interval | Estimate/interval rule | One-sided p | Holm p | Reading |
|---|---:|---:|---|---:|---:|---|
| H3, control C | +0.1371 | [+0.1305, +0.1437] | passes | 3.09e-07 | 6.1799e-07 | supported |
| H4, paired C(both) − C(control) | +0.0062 | [-0.0052, +0.0177] | passes | 3.2534e-07 | 6.1799e-07 | supported |

The tests use eight seed estimates on identical perturbations. The p values test the registered margins of 0.09 and 0.0875. C measures the local change in the critic’s action gradient when a cube goal moves.

#### Descriptive comparisons

| Environment | Learner | Seeds | Control A | Both A | A gap | Control C | Both C | C gap | Both − control success (pp) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Triple | GCIQL | 33-40 | -0.0067 | +0.1369 | +0.1436 | +0.0067 | +0.1819 | +0.1752 | +31.15 |
| Triple | CRL | 41–48 | +0.1508 | +0.1605 | +0.0097 | +0.1371 | +0.1433 | +0.0062 | +0.10 |
| Scene | GCIQL | 17-24 | +0.2618 | +0.3005 | +0.0387 | +0.1608 | +0.2155 | +0.0547 | -6.83 |
| Scene | CRL | 41–48 | +0.1699 | +0.2140 | +0.0440 | +0.1116 | +0.1049 | -0.0068 | -3.27 |

Success differences come from the archived task evaluations. GCIQL and CRL use different seed sets. Their comparison is unpaired. CRL Scene is descriptive.

| Learner | Environment | Condition | Measure | Seed mean [95% t interval] | Nonzero anchors per seed / eligible |
|---|---|---|---|---:|---:|
| CRL | Triple | control | A | 0.1508 [0.1373, 0.1643] | 20687–20714 / 20726 |
| CRL | Triple | control | C | 0.1371 [0.1305, 0.1437] | 20726–20726 / 20726 |
| CRL | Triple | arm-drop-value | A | 0.1486 [0.1316, 0.1656] | 20702–20715 / 20726 |
| CRL | Triple | arm-drop-value | C | 0.1430 [0.1363, 0.1497] | 20726–20726 / 20726 |
| CRL | Triple | arm-drop-both | A | 0.1605 [0.1476, 0.1734] | 20693–20710 / 20726 |
| CRL | Triple | arm-drop-both | C | 0.1433 [0.1364, 0.1502] | 20726–20726 / 20726 |
| CRL | Scene | control | A | 0.1699 [0.1551, 0.1847] | 4653–4670 / 4674 |
| CRL | Scene | control | C | 0.1116 [0.1040, 0.1193] | 4674–4674 / 4674 |
| CRL | Scene | arm-drop-value | A | 0.1846 [0.1481, 0.2212] | 4654–4668 / 4674 |
| CRL | Scene | arm-drop-value | C | 0.1032 [0.0951, 0.1113] | 4674–4674 / 4674 |
| CRL | Scene | arm-drop-both | A | 0.2140 [0.1877, 0.2402] | 4661–4673 / 4674 |
| CRL | Scene | arm-drop-both | C | 0.1049 [0.0976, 0.1121] | 4674–4674 / 4674 |
| GCIVL | Triple | control | A | 0.0191 [0.0066, 0.0315] | 20692–20717 / 20726 |
| GCIVL | Triple | arm-drop-value | A | 0.0759 [0.0566, 0.0952] | 20697–20718 / 20726 |

Triple retained 20,726 of 24,000 candidate anchors. Scene retained 4,674 of 8,000. GCIVL supplies A only. Its value-only actor continues to receive the full goal.

#### Per-seed direction measures

**CRL Triple** · [Full precision and coverage](results/learner_direction_crl_triple.csv)

| Seed | control (A / C) | arm-drop-value (A / C) | arm-drop-both (A / C) |
|---:|---:|---:|---:|
| 41 | 0.1550 / 0.1456 | 0.1224 / 0.1412 | 0.1277 / 0.1431 |
| 42 | 0.1346 / 0.1361 | 0.1565 / 0.1424 | 0.1750 / 0.1420 |
| 43 | 0.1529 / 0.1425 | 0.1275 / 0.1377 | 0.1615 / 0.1373 |
| 44 | 0.1319 / 0.1264 | 0.1327 / 0.1426 | 0.1576 / 0.1432 |
| 45 | 0.1756 / 0.1481 | 0.1403 / 0.1328 | 0.1630 / 0.1328 |
| 46 | 0.1613 / 0.1338 | 0.1649 / 0.1392 | 0.1532 / 0.1391 |
| 47 | 0.1328 / 0.1279 | 0.1722 / 0.1489 | 0.1724 / 0.1490 |
| 48 | 0.1624 / 0.1364 | 0.1722 / 0.1593 | 0.1736 / 0.1601 |

**CRL Scene** · [Full precision and coverage](results/learner_direction_crl_scene.csv)

| Seed | control (A / C) | arm-drop-value (A / C) | arm-drop-both (A / C) |
|---:|---:|---:|---:|
| 41 | 0.1770 / 0.1254 | 0.1671 / 0.1153 | 0.2232 / 0.1069 |
| 42 | 0.1887 / 0.1014 | 0.1986 / 0.1009 | 0.1736 / 0.1004 |
| 43 | 0.1590 / 0.1081 | 0.2127 / 0.1108 | 0.2158 / 0.1163 |
| 44 | 0.1779 / 0.1050 | 0.2633 / 0.1143 | 0.2761 / 0.1170 |
| 45 | 0.1935 / 0.1253 | 0.1786 / 0.0885 | 0.2234 / 0.0927 |
| 46 | 0.1666 / 0.1138 | 0.1115 / 0.0987 | 0.2194 / 0.0993 |
| 47 | 0.1408 / 0.1079 | 0.1619 / 0.1032 | 0.1844 / 0.1074 |
| 48 | 0.1559 / 0.1061 | 0.1834 / 0.0938 | 0.1958 / 0.0988 |

**GCIVL Triple** · [Full precision and coverage](results/learner_direction_gcivl_triple.csv)

| Seed | control (A) | arm-drop-value (A) |
|---:|---:|---:|
| 17 | 0.0225 | 0.0590 |
| 18 | 0.0228 | 0.1239 |
| 19 | -0.0157 | 0.0521 |
| 20 | 0.0184 | 0.0915 |
| 21 | 0.0235 | 0.0755 |
| 22 | 0.0215 | 0.0765 |
| 23 | 0.0246 | 0.0696 |
| 24 | 0.0352 | 0.0587 |

On Triple, CRL value-only masking gave C = 0.1430, close to both-path masking (0.1433). On Scene, CRL masking increased A by 0.0440 while C changed by −0.0068 and success by −3.27 pp. On GCIVL Triple, masking the value goals increased A from 0.0191 to 0.0759 with the actor still seeing the full goal. The archived GCIVL success means on those seeds were 0.75% and 5.32%, respectively. The contrast here concerns the large GCIQL masking benefit versus the small CRL difference. [Archived learner success table](results/crl_v1_tier1_learners.md)
