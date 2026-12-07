# OGBench state-based GCIQL pilot

Codex owns the Cube Double and Cube Triple pilot. The runs use seed 0 and separate H200 MIG partitions under the Tillicum STF account. The original jobs are separate from the 20-round development search below.

| Dataset | Slurm job | Paper reference, 8 seeds |
|---|---:|---:|
| cube-double-play-v0 | 572227 | 40% ± 5 pp |
| cube-triple-play-v0 | 572228 | 3% ± 1 pp |

Reference scores are means and between-seed standard deviations from [OGBench Table 2](https://arxiv.org/pdf/2410.20092). Each evaluation uses 50 simulated episodes per goal across all five goals. Appendix E averages the 800k, 900k and 1M checkpoints, giving 750 rollouts per seed. The evaluation immediately after the first update is an initialization check. It should not be used to rank algorithms.

## Reproduction on Tillicum

Use `/gpfs/projects/stf/cutecat/chr/ogbench` as the working directory. The script expects a source checkout under `upstream/` at [6eda274](https://github.com/seohongpark/ogbench/tree/6eda27402c69681cfe584cc9f3a3fe2a24ec9163), matching the [official hyperparameters](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/impls/hyperparameters.sh). Both use alpha 1.0, batch size 1,024, two 3×512 actor and value MLPs, and one million gradient updates. The CPU runs the state-based MuJoCo rollouts. The GPU handles training. Videos are disabled and checkpoints saved every 100k updates.

The staged environment layers support/ and extra/ over the existing cooking/env Python 3.12.15 environment. Key versions include JAX 0.5.3 with CUDA 12, Flax 0.10.6, Optax 0.2.9, Distrax 0.1.5, TFP 0.25.0, NumPy 2.2.6, MuJoCo 3.3.7, dm-control 1.0.34, Gymnasium 1.1.1 and W&B 0.21.4. Use `OG_PYTHON` to specify an equivalent interpreter. Keep the four official [training and validation NPZ files](https://rail.eecs.berkeley.edu/datasets/ogbench/) in data/ and create logs/ and runs/ before submitting.

The staged source has two local configuration changes. In ogbench/utils.py set DEFAULT_DATASET_DIR to `os.environ["OGBENCH_DATA_DIR"]`. In impls/utils/log_utils.py set the setup_wandb mode default to disabled. The launcher exports the dataset path. The learning rule and environment rewards are unchanged.

Run these commands only to start new jobs from the prepared directory. The smoke check performs ten updates, a single episode and a checkpoint write.

```bash
sbatch --qos=debug -t 00:08:00 cubes.sh double smoke
sbatch --job-name=chr-double cubes.sh double
sbatch --job-name=chr-triple cubes.sh triple
```

Inspect progress with `squeue -u cutecat` and logs/cube-JOBID.log. After evaluation files exist, use `python3 score.py runs/57222[78]/*/*/*/eval.csv`. Keep raw data and checkpoint files on the cluster. Archive the small CSV metrics and flags separately. A single seed is a pilot and cannot establish a replicated difference.

## Optional timing screen

From the prepared Tillicum directory, use `sbatch --time=00:40:00 cubes.sh double screen` or `sbatch --time=00:40:00 cubes.sh triple screen`. Each job performs 100k updates, skips evaluation at step one, then runs ten episodes on each of five goals. The script records the modified entry point under the job directory. The default full schedule and upstream files remain unchanged.

This mode is for throughput checks and coarse feasibility. Fifty episodes give only two percentage points of resolution. With a true 3% success probability, even independent identically distributed trials would give zero successes about 22% of the time. Do not rank Triple candidates on this score alone. Changing the evaluation schedule can also change random-number consumption. Use matched schedules within comparisons. Keep the official goals out of adaptive search and use separately defined development goals for that phase.

## Independent CPU evaluation

Tillicum can save GCIQL checkpoints without running any rollouts via `sbatch --time=02:00:00 cubes.sh double train-only` or the corresponding triple command. This optional schedule skips step one and all interim evaluations. The default full jobs retain the original schedule. The change can advance NumPy random state differently, so use matched schedules in an experiment.

The Klone scratch working directory is `/gscratch/scrubbed/cutecat/chr-cubes`. Place the pinned original source under upstream/, and only trusted local checkpoints and their sibling flags.json under weights/. No training datasets are needed for evaluation. Set up the CPU environment once with `sbatch cpu_setup.sh`. Example from that directory for the initial Double check:

```bash
sbatch cpu_eval.sh weights/runs/572227/*/*/*/params_100000.pkl
```

The evaluator restores the model, checks the complete GCIQL config against the saved flags, and uses the upstream rollout function. Ten processes cover five tasks, two processes of 25 episodes per task. Seeds 20261206–20261215 define a new set of starts. These scores measure a fresh sample of the same policy. Do not pool them as additional independent training seeds. Use `python3 cpu_summary.py metrics/JOBID` to validate coverage and compute success. For runtime, use Slurm elapsed time including startup and model loading. Report queue and checkpoint-transfer time separately. No live training jobs are modified by this check.

Triple contingency job 572390 depends on failure of 572228. It requires a 900k checkpoint and skips training if a final evaluation exists. If triggered, it restores Flax model and optimizer state and trains steps 900001 through 1000000. The saved agent does not include the host NumPy sampler state or simulator RNG, so a resumed run must be labeled and its last evaluation reported separately from an uninterrupted run. The last 100k steps may use different minibatches. The recovery job has a separate output directory.

## Seed 0 parallel evaluation check

Both runs use upstream GCIQL with its original loss and reward rule. Actor goals come from the same trajectory via future sampling. Value goals use the current index (20%), a future index in the trajectory (50%), or a random dataset index (30%). The training reward is zero when the sampled value goal index matches the current index and −1 otherwise. This baseline includes hindsight goal sampling. No separate HER or CHR intervention was added.

Each row evaluates the same 100k checkpoint twice, with 50 episodes per task across five tasks in each evaluation. The CPU jobs each queued for 3m 51s. Elapsed time includes startup and loading and excludes queueing and checkpoint transfer. Transfer time was not measured.

| Environment | Original success | Klone success | Klone elapsed | Slurm job |
| --- | ---: | ---: | ---: | ---: |
| Cube Double | 25/250 | 26/250 | 1m 43s | 43887897 |
| Cube Triple | 1/250 | 1/250 | 2m 24s | 43887898 |

Triple logged 33 MuJoCo line search warnings. All ten workers completed and reported 25 episodes each. The independent starts provide a consistency check, not a test of exact trajectory equivalence. Recompute the scores from the repository root with `python3 ogbench/cpu_summary.py ogbench/results/klone/43887897 ogbench/results/klone/43887898`.

## Cube Double development search (20 rounds maximum)

The matched control (572463, round 0) and first candidate (572464, round 1) run separately from the full baselines. Both start from seed 0, skip the step-one evaluation, train for 100k updates and reset the environment with seed 20261206 before evaluating ten episodes per task. Each success changes the aggregate by two percentage points. Use these 50 episodes for screening only. The strongest candidates still need independent training and evaluation seeds at the full budget.

Round 1 compares two future frames from the same trajectory for the actor and keeps the one with larger recent cube displacement. Ties keep the original goal. The score uses the larger of the two cubes' XYZ displacements over the previous five steps, clipped at the episode start. Displacements below 5 mm score zero. The extra draw uses an independent generator. The value sampler, reward, loss and network stay fixed. This proxy also captures falls and sliding. It does not label successful grasps.

Job 572478 depends on successful completion of both short runs. One H200 MIG slice has a four-hour limit. The two short jobs and the dependent job together were quoted at about $0.61 of STF credit at their time limits. Round 1 counts toward the cap. The matched control does not. No additional full baseline or replication is scheduled by this controller.

For rounds 2 through 20, search.py gives Astra the task scores and settings of all completed rounds. The model proposes a rationale and bounded JSON fields for ranking future goals, mixing in uniform goals, BC weight and IQL expectile. The controller runs fixed training code with validated parameters. The model cannot change the evaluation protocol through these fields. The search stops on an explicit stop decision, a duplicate proposal, an invalid response, a failed run, a STOP file under search/, insufficient remaining time, or the round cap. An interrupted round requires inspection before resuming. Completed rounds are read back from their CSVs.

On Tillicum, the working directory is /gpfs/projects/stf/cutecat/chr/ogbench. Inspect logs/cube-572478.log, search/history.json and search/round-NN/proposal.json. Each candidate has its own training CSV, evaluation CSV and checkpoint under its round directory. Do not commit proposer logs, credentials, datasets or weights.

Run the local checks from the repository root with NumPy installed.

```bash
(cd ogbench && python3 -B -m unittest -v test_search && bash -n cubes.sh)
```

### Completed screen, December 6, 2026

[All 20 proposals and scores](results/double_search_100k.json) include the matched control as row 0. Job 572478 completed rounds 2–20 in 2h 20m. Each row was checked against its evaluation CSV and training flags. All candidates kept the BC coefficient at 1.0 and the expectile at 0.9. The search varied the actor goal sampler. Thirteen candidates exceeded the control and three exceeded round 1.

| Round | Actor goal preference | Single | Double 1 | Double 2 | Swap | Stack | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Uniform future | 4 | 0 | 0 | 0 | 0 | 4/50 (8%) |
| 1 | Greater 5-step motion | 4 | 1 | 0 | 1 | 1 | 7/50 (14%) |
| 14 | Greater 5-step motion and lower height, half mix | 6 | 2 | 0 | 0 | 0 | 8/50 (16%) |
| 16 | Greater 5-step motion, half mix | 7 | 2 | 0 | 0 | 0 | 9/50 (18%) |
| 20 | Greater 20-step motion and gripper contact, half mix | 4 | 2 | 1 | 0 | 1 | 8/50 (16%) |

Entries are successes in ten trials per task. Half mix uses the original uniform draw half the time and ranks two future frames otherwise. Round 16 led on aggregate but earned all nine successes on two tasks. Round 20 succeeded at least once on four tasks. Only one episode separates them. Reusing a single training seed and a fixed evaluation set for selection leaves the ranking uncertain. Test both with new seeds before claiming improvement.

The separate 1M-update Double baseline reached 36.4% at the last checkpoint and averaged 34.27% over the last three checkpoints. Its 100k evaluation used 250 episodes and a different schedule. The matched short-run control above is the comparison for the screen. Triple job 572228 timed out before recording the final evaluation. Job 572390 resumed from 900k and reached 1.2% at 1M. Its [resumed result](results/seed0/triple_resumed_1m.csv) is separate from the [uninterrupted evaluations](results/seed0/triple.csv).

## Paired full-budget validation of rounds 16 and 20

Tillicum array 574223 uses eight new training seeds (1 through 8) for each of three arms. The screen used seed 0. Each run starts from scratch and uses one million updates of the state-based Cube Double GCIQL model. The control uses the upstream uniform actor-goal sampler. Both treatments use the frozen round proposals with half mixing, a five-step motion score for round 16 and a twenty-step motion score plus gripper contact for round 20. Value goal sampling, model, reward, loss, batch size and training budget match across arms.

The primary outcome for each training seed is the unweighted mean of its overall success at 800k, 900k and 1M updates. Compare each treatment to its same-seed control before averaging differences across seeds. Report the 1M checkpoint separately. The 100k checkpoint measures early learning only. Each evaluation covers 50 episodes on each of five tasks with the environment reset seed given by `1000000 + 100 * training_seed + step // 100000`. This schedule omits the step-one check and other interim evaluations. Use the matched controls in this array for all comparisons. The earlier seed-zero run used a different schedule.

From the prepared Tillicum directory, the submission command was `sbatch -t 02:30:00 --array=0-23 -J chr-confirm cubes.sh double confirm`. Array index `3 * (seed - 1) + offset` assigns offsets 0, 1 and 2 to control, round 16 and round 20 respectively. Per-run outputs live under `runs/confirm-574223/seed-{seed}/{arm}/`. Each candidate keeps its own copy of the proposal and sampler next to the job-local training entry point.

### Eight-seed results

All 24 jobs completed on December 6, 2026, from 12:38 to 14:04 Pacific. All 24 final checkpoints were saved. The [96 evaluation rows](results/paired_574223.csv) cover 24,000 episodes. Each seed contributes one score per arm to the primary comparison. Pooling episodes as independent training replications would understate uncertainty.

| Method | 100k | 800k | 900k | 1M | Last three, mean ± seed SD | Paired difference in pp (95% CI) | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform GCIQL | 12.30% | 40.30% | 41.65% | 38.65% | 40.20 ± 3.92% | — | — |
| Round 16 | 14.35% | 42.25% | 41.05% | 38.70% | 40.67 ± 4.24% | +0.47 (−4.44, +5.38) | 4 / 1 / 3 |
| Round 20 | 11.60% | 35.25% | 37.20% | 36.45% | 36.30 ± 5.61% | −3.90 (−9.97, +2.17) | 1 / 0 / 7 |

Differences below are candidate minus same-seed control in percentage points, averaged over 800k, 900k and 1M. Ties use exact episode counts. Intervals use the paired Student t distribution with seven degrees of freedom and no multiplicity correction.

| Training seed | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Round 16 | +3.33 | +3.60 | +6.93 | −12.53 | −0.93 | +3.60 | 0.00 | −0.27 |
| Round 20 | +7.20 | −3.73 | −4.13 | −19.20 | −1.47 | −5.07 | −2.80 | −2.00 |

Neither candidate established a reliable late-training improvement. Round 16 showed a promising advantage at 100k (+2.05 pp, paired 95% CI +0.86 to +3.24), which narrowed to +0.05 pp at the final checkpoint. Its late stack success rose from 23.58% to 26.67%, while its second double pick-and-place score fell from 46.58% to 44.17%. These task breakdowns are exploratory. The observed difference between rounds 16 and 20 cannot isolate contact because the displacement window also changed.

### First checkpoint and hypotheses for the next study

At 100k, [the paired runs](results/paired_574223.csv) scored 12.30% for uniform GCIQL, 14.35% for round 16 and 11.60% for round 20. Round 16 beat the matched control on 7 of 8 seeds. Its gains on single pick-and-place and the first double pick-and-place accounted for 1.50 of the overall 2.05 percentage points. On swap, the control succeeded in 5 of 400 episodes and round 16 in 2 of 400. These are early-learning measurements. The original 20-round search tuned on the same five task definitions, so new training seeds test reproducibility on those tasks, not transfer to unseen tasks.

The environment resets use matched seeds. The pinned [Cube implementation](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/ogbench/manipspace/envs/cube_env.py#L599-L619) also samples two stabilizing actions from the action space when constructing a goal. The launch script does not independently seed those draws. The unit of pairing is the training seed. Individual simulator trajectories need not match exactly.

Astra proposed three tests after seeing the 100k results. None is part of the 20-round search or the completed confirmation. Each should first be isolated against uniform GCIQL before combining it with any sampler.

1. **Does the actor use the future arm pose as a shortcut?** At evaluation the goal arm is initialized separately, while [success depends on labeled cube positions](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/ogbench/manipspace/envs/cube_env.py#L709-L718). First measure action changes on fixed states when varying goal-arm pose alone versus changing the cube target. If the first effect is substantial, permute the first 19 goal features across minibatch rows for half the actor inputs. Keep the current state and cube features intact. Use the original goal for the critic in the actor loss and for value learning. Compare against zeroing the arm features. Check for physically implausible combinations and lost sensitivity to genuine goals. Reject the shortcut explanation if sensitivity is already small or removing it fails to improve harder tasks. [OGBench oracle goals](https://arxiv.org/html/2410.20092v2#A5.SS3) provide a related diagnostic.
2. **Does the policy average two incompatible first moves?** Label the first cube to move at least 1 cm for three consecutive frames before the sampled future goal, ignoring ties and ambiguous segments. Train two action heads with a selector that predicts this label from the current state and goal. Compare discrete routing with an otherwise identical weighted-mean policy. Track label coverage and action errors when routing by the observed label versus the predicted label. A lack of improvement even with observed labels argues against the hypothesis. Never supply the label at deployment.
3. **Can the critic tell which cube belongs where?** For 10% of all value goals, replace part of the original 30% random component with real frames from other episodes retrieved near the reversed pair of cube positions. Match against retrieval in the original order. Keep the TD target rule and actor sampler fixed. Measure the value gap between aligned and crossed assignments, neighbor coverage and swap success. A larger gap alone is insufficient if the policy still cannot swap the cubes.

Prior work already uses [trajectory energy](https://proceedings.mlr.press/v87/zhao18a.html) and [contact plus object displacement](https://arxiv.org/abs/2312.02677) to prioritize replay. A useful comparison would hold the physical signal constant and change whether it selects a whole transition or only the actor's future goal.

## Goal-arm interference study

The [Cube observation](https://github.com/seohongpark/ogbench/blob/6eda27402c69681cfe584cc9f3a3fe2a24ec9163/ogbench/manipspace/envs/cube_env.py#L766-L795) contains 19 arm and gripper features followed by two 9-feature cube blocks. Future arm state may reveal a demonstrator's intentions in play data. At test time the goal arm is initialized separately. The intervention tests whether reducing this association improves task success.

**Diagnostic.** Use deterministic actions from each of the eight 1M policies. Each policy sees 50 starts per task. Reassign arm features using a cyclic shift within each task, holding the current state and both target cube blocks fixed. The pose-only variant replaces joint positions and end effector position and yaw (indices 0–5 and 12–16). The full variant replaces all 19 features, including velocities, opening and contact. A separate first-action comparison replaces the two cube blocks with those of another task. These perturbations have different magnitudes. Action RMSE is computed over five normalized action components and 250 initial states per policy, then averaged across policies.

Roll out the first ten starts per task in each condition, for 400 matched scenes across seeds. Seed both the environment and its two goal-stabilization actions, verify identical initial observations and clean goals after reset, and use the altered goal for the entire episode. Repeat two clean episodes per task and seed as a reproducibility check. A change in success under either intervention measures sensitivity. The alternative poses are arbitrary, so a net score difference between pose assignments does not estimate the benefit of training. Some hybrid inputs may be physically inconsistent.

**Training.** Array 574667 uses seeds 1–8 and the same training and evaluation schedule as the eight controls in array 574223. Select 512 of 1,024 rows without replacement on each update, then cyclically permute their 19 goal-arm features in random order. The [patch](arm_shuffle.patch) changes only the actor input during optimization. The current observation, cube target, action, goal used by Q, value training, replay sampling and reward rule stay fixed. Evaluation uses unmodified observations and goals. There is no motion preference. The primary comparison uses the paired mean over 800k, 900k and 1M as above. Treatment and control mechanism checks use separate, identical diagnostic starts.

To reproduce from the prepared Tillicum directory, substitute the new training array ID for 574667 in the last command. The initial baseline diagnostic (574657) measured only full-arm rollout changes. The expanded rerun (574679) includes the pose-only and repeated-clean checks. The Tillicum treatment probe (574680) was cancelled before starting because of queue delays. The commands below reproduce the Tillicum protocol. The final paired comparison ran on Klone as described below.

```bash
sbatch -J chr-pose-only --array=1-8 -t 00:10:00 cubes.sh double arm-probe 574223 control
sbatch -t 02:30:00 --array=1-8 -J chr-arm-shuf cubes.sh double arm-shuffle
sbatch -J chr-pose-post --dependency=aftercorr:574667 --kill-on-invalid-dep=yes --array=1-8 -t 00:10:00 cubes.sh double arm-probe 574667 arm-shuffle
```

### Initial probe and early learning

The [probe records](results/arm_probes.json) include the original baseline and its expanded rerun on the same starts. Count each scene once. The expanded baseline reproduced the original full-arm outcome counts in every seed and task. All 80 unchanged repeats matched. Altering only the target pose changed success in 115 of 400 paired starts (65 losses and 50 gains). Replacing all 19 arm features changed 126 outcomes (74 losses and 52 gains). These changes establish sensitivity, including cases where the alternate pose helped.

At 100k, [shuffling](results/arm_shuffle_574667.csv) reached 27.50% versus 12.30% for the [matched controls](results/paired_574223.csv) and improved all eight seeds. The paired gain was 15.20 percentage points (95% paired t interval 10.88 to 19.52). The critic loss matched the baseline at all 160 logged seed/checkpoint pairs up to 100k. This checkpoint measures early learning only.

### Full-budget actor shuffling results

All eight training jobs completed successfully and saved their 1M checkpoints. All 1,600 logged training critic loss values matched the same-seed controls. Each evaluation uses 250 episodes per model. The [shuffle CSV](results/arm_shuffle_574667.csv) and [control rows](results/paired_574223.csv) retain task-level scores.

| Metric | Uniform GCIQL | Actor shuffle | Paired difference in pp | Seeds won / tied / lost |
| --- | ---: | ---: | ---: | ---: |
| 100k | 12.30% | 27.50% | +15.20 | 8 / 0 / 0 |
| 800k | 40.30% | 35.75% | −4.55 | 2 / 0 / 6 |
| 900k | 41.65% | 35.55% | −6.10 | 1 / 1 / 6 |
| 1M | 38.65% | 33.95% | −4.70 | 1 / 1 / 6 |
| Mean of last three | 40.20% | 35.08% | −5.12 | 1 / 0 / 7 |

The primary paired difference was −5.12 points (95% paired t interval −8.36 to −1.87, eight seeds). The two double pick-and-place tasks accounted for 4.62 points of the 5.12-point aggregate deficit. Their respective means fell from 54.50% to 43.75% and from 46.58% to 34.25%. The intervention combined pose, velocity, gripper opening and contact. It does not isolate which feature caused the early benefit or the late deficit. The checkpoints leave the crossover time between 100k and 800k unresolved.

### Intermediate checkpoints, 100k to 800k

Klone evaluated the saved checkpoints of both arms at every 100k updates from 100k to 800k: 128 checkpoints, 250 episodes each. Run as an array, [cpu_eval.sh](cpu_eval.sh) takes a file of checkpoint paths and evaluates the line given by the array index. With one checkpoint path and no array it behaves as before. Every checkpoint uses the same ten shard seeds (20261206–20261215) under the CPU reset protocol. The goal-stabilization draws are not pinned, so the unit of pairing remains the training seed. The [task-level scores](results/curve_klone.csv) record the Klone job of each evaluation.

| Updates | Uniform GCIQL | Actor shuffle | Paired difference in pp (95% CI) | Seeds won / tied / lost |
| --- | ---: | ---: | ---: | ---: |
| 100k | 12.05% | 28.00% | +15.95 (+13.08, +18.82) | 8 / 0 / 0 |
| 200k | 24.80% | 41.00% | +16.20 (+10.62, +21.78) | 8 / 0 / 0 |
| 300k | 32.30% | 40.75% | +8.45 (+1.87, +15.03) | 6 / 0 / 2 |
| 400k | 35.55% | 41.40% | +5.85 (−2.09, +13.79) | 5 / 0 / 3 |
| 500k | 39.75% | 41.40% | +1.65 (−1.50, +4.80) | 5 / 0 / 3 |
| 600k | 42.45% | 40.80% | −1.65 (−7.82, +4.52) | 3 / 0 / 5 |
| 700k | 41.80% | 39.50% | −2.30 (−8.20, +3.60) | 4 / 0 / 4 |
| 800k | 42.40% | 38.75% | −3.65 (−7.88, +0.58) | 1 / 1 / 6 |

Shuffling reached 41.00% at 200k and stayed between 38.75% and 41.40% through 800k. The control passed 39% at 500k and 42% at 600k. The paired difference excluded zero through 300k and changed sign between 500k and 600k. No later difference excludes zero under this evaluator. The plateau was already present at 200k, earlier than the 400k cutoff of `arm-warmup` below.

Shuffled runs at 700k and 800k averaged 1.95 pp below their own mean over 200k–600k (paired 95% t interval −4.32 to +0.43). A late decline is not established by these checkpoints. Under shuffling the two double pick-and-place tasks peaked at 56.2% (200k) and 44.8% (400k) and stood at 49.0% and 40.0% at 800k, against 60.0% and 47.2% for the control. Stack fell from 31.8% at 200k to 24.5% at 800k while the control rose from 12.5% to 22.5%. The task breakdowns are exploratory.

On identical checkpoints the Klone score minus the in-training Tillicum score was −0.25 pp for the control and +0.50 pp for shuffling at 100k, and +2.10 pp (−1.13 to +5.33) and +3.00 pp (−0.52 to +6.52) at 800k. Compare arms within one evaluator. The primary outcome remains the Tillicum mean over 800k, 900k and 1M. Klone did not re-evaluate 900k or 1M. These are the same eight training seeds and five official tasks as all earlier development, eight checkpoints were examined, and the intervals carry no multiplicity correction.

Copy each `params_N.pkl` and its `flags.json` from `runs/confirm-574223/seed-*/control` and `runs/confirm-574667/seed-*/arm-shuffle` on Tillicum to `curve/` in the Klone working directory, keeping the relative paths. Then, for each step, from that directory:

```bash
find curve/confirm-* -name 'params_400000.pkl' | sort > curve/lists/step_400000.txt
sbatch --array=1-16%8 -o curve/logs/%A_%a.log cpu_eval.sh curve/lists/step_400000.txt
```

Arrays 43900874 (400k), 43900970 (200k), 43901225 (600k), 43901838 (300k), 43902014 (500k) and the first five tasks of 43902204 (700k) ran on `cpu-g2-mem2x`. The STF CPU limit then held the rest, so 43902748 (700k, tasks 6–16), 43902749 (100k) and 43902750 (800k) ran the same script with `-p ckpt-all`. Recompute the table from the repository root:

```bash
python3 ogbench/paired.py control arm-shuffle ogbench/results/curve_klone.csv
```

### Paired endpoint diagnostics on Klone

Array 43900511 completed all eight CPU tasks on Klone. Each ran both 1M models for one seed on the same node with the [probe](arm_probe.py), using one CPU core and the pinned CPU environment. The inputs to the script were each training checkpoint and an output JSON path. Both arms used the same 400 paired starts and each passed 80 unchanged repeats. Use `klone_control` and `klone_arm-shuffle` in the [records](results/arm_probes.json) for this comparison.

| Diagnostic | Control | Actor shuffle |
| --- | ---: | ---: |
| Goal pose only, outcome flips | 114/400 (28.50%) | 75/400 (18.75%) |
| All goal-arm features, outcome flips | 122/400 (30.50%) | 90/400 (22.50%) |
| First-action RMSE, pose only | 0.04218 | 0.01323 |
| First-action RMSE, alternate cube goals | 0.01280 | 0.01226 |

The pose-only flip rate fell by 9.75 points. Clean-to-failed and failed-to-successful counts were 65 and 49 for the control, 40 and 35 for the treatment. The corresponding counts of failing in both variants were 186 and 230. Lower sensitivity can coexist with more failures. The original Tillicum control had 115 pose-only flips versus 114 on Klone. Keep the two runs separate. The primary task scores above come from the original Tillicum evaluations.

### Where does double pick-and-place fail?

The 400k checkpoints on Klone (array 43900874) scored 41.40% with arm shuffling and 35.55% without it across all five tasks, 250 episodes per seed and eight seeds per condition. The difference was +5.85 pp (paired 95% t interval −2.09 to +13.79, five seeds won). The CPU evaluation used its own reset protocol. Compare methods within this checkpoint. These observations guided the follow-up and do not select a new primary metric.

The [handoff probe](stage_probe.py) evaluates frozen actors on tasks 2 and 3. Each of eight training seeds has ten new starts per task. The six conditions share all 160 starts. Initial observations and goals are checked for equality. In each pair with the same initial policy the probe also checks that the first arrival step and cube ID match. A handoff happens once, on the action after either cube first comes within 4 cm of its observed target. This can happen while the gripper is still holding it. The environment supplies the final success flag. The controller uses only the observed cube positions and the input goal for switching.

The labels in the [episode records](results/stage_43901351.jsonl) denote the 1M uniform baseline (`control`), 1M shuffled policy (`shuffle`), and 400k shuffled policy (`early`). A `lost` event means that the first cube subsequently left its target region at least once, including episodes that recovered. The six rollouts per start are paired interventions, not independent observations.

To repeat one seed on a Klone CPU allocation, put both probe scripts in the working directory and supply the three corresponding checkpoint paths in order.

```bash
export PYTHONPATH="$PWD/upstream:$PWD/upstream/impls"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
env/bin/python3 -u stage_probe.py "$seed" "$control_1m" "$shuffle_1m" "$shuffle_400k" "stage-$seed.jsonl"
```

Klone array 43901351 completed all 960 rollouts. Each row uses the same 160 starts across two double pick-and-place tasks.

| Initial actor | After first arrival | Any cube arrived | Both succeeded | Success |
| --- | --- | ---: | ---: | ---: |
| Uniform 1M | Same | 137 | 76 | 47.50% |
| Uniform 1M | Shuffle 1M | 137 | 71 | 44.38% |
| Shuffle 1M | Same | 131 | 68 | 42.50% |
| Shuffle 1M | Uniform 1M | 131 | 76 | 47.50% |
| Shuffle 400k | Same | 137 | 89 | 55.63% |
| Shuffle 400k | Uniform 1M | 137 | 71 | 44.38% |

The 400k shuffled policy exceeded the 1M shuffled policy by 13.13 pp (paired 95% t interval +1.97 to +24.28) and the 1M uniform policy by 8.13 pp (−3.03 to +19.28). The latter comparison remains uncertain. For the 400k shuffled policy, handing off to uniform GCIQL lost 38 successes and recovered 20 on identical prefixes. That is a net loss of 11.25 pp (−21.43 to −1.07). The switch may interrupt a grasp. The probe cannot isolate the skill of moving the second cube. These exploratory intervals use eight seed differences without multiple-comparison correction. The two tasks and checkpoint were selected after inspecting earlier results. Do not substitute these scores for the five-task primary evaluation.

### Does the goal gripper reveal the order of manipulation?

The [order diagnostic](order_probe.py) uses the 100 validation episodes of Cube Double Play. It samples one same-trajectory future goal per valid start using the actor's uniform horizon rule. Of 100,000 pairs, 48,717 have both cubes displaced by more than 4 cm in the goal frame. Excluding 526 simultaneous first crossings leaves 48,191 pairs. The proxy predicts that the cube farther from the gripper in the future frame crossed 4 cm from its own initial position first. The comparison permutes gripper positions among examples in the same horizon bin 50 times. The intervals resample whole episodes 2,000 times, holding the sampled goals and permutation averages fixed.

| Future offset in trajectory steps | Pairs | Order accuracy | Permuted gripper | Difference in pp (95% bootstrap interval) |
| --- | ---: | ---: | ---: | ---: |
| 1–100 | 1,086 | 97.70% | 61.59% | +36.10 [34.03, 38.26] |
| 101–300 | 17,455 | 69.34% | 53.05% | +16.29 [14.22, 18.45] |
| Over 300 | 29,650 | 50.73% | 50.15% | +0.58 [−1.13, 2.41] |

The [measurements](results/order_probe.json) describe motion order on a selected subset of play data. They do not establish that the trained policy uses this cue, that other arm features are uninformative, or that the rule improves task success. The split at 300 is exploratory. The shortest bin is rare and especially selective. A zero contact reading alone did not erase the association (55.98% versus 51.07% after permutation).

Run from the OGBench experiment directory with the official validation file under `data/`.

```bash
python3 order_probe.py data/cube-double-play-v0-val.npz
```

### Proposed training comparisons

- `arm-horizon` samples the same random half-batch and donors as persistent shuffling. It replaces goal-arm features only for selected rows whose actor goal lies over 300 trajectory steps ahead. The cutoff applies to the replay trajectory throughout training. Only the actor loss uses the altered input.
- `arm-matched` permutes the eligibility mask within that half-batch. With the same batch and RNG this preserves the number of replacements and randomizes which selected rows receive them. Compare these modes to isolate the value of the horizon rule.
- `arm-warmup` uses persistent shuffling through optimizer update 400,000 and restores clean actor goals from update 400,001. This tests whether the benefit depends on training progress.

The launcher generated and compiled the job-local Python for all three variants and the original shuffle condition. The fresh-seed comparison below includes uniform GCIQL and persistent shuffling. Keep the mean across five tasks at 800k, 900k and 1M as the primary outcome. Report double pick-and-place separately as a diagnostic.

### Fresh-seed Cube Double training

Tillicum job 575185 checks all five conditions on seed 9 with ten updates, one evaluation episode and a checkpoint per condition. Job 575186 depends on successful completion of the entire smoke array. It restarts from scratch with eight paired training seeds (9–16). For array index i, the seed is 9 + floor(i / 5). The remainder selects the condition in the order below.

| Remainder | Condition | Role |
| --- | --- | --- |
| 0 | control | Uniform GCIQL |
| 1 | arm-shuffle | Persistent 50% actor goal-arm permutation |
| 2 | arm-horizon | Restrict replacements to offsets above 300 |
| 3 | arm-matched | Randomize which selected rows receive the same number of replacements |
| 4 | arm-warmup | Stop replacements after update 400,000 |

Each full run has 1M updates and evaluates 50 episodes per task at 100k, 800k, 900k and 1M. The primary comparison uses the mean of the last three evaluations across all five tasks. The first checkpoint measures early learning only. Compare horizon against matched to test selection, and against uniform and persistent shuffling to test performance. The warmup comparison tests timing separately. The runs share training seeds and environment reset seeds. The original evaluation code does not independently pin the goal-stabilization action draws, so the unit of pairing is the training seed.

The submitted copies are under `arm-confirm-v1` in the prepared Tillicum OGBench directory. The following commands reproduce the submissions from that directory. They create new jobs and consume STF credits.

```bash
cd /gpfs/projects/stf/cutecat/chr/ogbench/arm-confirm-v1
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
smoke=$(sbatch --parsable --export=ALL,OG_PYTHON="$OG_PYTHON" --array=0-4 --qos=debug -t 00:08:00 -J chr-arm-smoke cubes.sh double arm-confirm smoke)
sbatch --export=ALL,OG_PYTHON="$OG_PYTHON" --array=0-39 --dependency=afterok:${smoke%%;*} --kill-on-invalid-dep=yes -t 02:00:00 -J chr-arm-full cubes.sh double arm-confirm
```

### Original incomplete warmup comparison on fresh seeds

The [Tillicum evaluation records](results/arm_confirm_575186.csv) contain 155 of 160 expected rows for the original array. All 40 training logs reached 1M updates. Thirty-five jobs completed and five reached their two-hour limit before writing the 1M score. The timeouts affected shuffle, horizon and matched on seed 10, shuffle on seed 11, and uniform GCIQL on seed 12. All five have a saved 900k checkpoint. The launcher evaluates before saving at 1M.

| Evaluation | Paired seeds | Uniform | Warmup | Warmup minus uniform |
| --- | ---: | ---: | ---: | ---: |
| 800k and 900k mean | 8 | 39.33% | 43.20% | +3.88 pp |
| 1M only | 7 | 40.46% | 45.77% | +5.31 pp |
| 800k, 900k and 1M mean (primary) | 7 | 39.28% | 44.23% | +4.95 pp |

Warmup won all seven complete pairs on the primary metric (95% paired t interval +2.96 to +6.94 pp, unadjusted). Only seed 12 lacks a paired 1M score. Its mean over 800k and 900k favored uniform by 2.40 pp. Across all eight seeds warmup averaged 43.87% on the primary metric. Even if the missing uniform score were 100%, uniform would average at most 42.18%. This bounds the direction of the mean difference without imputing the missing evaluation.

### Completed Double and Triple comparisons

All five [Double retries](results/double_580914.csv) and all sixteen [Triple runs](results/triple_580921.csv) finished with exit code zero and a saved 1M checkpoint. The five retries reproduced all 1,000 logged sets of training and validation metrics, excluding timing. For Double, replace all four evaluations for each retried seed and condition in the [original array](results/arm_confirm_575186.csv) with its full retry. This gives 160 unique evaluations. Triple has 64. The original seven-pair analysis above is superseded.

The primary score averages five tasks at 800k, 900k and 1M, or 750 rollouts per seed. Differences and two-sided 95% paired t intervals use eight training seeds, with no multiplicity correction. The intervals describe variability across seeds. They do not treat the 6,000 rollouts per condition as independent training runs.

| Environment | Uniform GCIQL | Arm Warmup | Difference in pp (95% CI) | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| Cube Double | 39.88% | 43.87% | +3.98 [1.15, 6.82] | 7 / 0 / 1 |
| Cube Triple | 2.65% | 6.48% | +3.83 [2.42, 5.24] | 8 / 0 / 0 |

At 1M alone the scores were 41.15% and 45.20% on Double, and 3.10% and 7.50% on Triple. Keeping the original Double evaluations wherever available and filling only missing scores gives a similar warmup difference of +3.93 pp.

On Double the count-matched random control scored 44.55%, persistent shuffling 42.48%, and horizon selection 38.77%. Warmup minus count-matched was −0.68 pp [−2.61, +1.25]. Warmup minus persistent was +1.38 pp [−2.41, +5.18]. The comparison supports an improvement over uniform GCIQL. It does not establish that the 400k cutoff is necessary. Triple tested only warmup and uniform GCIQL.

#### Which Triple tasks improved?

| Task | Uniform successes / 1,200 | Warmup successes / 1,200 | Difference in pp |
| --- | ---: | ---: | ---: |
| Single pick-and-place | 144 | 354 | +17.50 |
| Triple pick-and-place | 13 | 19 | +0.50 |
| Pick-and-place from stack | 1 | 11 | +0.83 |
| Cycle | 0 | 1 | +0.08 |
| Stack | 1 | 4 | +0.25 |

The gain transferred to the Triple benchmark, with 210 of the 230 extra successes (91.3%) coming from single pick-and-place. Across the remaining four tasks the scores were 15/4,800 (0.31%) and 35/4,800 (0.73%). The paired difference of +0.42 pp [−0.07, +0.90] remains inconclusive. Triple pick-and-place itself improved in two seeds, tied in two and declined in four. These exploratory task breakdowns do not establish reliable multi-object planning.

### Double retries and Triple transfer

Array 580914 reruns exactly indices 6, 7, 8, 11 and 15 from 575186. The original launcher and data are unchanged. Each retry starts at update one with the original seed and a three-hour limit. Restoring the 900k model alone would omit the NumPy sampler state. Keep the original records and use the full replacement run for each affected condition, without selecting the higher score or counting the seed twice. Compare logged training losses through 1M to check replay of the original optimization. Simulation success may differ because the goal-stabilization actions are not individually seeded.

Cube Triple tests transfer of the training rule. Both policies train from scratch on `cube-triple-play-v0` with GCIQL and alpha 1.0. Array 580920 checks both conditions for ten updates and one rollout each. Array 580921 uses eight seeds (9 through 16), with even and odd indices for uniform and warmup respectively. The seed is 9 plus the integer quotient of the index divided by two. The first 19 goal features describe the arm in both environments. Warmup permutes those features among half of each actor batch through update 400,000. All three cubes retain their goal features. There is no tuning on Triple.

Each policy runs 1M updates. Save every 100k before evaluation and evaluate at 100k, 800k, 900k and 1M using 50 episodes per task across five tasks. The primary estimate is the paired difference between the per-seed means of the last three evaluations. Examine individual tasks as a secondary check because success is rare. The 100k score is an early diagnostic. The training and evaluation reset seeds match within each pair, with the same stabilization caveat as on Double.

The commands below create new jobs using STF credits. The original Double launcher is frozen in `arm-confirm-v1`. The Triple launcher is in `triple-warmup-v1`. Both use the prepared data and environment.

```bash
cd /gpfs/projects/stf/cutecat/chr/ogbench/arm-confirm-v1
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
retry=$(sbatch --parsable --export=ALL,OG_PYTHON="$OG_PYTHON" --array=6-8,11,15 -t 03:00:00 -J chr-dbl-rerun cubes.sh double arm-confirm)
cd ../triple-warmup-v1
smoke=$(sbatch --parsable --export=ALL,OG_PYTHON="$OG_PYTHON" --array=0-1 --qos=debug -t 00:08:00 -J chr-tri-check cubes.sh triple arm-confirm smoke)
sbatch --export=ALL,OG_PYTHON="$OG_PYTHON" --array=0-15 --dependency=afterok:${smoke%%;*},after:${retry%%;*} --kill-on-invalid-dep=yes -t 04:00:00 -J chr-tri-pair cubes.sh triple arm-confirm
```

### Object-only actor goal control on Double

Merging the four completed retries into array 575186, every condition that randomizes goal-arm features beats uniform GCIQL on the primary metric over seven complete pairs: matched +5.66 pp (7 wins), warmup +4.95 pp (7 wins), shuffle +4.29 pp (5 wins). Horizon is −1.05 pp (3 wins). Seed 12 still lacks its uniform 1M score; retry index 15 supplies it.

`arm-drop` asks whether the gain only reflects that the actor should ignore the goal arm. It sets the first 19 actor goal features to zero for every row in training and in `sample_actions`, so the actor never sees them at evaluation either. The value function and critic keep the full goal, as in the other conditions. OGBench's `-oraclerep` Cube variants use only the cube positions as the goal for all networks, so this control is the actor-only analogue of that benchmark option.

The launcher accepts `ARM_CONDITIONS` to replace the Double condition list. With `arm-drop` alone, array index i trains seed 9 + i, so the runs pair by seed with the uniform runs in 575186 and use the same evaluation reset seeds. They come from a separate array, not the original job. Smoke job 581870 completed ten updates and one evaluation episode. Array 581930 trains seeds 9–16 for 1M updates with a three-hour limit.

```bash
cd /gpfs/projects/stf/cutecat/chr/ogbench/arm-drop-v1
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
sbatch --export=ALL,OG_PYTHON="$OG_PYTHON",ARM_CONDITIONS=arm-drop --array=0 --qos=debug -t 00:08:00 -J chr-drop-smoke cubes.sh double arm-confirm smoke
sbatch --export=ALL,OG_PYTHON="$OG_PYTHON",ARM_CONDITIONS=arm-drop --array=0-7 -t 03:00:00 -J chr-arm-drop cubes.sh double arm-confirm
```

All eight arm-drop jobs completed in 1h19m–1h23m with saved 1M checkpoints. Their [evaluation records](results/arm_drop_581930.csv) pair by seed with the merged Double records above (original array with the five full retries substituted).

| Condition | 100k | Primary (800k–1M) | Minus uniform, pp (95% CI) | Wins |
| --- | ---: | ---: | ---: | ---: |
| Uniform GCIQL | 11.80% | 39.88% | — | — |
| Arm-drop | 35.25% | 38.35% | −1.53 [−6.85, +3.79] | 3 / 8 |
| Count-matched random | 22.40% | 44.55% | +4.67 [+1.89, +7.44] | 7 / 8 |
| Arm warmup | 32.65% | 43.87% | +3.98 [+1.15, +6.82] | 7 / 8 |

Hiding the goal arm from the actor gave the fastest early learning but stopped improving: 37.95%, 38.30% and 38.80% at 800k, 900k and 1M. Count-matched exceeded arm-drop by +6.20 pp [+0.03, +12.37] (7 wins) and warmup by +5.52 pp [+0.11, +10.93] (6 wins). The late gain therefore does not come from ignoring the goal arm; the randomized conditions keep arm information available to part of each batch. Arm-drop's largest primary-metric deficit was on the second double pick-and-place task (39.2% versus 48.1% for uniform). The intervals are unadjusted and arm-drop was added after the other conditions had been seen.

### Oracle goal representation on Double

The `oraclerep` arm trains and evaluates uniform GCIQL on `cube-double-play-oraclerep-v0`: the same data, with the goal for actor, critic and value reduced to the cube positions by OGBench. It answers whether the benchmark's own object-only goal already gives the randomized conditions' gain. Seeds 9–16 pair with the arrays above. The bundled `impls` load the oracle goals into the dataset but still sample goals from full observations, and GCIQL sizes its goal inputs from an observation. The launcher therefore writes job-local copies of `utils/datasets.py`, taking `GCDataset` value and actor goals from `oracle_reps`, and of `agents/gciql.py`, sizing the example goal to three coordinates per cube. Smokes 582496 and 582515 failed on these two shape mismatches before training. Their dependent arrays were cancelled. Smoke 582532 completed ten updates and one evaluation episode on `cube-double-play-oraclerep-v0`, and array 582533 trains the eight seeds.

```bash
cd /gpfs/projects/stf/cutecat/chr/ogbench/oraclerep-v1
export OG_PYTHON=/gpfs/projects/stf/cutecat/cooking/env/bin/python3
sbatch --export=ALL,OG_PYTHON="$OG_PYTHON",ARM_CONDITIONS=oraclerep --array=0 --qos=debug -t 00:08:00 -J chr-orc-smoke cubes.sh double arm-confirm smoke
sbatch --export=ALL,OG_PYTHON="$OG_PYTHON",ARM_CONDITIONS=oraclerep --array=0-7 --dependency=afterok:<smoke id> --kill-on-invalid-dep=yes -t 03:00:00 -J chr-oraclerep cubes.sh double arm-confirm
```

All eight oraclerep jobs completed in 1h09m–1h19m with saved 1M checkpoints. The [evaluation records](results/oraclerep_582533.csv) pair by seed with the other Double arrays.

| Condition | 100k | 800k | 900k | 1M | Primary (800k–1M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform GCIQL | 11.80% | 38.15% | 40.35% | 41.15% | 39.88% |
| Arm-drop | 35.25% | 37.95% | 38.30% | 38.80% | 38.35% |
| Count-matched random | 22.40% | 44.80% | 43.25% | 45.60% | 44.55% |
| Arm warmup | 32.65% | 43.40% | 43.00% | 45.20% | 43.87% |
| Oraclerep | 57.95% | 62.40% | 62.90% | 63.70% | 63.00% |

Oraclerep exceeded uniform GCIQL by +23.12 pp [+18.76, +27.47], count-matched by +18.45 pp [+15.02, +21.88] and warmup by +19.13 pp [+16.09, +22.18], winning all eight seeds in each comparison. It led on every task, including the second double pick-and-place (85.0% versus 48.1% for uniform) and stack (47.9% versus 26.2%). Randomizing goal-arm features closed about a fifth of the gap between uniform GCIQL and the oracle goal. Both need the same prior knowledge of which goal features describe the arm, so the randomized conditions are not competitive with this benchmark option. The arm-randomization line ends here. [GOAL_CONTROLS.md](GOAL_CONTROLS.md) follows up on which network needs the full goal.
