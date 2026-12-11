# Cube Triple controllable goal distractors

This is a paired development screen on seeds 9–12. Its registration is in [GOAL_CONTROLS.md](GOAL_CONTROLS.md#controllable-versus-uncontrollable-goal-distractors). The comparison uses the same width-49 actor and critics on both sides. Evaluation goals pair across conditions and full robot state remains in current observations.

## Portable bundle

Extract both parts into the same parent directory on an already available Linux CUDA host. Run the pinned environment and data setup in `goal-learning-gpu/PORTABLE_GPU.md`. The study uses only the verified Cube Triple play training and validation files. The supplement shares the pinned upstream source, learner patch and launcher with the base archive.

```bash
tar -xzf ogbench/goal-learning-gpu.tar.gz
tar -xzf ogbench/goal-distractors-addon.tar.gz
cd goal-learning-gpu
export BUNDLE="$PWD" DATA="$PWD/data" WORK="$PWD/runs-distractor"
export PYTHONPATH="$BUNDLE/upstream/impls:$BUNDLE/upstream" OGBENCH_DATA_DIR="$DATA"
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest -v test_goal_distractors
python3 distractor_study.py portable --data "$DATA" --work "$WORK" --platform private-host --profile full-gpu
```

Choose the actual platform and GPU profile at launch. Keep every element on the same platform, GPU model and profile. The portable command verifies both downloaded files, runs the preregistered validation, trains eight elements sequentially and restores their 1M checkpoints for analysis. It reuses completed runs and stops for inspection if a previous element is incomplete. The full dataset hashes and validation-source hash are stored with the results. No scheduler is required.

For manual parallel execution, run the validation command once. Each element index 0–7 has one owner. Indices 0/1 correspond to seed 9, 2/3 to 10, 4/5 to 11, and 6/7 to 12. Even indices use own actions and odd indices use donor actions. Use `CUDA_VISIBLE_DEVICES` and host CPU affinity to assign workers, then run the final report once all eight elements have completed.

```bash
python3 distractor_study.py validate --data "$DATA" --work "$WORK"
python3 distractor_study.py element --index 0 --data "$DATA" --work "$WORK" --platform private-host --profile full-gpu
python3 distractor_study.py report --data "$DATA" --work "$WORK"
```

## Outputs

`results/distractor_validation.json` contains three training scales, donor wrap counts, validation partial R², marginal means and standard deviations, lag correlations, and evaluation goal bounds. A failed validation gate blocks every training element.

`results/distractor_checkpoints.csv` contains the four evaluations for every seed and condition. `results/distractor_seed_tasks.csv` contains the primary endpoint and five task scores with hardware provenance. `results/distractor_gradients.csv` contains per-seed goal gradient norms, ratios, cosine alignment and coverage. `results/distractor_decision.json` records the primary and mechanism decisions, paired differences and intervals. The performance threshold is applied to integer rollout counts before rounding. The secondary reading uses the separate width-46 arm-drop-both reference of 28.90%. The JSON includes the attraction/dilution reading, the two gradient ratios side by side for every seed, their means, and the uncontrollable z gradient as a percentage of the cube gradient.
