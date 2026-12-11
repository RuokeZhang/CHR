# Portable GPU confirmation runs

This bundle targets Linux x86-64, Python 3.12 and one or more NVIDIA GPUs with a CUDA 12-compatible driver. It includes OGBench commit `6eda27402c69681cfe584cc9f3a3fe2a24ec9163`, the study patches, pinned learner dependencies, validation checks, a standalone launcher and a result collector. It does not provision cloud resources. The official compressed datasets are downloaded separately and shared by all workers.

## Prepare one host

From the repository root extract the release archive. On the rented host the release archive alone is sufficient. Choose a persistent filesystem for datasets, runs and exports.

```bash
tar -xzf ogbench/goal-learning-gpu.tar.gz
cd goal-learning-gpu
export BUNDLE="$PWD"
export DATA="$BUNDLE/data"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r portable-requirements.txt
python3 portable_setup.py --data-dir "$DATA"
python3 portable_setup.py --verify-only --data-dir "$DATA"
export PYTHONPATH="$BUNDLE/upstream/impls:$BUNDLE/upstream"
export OGBENCH_DATA_DIR="$DATA" MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest test_crl_report test_refined_report test_portable
python3 -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
```

The data verifier checks the SHA-256 of all eight official compressed play NPZs (Double, Triple, Scene and Puzzle 4×4, train and validation). It refuses a mismatched existing file. The source archive is verified before extraction. The two Tillicum source adaptations disable online W&B logging and select the data directory via OGBENCH_DATA_DIR. The job-local patches implement goal routing, the fixed evaluation schedule and seeded resets. Current observations always retain their full width. Keep the original pinned source archive so later restores can be verified. With a pre-populated data directory use `--data-dir /absolute/path` with the same path at setup and launch.

## Run an assigned tier

Use a dedicated work directory per study. Refined Tier 3 covers 128 GCIVL runs on seeds 33–40. CRL Tier 2 covers 48 runs on Double and Puzzle on seeds 41–48. CRL Tier 1 covers 48 runs on Triple and Scene on Tillicum. Preserve the site identifier and device type over the life of a tier.

```bash
python3 portable_run.py refined 3 --work "$BUNDLE/refined-runs" --data-dir "$DATA" --platform rental-site-A --gpus 0 --jobs-per-gpu 2 --cpu-workers 2 --cpus-per-job 2 --dry-run
python3 portable_run.py refined 3 --work "$BUNDLE/refined-runs" --data-dir "$DATA" --platform rental-site-A --gpus 0 --jobs-per-gpu 2 --cpu-workers 2 --cpus-per-job 2
python3 portable_run.py crl 2 --work "$BUNDLE/crl-runs" --data-dir "$DATA" --platform rental-site-A --gpus 0 --jobs-per-gpu 2 --cpu-workers 2 --cpus-per-job 2
```

The examples use two simultaneous training processes on GPU 0 and two dedicated CPU cores per worker. Choose concurrency that fits available memory. Multiple identical GPUs can be listed as `--gpus 0,1`. The number of slots is bounded by GPU processes per device, CPU worker count and process CPU affinity. The launcher uses Linux taskset and binds each process to its own CPU set. For a MIG slice, provide its device ID and actual `--gpu-profile` (for example `1g.18gb`). Full devices default to `full`. Give separate hosts their genuine platform labels. Avoid overlapping invocations on the same GPU allocation.

The launcher verifies inputs, runs raw-field and recording-network checks, and runs one 10-update, one-rollout smoke for each condition. Each full tier starts only after all its smokes pass. Use `--smoke-only` to stop there. All full runs use default compilation. CPU MuJoCo evaluation stays at 50 episodes for each of five tasks at 100k, 800k, 900k and 1M. One session lock coordinates concurrent launches into each work directory. Restart with the same command after interruption. Valid completed runs are reused and incomplete files are moved aside before a fresh attempt. Keep checkpoints and logs on persistent disk.

## Collect and combine

```bash
python3 portable_collect.py tier refined 3 --work "$BUNDLE/refined-runs" --output "$BUNDLE/export/refined3"
python3 portable_collect.py tier crl 2 --work "$BUNDLE/crl-runs" --output "$BUNDLE/export/crl2"
```

The same collector accepts completed Tillicum work directories. It verifies flags, final checkpoints, all four evaluations, actual platform/GPU model/profile and per-run completion. Local standalone evidence needs no Slurm commands. It hashes every final checkpoint and the exported CSVs. Copy each complete export directory to the analysis host. Preserve final checkpoints for mechanism diagnostics. Within-tier changes of platform, model or GPU profile cause a hard failure. The combined analysis expects unique complete tiers and retains every registered secondary comparison.

```bash
python3 portable_collect.py combine refined --exports export/refined1 export/refined2 export/refined3 --output export/refined-all
python3 portable_collect.py combine crl --exports export/crl1 export/crl2 --refined-exports export/refined1 export/refined2 export/refined3 --output export/crl-all
```

For the CRL mechanism check, run the following in the completed CRL Tier 1 directory. The results use archived validation actions and mean raw bilinear logits, with the GCIQL temporal diagnostic's held-out starts and pair definitions. The archived GCIQL tables are included under the bundle's results directory.

```bash
cd "$BUNDLE/crl-runs"
export PYTHONPATH="$BUNDLE/upstream/impls:$BUNDLE/upstream"
JAX_PLATFORMS=cpu python3 "$BUNDLE/crl_ordering.py" triple
JAX_PLATFORMS=cpu python3 "$BUNDLE/crl_ordering.py" scene
```

For independent reproduction of the mask check, run `bash test_crl_goals.sh` from a prepared work directory with a data symlink and the environment above. The script also exercises GCIQL and GCIVL. The bundled analysis tests use synthetic fixtures and do not consume GPU credit.

## Triple current-goal development screen

After preparing the pinned bundle, use one dedicated Linux GPU and a fresh work directory. Run the two original conditions and their current-goal ablations on the same device. The standalone entry point uses seeds 9–12, all four evaluations and a complete four-condition report. It runs serially on the visible GPU. Set the platform identifier and GPU profile to the actual deployment values.

```bash
CUDA_VISIBLE_DEVICES=0 python3 -B "$BUNDLE/nocur_screen.py" portable --work "$BUNDLE/work-nocur" --data-dir "$DATA" --platform "$STUDY_PLATFORM" --gpu-profile "$GPU_PROFILE"
```

The report, per-seed task scores and decision are written under `work-nocur/results`. The Tillicum archival controls are valid comparators only after checking that the platform and flags match.

## Cube Triple distractors

The base archive includes both width-49 variants, validation, checkpoint analysis and [the standalone run instructions](DISTRACTORS.md).
