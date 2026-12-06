#!/bin/bash
#SBATCH -A stf
#SBATCH -p gpu-h200-mig
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH -c 1
#SBATCH --mem=28G
#SBATCH -t 04:00:00
#SBATCH -J chr-cube
#SBATCH -o logs/cube-%j.log
set -euo pipefail
root="$PWD"
export PYTHONPATH="$root/upstream:$root/support:$root/extra"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled TQDM_DISABLE=1
export OGBENCH_DATA_DIR="$root/data" PYTHONDONTWRITEBYTECODE=1
runner="${OG_PYTHON:-$root/../../cooking/env/bin/python3}"
cd "$root/upstream/impls"
case "$1" in
    double|triple) cube="$1";;
    *) exit 2;;
esac
dataset="cube-$cube-play-v0"
for suffix in "" "-val"; do
    test -s "$OGBENCH_DATA_DIR/$dataset$suffix.npz"
done
echo "Starting $dataset on $(hostname) at $(date +%Y-%m-%dT%H:%M:%S%z)"
"$runner" -u -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu"'
args=(--train_steps=1000000 --eval_episodes=50 --eval_interval=100000 --save_interval=100000)
entry=main.py
case "${2:-full}" in
    full) ;;
    smoke) args=(--train_steps=10 --log_interval=10 --eval_tasks=1 --eval_episodes=1 --save_interval=10) ;;
    screen)
        args=(--train_steps=100000 --eval_tasks=5 --eval_episodes=10 --eval_interval=100000 --save_interval=100000)
        # Skip the expensive step-one rollout only in a job-local copy.
        entry="$root/runs/$SLURM_JOB_ID/main.py"
        mkdir -p "$(dirname "$entry")"
        grep -Fq 'if i == 1 or i % FLAGS.eval_interval == 0:' main.py
        sed 's/if i == 1 or i % FLAGS.eval_interval == 0:/if i % FLAGS.eval_interval == 0:/' main.py > "$entry"
        export PYTHONPATH="$PWD:$PYTHONPATH"
        ;;
    *) exit 2;;
esac
"$runner" -u "$entry" --env_name="$dataset" --agent=agents/gciql.py --agent.alpha=1.0 \
    --seed="${SEED:-0}" --video_episodes=0 --save_dir="$root/runs/$SLURM_JOB_ID" \
    --run_group="$cube" "${args[@]}"
