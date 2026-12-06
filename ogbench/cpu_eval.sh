#!/bin/bash
#SBATCH -A stf
#SBATCH -p cpu-g2-mem2x
#SBATCH --ntasks=10
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=3G
#SBATCH -t 00:12:00
#SBATCH -J chr-eval
#SBATCH -o cpu-%j.log
set -euo pipefail
export JAX_PLATFORMS=cpu TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/upstream:$PWD/upstream/impls"
mkdir -p "metrics/$SLURM_JOB_ID"
srun --kill-on-bad-exit=1 --cpu-bind=cores env/bin/python3 -u cpu_eval.py "$1"
