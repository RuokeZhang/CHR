#!/bin/bash
#SBATCH -A stf
#SBATCH -p gpu-h200-mig
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH -c 1
#SBATCH --mem=18G
#SBATCH -t 00:25:00
#SBATCH --array=0-3
#SBATCH -o logs/direction-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/upstream/impls:$PWD/upstream:$PWD/support:$PWD/extra"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 OGBENCH_DATA_DIR="$PWD/data"
if [[ "${1:-}" == across-learners ]]; then
    learners=(crl crl gcivl)
    environments=(triple scene triple)
    exec /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -Bu directed_response.py "${environments[$SLURM_ARRAY_TASK_ID]}" --learner "${learners[$SLURM_ARRAY_TASK_ID]}"
fi
environments=(triple double scene puzzle-4x4)
exec /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -Bu directed_response.py "${environments[$SLURM_ARRAY_TASK_ID]}"
