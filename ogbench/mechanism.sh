#!/bin/bash
#SBATCH -A stf
#SBATCH -p gpu-h200-mig
#SBATCH --qos=normal
#SBATCH --gpus=1
#SBATCH -c 1
#SBATCH --mem=18G
#SBATCH -o logs/mechanism-%A_%a.log
set -euo pipefail
export PYTHONPATH="$PWD/upstream/impls:$PWD/upstream:$PWD/support:$PWD/extra"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export OGBENCH_DATA_DIR="$PWD/data"
if [[ "$1" == rollout ]]; then
    export JAX_PLATFORMS=cpu
    exec /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -Bu mechanism.py rollout "$SLURM_ARRAY_TASK_ID"
elif [[ "$1" == ordering ]]; then
    exec /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -Bu crl_ordering.py "$2"
else
    exec /gpfs/projects/stf/cutecat/cooking/env/bin/python3 -Bu mechanism.py offline "$2"
fi
