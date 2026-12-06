#!/bin/bash
#SBATCH -A stf
#SBATCH -p cpu-g2-mem2x,compute-hugemem,compute
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:15:00
#SBATCH -J chr-cpu-prep
#SBATCH -o prep-%j.log
set -eu
export UV_CACHE_DIR="$PWD/cache" UV_PYTHON_INSTALL_DIR="$PWD/py" UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=2
uv venv --python 3.12 --system-certs env
uv pip install --system-certs --python env/bin/python3 jax==0.5.3 jaxlib==0.5.3 flax==0.10.6 optax==0.2.9 chex==0.1.89 distrax==0.1.5 tensorflow-probability==0.25.0 numpy==2.2.6 scipy==1.15.3 'setuptools<81' mujoco==3.3.7 dm-control==1.0.34 gymnasium==1.1.1 ml-collections tqdm
