#!/bin/bash
# One-time setup on a DelftBlue LOGIN node (compute nodes have no internet).
#   bash combined_method/delftblue/setup_env.sh
# Creates a conda environment in /scratch (home quota is small) with the pinned packages + CPU torch.
set -e
module load miniforge3
ENV=/scratch/$USER/envs/enertef
conda create -y -p $ENV python=3.13
eval "$(conda shell.bash hook)"; conda activate $ENV
HERE=$(cd "$(dirname "$0")/.." && pwd)            # combined_method/
pip install -r $HERE/requirements.txt || pip install numpy pandas scipy scikit-learn networkx pandapower simbench numba
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -c "import simbench, pandapower, torch, sklearn; print('ok', torch.__version__)"
echo "environment ready: $ENV"
