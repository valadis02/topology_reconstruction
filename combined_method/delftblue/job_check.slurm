#!/bin/bash
#SBATCH --job-name=fm-check
#SBATCH --partition=compute
#SBATCH --account=innovation      # <- your project account (check: sacctmgr show assoc user=$USER)
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=2G
#SBATCH --output=logs/%x-%j.out
# Step 0: self-tests on synthetic graphs (no data needed). Must print "smoke test OK" twice.
source delftblue/common.sh
python simbench/exp_gnn_torch_lv_ext.py smoke
python simbench/exp_multitask_ext.py smoke
python -c "import simbench, pandapower; print('simbench', simbench.__version__)"
