#!/bin/bash
#SBATCH --job-name=fm-eval
#SBATCH --partition=compute
#SBATCH --account=innovation      # <- your project account (sacctmgr show assoc user=$USER format=account)
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7800M
#SBATCH --output=logs/%x-%A_%a.out
# Stage "eval" of final_method: one job of  python run.py list eval  per array task (FM_ONLY selects experiments).
source delftblue/common.sh
python run.py job eval ${SLURM_ARRAY_TASK_ID:-0} --only "${FM_ONLY:-}"
