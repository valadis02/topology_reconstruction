#!/bin/bash
#SBATCH --job-name=fm-tables
#SBATCH --partition=compute
#SBATCH --account=innovation      # <- your project account (sacctmgr show assoc user=$USER format=account)
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=logs/%x-%A_%a.out
# Stage "tables" of final_method: one job of  python run.py list tables  per array task (FM_ONLY selects experiments).
source delftblue/common.sh
python run.py job tables ${SLURM_ARRAY_TASK_ID:-0} --only "${FM_ONLY:-}"
