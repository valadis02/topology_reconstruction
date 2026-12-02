#!/bin/bash
#SBATCH --job-name=fm-train
#SBATCH --partition=compute
#SBATCH --account=innovation      # <- your project account
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3900M
#SBATCH --array=0-4
#SBATCH --output=logs/%x-%A_%a.out
# Step 2: one multi-task model (all four use cases) and the four single-task controls, as a job array.
# Quick feasibility version:  sbatch --export=ALL,QUICK=1 delftblue/job_train.slurm
source delftblue/common.sh
SETS=(all uc1 uc2 uc3 uc4)
T=${SETS[$SLURM_ARRAY_TASK_ID]}
EXTRA=""
[ "${QUICK:-0}" = "1" ] && EXTRA="--set QUICK=1"
[ "${EARLY:-0}" = "1" ] && EXTRA="$EXTRA --set EARLY=1"      # early stopping on a validation fold
python run_methods_ext.py --method mt --set TASKS=$T --set THREADS=4 $EXTRA --workers 2
