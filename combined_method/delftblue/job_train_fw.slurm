#!/bin/bash
#SBATCH --job-name=fm-train-fw
#SBATCH --partition=compute
#SBATCH --account=innovation
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3900M
#SBATCH --array=0-1
#SBATCH --output=logs/%x-%A_%a.out
# One model for UC1-UC4 + Far West (allfw) and the Far West single-task control (fw1).
# The single-task models of UC1-UC4 are reused from job_train.slurm (same folders).
# Quick version: sbatch --export=ALL,QUICK=1 delftblue/job_train_fw.slurm
source delftblue/common.sh
SETS=(allfw fw1)
T=${SETS[$SLURM_ARRAY_TASK_ID]}
EXTRA=""
[ "${QUICK:-0}" = "1" ] && EXTRA="--set QUICK=1"
[ "${EARLY:-0}" = "1" ] && EXTRA="$EXTRA --set EARLY=1"      # early stopping on a validation fold
python run_methods_ext.py --method mt --set TASKS=$T --set THREADS=4 $EXTRA --workers 2
