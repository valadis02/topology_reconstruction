#!/bin/bash
#SBATCH --job-name=fm-train-lv
#SBATCH --partition=compute
#SBATCH --account=innovation
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3900M
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
# UC1-UC3 only (UC4 data not ready): one multi-task model and three single-task controls.
source delftblue/common.sh
SETS=(uc1,uc2,uc3 uc1 uc2 uc3)
T=${SETS[$SLURM_ARRAY_TASK_ID]}
EXTRA=""
[ "${QUICK:-0}" = "1" ] && EXTRA="--set QUICK=1"
[ "${EARLY:-0}" = "1" ] && EXTRA="$EXTRA --set EARLY=1"      # early stopping on a validation fold
python run_methods_ext.py --method mt --set TASKS=$T --set THREADS=4 $EXTRA --workers 2
