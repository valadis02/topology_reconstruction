#!/bin/bash
#SBATCH --job-name=fm-summary
#SBATCH --partition=compute
#SBATCH --account=innovation      # <- your project account
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=logs/%x-%j.out
# Step 3: the result table (multi-task vs single-task vs original method, per use case).
# Quick version: sbatch --export=ALL,QUICK=1 ...   early stopping: --export=ALL,EARLY=1
source delftblue/common.sh
EXTRA=""
[ "${QUICK:-0}" = "1" ] && EXTRA="--set QUICK=1"
[ "${EARLY:-0}" = "1" ] && EXTRA="$EXTRA --set EARLY=1"      # early stopping on a validation fold
python run_methods_ext.py --method mt --summary $EXTRA | tee $CM_WORK/fm_summary$( [ "${QUICK:-0}" = "1" ] && echo _quick )$( [ "${EARLY:-0}" = "1" ] && echo _es ).txt
