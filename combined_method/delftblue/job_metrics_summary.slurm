#!/bin/bash
#SBATCH --job-name=fm-metrics
#SBATCH --partition=compute
#SBATCH --account=innovation
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=logs/%x-%j.out
# Metrics beyond accuracy (correction rate, introduced errors, change precision, exact topology, F1, MCC, Brier, AUC,
# inspection) for UC1-UC4 and Far West; early-stopping graph models vs the original method.
source delftblue/common.sh
python run_methods_ext.py --method metrics --set EARLY=1 | tee $CM_WORK/metrics_es.txt
