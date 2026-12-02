#!/bin/bash
#SBATCH --job-name=fm-dec
#SBATCH --partition=compute
#SBATCH --account=innovation
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3900M
#SBATCH --array=0-7
#SBATCH --output=logs/%x-%A_%a.out
# Per-element decisions for metrics_ext.py. No training: the graph models' probabilities are cached (probs.pkl).
#   task 0      the original method on UC1-UC4 (Far West has them already)
#   tasks 1-7   decode the early-stopping graph models again, now saving every element's state
source delftblue/common.sh
SETS=(base all allfw uc1 uc2 uc3 uc4 fw1)
T=${SETS[$SLURM_ARRAY_TASK_ID]}
if [ "$T" = "base" ]; then
    python run_methods_ext.py --method base --workers 8
else
    python run_methods_ext.py --method mt --set TASKS=$T --set EARLY=1 --set THREADS=4 --tag dec --workers 4
fi
