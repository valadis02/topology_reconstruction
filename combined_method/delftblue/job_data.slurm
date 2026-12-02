#!/bin/bash
#SBATCH --job-name=fm-data
#SBATCH --partition=compute
#SBATCH --account=innovation      # <- your project account
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=logs/%x-%j.out
# Step 1: simulated data, original baselines and the caches of the four use cases (80% correct documentation).
# Every step skips what is already done, so the job can simply be resubmitted after a time-out.
source delftblue/common.sh
W=${SLURM_CPUS_PER_TASK:-16}
python run_all_ext.py --stage lv_uc1_80 --workers $W     # LV power flow, UC1 features + random-forest baseline
python run_methods_ext.py --method uc2                   # UC2 baseline + uc2_cache_month.pkl
python run_methods_ext.py --method uc3                   # UC3 baseline + uc3_cache_month.pkl
python run_all_ext.py --stage mv_uc4_80 --workers $W     # MV power flow, UC4 baseline + uc4_cache_month.pkl
ls -la $CM_WORK/lv_doc80/simbench/*cache*.pkl $CM_WORK/mv_doc80/simbench/uc4_cache*.pkl
