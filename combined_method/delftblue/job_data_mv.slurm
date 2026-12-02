#!/bin/bash
#SBATCH --job-name=fm-data-mv
#SBATCH --partition=compute
#SBATCH --account=innovation
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=logs/%x-%j.out
# UC4 only: MV power flow, original UC4 baseline and uc4_cache_month.pkl (LV data are not touched).
source delftblue/common.sh
python run_all_ext.py --stage mv_uc4_80 --workers ${SLURM_CPUS_PER_TASK:-16}
ls -la $CM_WORK/mv_doc80/simbench/uc4_cache*.pkl
