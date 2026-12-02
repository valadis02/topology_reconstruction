#!/bin/bash
#SBATCH --job-name=fm-data-fw
#SBATCH --partition=compute
#SBATCH --account=innovation
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3900M
#SBATCH --output=logs/%x-%j.out
# Far West (transmission, ACTIVSg2000 area 1), use case 1, 80%: hourly AC power flow for a month per configuration,
# original baseline and fw_cache_month.pkl. Needs the TAMU inputs in far_west/data (README_DELFTBLUE.md, Far West).
source delftblue/common.sh
python run_all_ext.py --stage far_west_uc1_80 --workers ${SLURM_CPUS_PER_TASK:-16}
ls -la $CM_WORK/far_west_doc80/far_west/fw_cache*.pkl
