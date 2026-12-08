#!/bin/bash
# Dong's share of the experiments (config.SPLIT: A, C, E, G), every stage with its dependencies.
# Run from final_method/ on a DelftBlue login node:
#     bash delftblue/submit_all.sh A          first the pilot: experiment A only (main results and ablations)
#     bash delftblue/submit_all.sh            then the whole share: A, C, E, G
# Every job skips finished work: after a time-out or a failure, run the same command again.
set -e
cd "$(dirname "$0")/.."
ONLY=${1:-dong}
export FM_ONLY=$ONLY
mkdir -p logs
count() { python run.py count $1 --only "$ONLY"; }
arr() { n=$(count $1); echo "0-$((n - 1))"; }
module load miniforge3 >/dev/null 2>&1 || true
eval "$(conda shell.bash hook)"; conda activate /scratch/$USER/envs/enertef

p=$(sbatch --parsable --export=ALL,FM_ONLY=$ONLY delftblue/job_prep.slurm)
d=$(sbatch --parsable --dependency=afterok:$p --array=$(arr data) --export=ALL,FM_ONLY=$ONLY delftblue/job_data.slurm)
t=$(sbatch --parsable --dependency=afterok:$d --array=$(arr train) --export=ALL,FM_ONLY=$ONLY delftblue/job_train.slurm)
e=$(sbatch --parsable --dependency=afterok:$t --array=$(arr eval) --export=ALL,FM_ONLY=$ONLY delftblue/job_eval.slurm)
s=$(sbatch --parsable --dependency=afterany:$e --export=ALL,FM_ONLY=$ONLY delftblue/job_tables.slurm)
echo "submitted: prep $p, data $d ($(count data) jobs), train $t ($(count train)), eval $e ($(count eval)), tables $s"
echo "progress: squeue -u \$USER ; logs in final_method/logs ; tables in \$CM_WORK/final_method/tables/tables.md"
