# sourced by every job script
module load miniforge3
eval "$(conda shell.bash hook)"; conda activate /scratch/$USER/envs/enertef
export CM_WORK=/scratch/$USER/enertef_work       # all data and results (large); never in /home
mkdir -p $CM_WORK logs
cd "$SLURM_SUBMIT_DIR"                            # = combined_method/ (submit the jobs from there)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
