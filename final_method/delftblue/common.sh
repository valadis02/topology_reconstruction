# sourced by every job script of final_method (same environment as combined_method/delftblue)
module load miniforge3
eval "$(conda shell.bash hook)"; conda activate /scratch/$USER/envs/enertef
export CM_WORK=${CM_WORK:-/scratch/$USER/enertef_work}     # all data and results (large); never in /home
export FM_WORK=${FM_WORK:-$CM_WORK/final_method}
export ACTIVSG_DATA=${ACTIVSG_DATA:-$(cd "$SLURM_SUBMIT_DIR/../combined_method/far_west/data" && pwd)}
mkdir -p $CM_WORK $FM_WORK logs
cd "$SLURM_SUBMIT_DIR"                                       # = final_method/ (submit from there)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
