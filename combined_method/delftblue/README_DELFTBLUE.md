# Running the foundation-model experiments on DelftBlue

One graph neural network for the four use cases (UC1 topology, UC2 customer-feeder, UC3 phase, UC4 MV switches),
compared with a single-task model per use case and with the original combined method. Everything runs on the CPU
(small graphs); all data are simulated on the cluster, nothing has to be copied.

| Step | Job | What it does | Time (estimate) |
|---|---|---|---|
| 0 | `job_check.slurm` | self-tests of the graph models on synthetic graphs | minutes |
| 1 | `job_data.slurm` | LV and MV power flow, original baselines, caches of UC1-UC4 (80% correct register) | several hours |
| 2 | `job_train.slurm` | job array: multi-task model (`all`) + single-task `uc1` ... `uc4` | 1-3 h quick, longer full |
| 3 | `job_summary.slurm` | result table per use case | minutes |

The time estimates are not measured on DelftBlue. Every step skips work that is already done: after a time-out, resubmit.

## 1. Get the code (login node)

```bash
cd ~
git clone -b dliu/fm-topology https://github.com/<your-github-account>/enertef_dso_service_7.git
cd enertef_dso_service_7/combined_method
```

## 2. Environment (login node, once)

```bash
bash delftblue/setup_env.sh          # conda env in /scratch/$USER/envs/enertef, pinned packages + CPU torch
```

## 3. Account

Put your project account in the `#SBATCH --account=` line of every `job_*.slurm`
(`sacctmgr show assoc user=$USER format=account` lists it). Data and results go to `/scratch/$USER/enertef_work`.

## 4. Submit (from `combined_method/`)

```bash
mkdir -p logs
sbatch delftblue/job_check.slurm                       # step 0: must print "smoke test OK" twice (logs/fm-check-*.out)

jid=$(sbatch --parsable delftblue/job_data.slurm)        # step 1
tid=$(sbatch --parsable --dependency=afterok:$jid --export=ALL,QUICK=1 delftblue/job_train.slurm)   # step 2, quick check
sbatch --dependency=afterok:$tid --export=ALL,QUICK=1 delftblue/job_summary.slurm                  # step 3, quick table
```

When the quick table looks sensible, the full version (150 epochs, 3 seeds; separate result folders):

```bash
tid=$(sbatch --parsable delftblue/job_train.slurm)
sbatch --dependency=afterok:$tid delftblue/job_summary.slurm
```

Progress: `squeue -u $USER`, the logs in `logs/`, and the training logs
`/scratch/$USER/enertef_work/lv_doc80/simbench/multitask_<TASKS>[_quick]/train_log.txt` (one line per round and seed).

## 5. Results

`/scratch/$USER/enertef_work/fm_summary[_quick].txt`: per use case the original method, every single-task model and the
multi-task model, with paired differences and 95% CI (the CI treats cases as independent). Lines ending in
`<- multi-task vs single-task` are the key test of the foundation-model idea. Copy back with
`scp <netid>@login.delftblue.tudelft.nl:/scratch/<netid>/enertef_work/fm_summary*.txt .`

## Protocol

Training rounds 0-5: round r tests LV feeder r (unseen for UC1, UC2 and UC3) and the UC4 configurations of group
r (configuration number mod 4; each MV network is seen in training with other configurations, as in the original UC4
protocol). UC4 accuracy = share of ring lines in the right state; open points found and false openings are also written.

## Far West (transmission level)

ACTIVSg2000 synthetic Texas grid, area 1 "Far West" (91 buses, 108 branches, meshed), use case 1 (which branches are in
service), 80% correct documentation. The inputs are free but behind a form (e-mail address) on the Texas A&M site,
so they are downloaded with a browser and copied to DelftBlue:

1. On https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg2000 download the case (the package contains
   `case_ACTIVSg2000.m`, MATPOWER format).
2. On https://electricgrids.engr.tamu.edu/activsg-time-series-data/ download the ACTIVSg2000 time series
   (`ACTIVISg2000_load_time_series_MW.csv`, `..._MVAR.csv`, `ACTIVISg2000_renewable_time_series_MW.csv`).
3. Copy to DelftBlue and cut the time series to the Far West area (login node):
   ```bash
   cp case_ACTIVSg2000.m far_west/data/
   python far_west/extract_far_west.py <folder with the three ACTIVISg2000_*.csv>
   ```
4. Submit (from `combined_method/`):
   ```bash
   jid=$(sbatch --parsable delftblue/job_data_fw.slurm)
   tid=$(sbatch --parsable --dependency=afterok:$jid --export=ALL,QUICK=1 delftblue/job_train_fw.slurm)
   sbatch --dependency=afterany:$tid --export=ALL,QUICK=1 --mail-type=END,FAIL delftblue/job_summary.slurm
   ```
The summary then has a fifth block, FW1: the original method, the Far West single-task model and the model for all
five tasks (`allfw`). Decoding as the original: supply-connected Kruskal on p, then every branch with p > 0.5, then the
AC refinement of unsure branches. Folds: configurations of the one Far West network in 5 groups (as the original).
