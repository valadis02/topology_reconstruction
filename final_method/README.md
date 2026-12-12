# Final method: shared graph neural network + final refinement, and every experiment of the paper

The method of the paper (Sections 2–3): one graph neural network shared by the six use cases (the multi-task network of
`combined_method/simbench/exp_multitask_ext.py`, with a sixth output head for TSO 4), then decoding and the final
refinement: every element may move (no probability gate), a move is accepted if the residual drops by more than
τ = 0.1%, and in transmission a branch with p > 0.99 is never opened.

| Use case | Question | Data |
|---|---|---|
| dso1 | Which LV lines are in service? | SimBench LV, 6 feeders, 72 cases |
| dso2 | Which feeder supplies each customer? | SimBench LV, 72 cases |
| dso3 | Which phase supplies each customer? | SimBench LV, 72 cases |
| dso4 | Where are the MV open points? | SimBench MV, 4 networks, 64 cases |
| tso1 | Which branches are in service? (20% of states wrong) | ACTIVSg2000 Far West, 93 cases |
| tso4 | Which branch is actually out? (outage misplaced) | ACTIVSg2000 Far West, 62 cases |

## Who runs what

No files are exchanged: each side makes its own main-scenario data, trains its own networks and makes its own tables,
and every table compares only results of the same side (config.SPLIT).

| | Experiments | Command | Jobs (data / train / eval) |
|---|---|---|---|
| **Dong**, DelftBlue | **A** main results and ablations, **C** meter accuracy, **E** partial metering, **G** sensitivity | `bash delftblue/submit_all.sh A` (pilot), then `bash delftblue/submit_all.sh` | 35 / 72 / 417 |
| **Valantis**, laptop | **B** error rate, **D** incomplete register, **F** identifiability, **H** new use case with few cases, **I** end-to-end baseline | `.\run_valantis.ps1` (PowerShell, in `final_method\`) | 23 / 36 / 308 |

Both run the same commit of the code. The reference (register 80% correct) is computed on both sides, so the 80% value
of the tables B, D, F, H, I can differ slightly from Table A (two trainings of the same network); each table compares with
its own reference.

## Experiments (`config.py`)

| | What | Scenarios | Networks trained |
|---|---|---|---|
| **A** | Main results and ablations: register, VDST, combined method (random forest), single-task networks, shared network (decoded only / original refinement / final refinement), shared network without the residual inputs, shared network trained on DSO only; register corrections, inspection ranking, calibration, run times | base | shared, nophys, dso_only, st_dso1 … st_tso4 |
| **B** | Register 70 / 80 / 90% correct (network trained at 80%; and trained at 70% for 70%) | err70, err90 | own_err70 |
| **C** | Meter accuracy: voltage class 0.2 and 1.0, P and Q 2% | sigv02, sigv10, sigpq2 | – |
| **D** | Incomplete register: 30% of the states not recorded; candidate list lacking half of the omitted real lines (with the ceiling it allows); realistic register (spare cables, wrong lengths) | unk30, miss50, realistic | own_realistic (spare cables and wrong lengths, as the test) |
| **E** | Partial metering: LV customers only (no junction meters), 75% and 50% metered (LV, MV, TSO); network trained on full metering and on the same metering | meter_cust, meter75, meter50 | own_meter_* |
| **F** | Identifiability: refinement started from the true topology; share of elements whose flip changes the residual by less than τ | base | – |
| **G** | Sensitivity: τ ∈ {0, 10⁻⁴, 10⁻³, 10⁻²}; TSO bound ∈ {0.95, 0.99, 0.999, none}; smoothing window of the variance distance | base, dwin1, dwin30 | – |
| **H** | A new use case with few training cases (LV lines; misplaced transmission outage): the network trained on the other five use cases (`pre_<uc>`) fine-tuned on 10% / 25% of the use case's training cases (`fs_<uc>_<pct>`), against the same cases from scratch (`fsx_<uc>_<pct>`); `train.py fewshot_<uc>` trains all three | base | fewshot_dso1, fewshot_tso4 |
| **I** | End-to-end baseline: the same network on the register, the spread / mean of V, P, Q, voltage correlations and line data only (no variance distance, spanning-tree or residual inputs, `model.RAW_COLS`), every element on its own (variant `none`: no decoding, no refinement); also the method's network without steps 3–4 | base | raw |

The networks are always evaluated leave-one-group-out: the network that scores a case never saw its LV feeder, its MV
configuration group or its transmission configuration group (round r of `train.py`).

## Run on DelftBlue (one command)

Once, on a login node: the environment of `combined_method/delftblue/setup_env.sh` and the Far West inputs
(`combined_method/delftblue/README_DELFTBLUE.md`, section Far West). Put your account in the `#SBATCH --account=` line
of `delftblue/job_*.slurm`. Then, from `final_method/`:

```bash
bash delftblue/submit_all.sh A      # pilot: experiment A only (main results); measures the run times
bash delftblue/submit_all.sh        # Dong's whole share: A, C, E, G
```

This submits five stages with dependencies: `prep` (power flows shared by all scenarios), `data` (one array task per
scenario and use case), `train` (one task per network and round), `eval` (one task per scenario, network, use case
and part), `tables`. Every job skips finished work: after a time-out or a failure, run the same command again.
Data and results: `$CM_WORK` (default `/scratch/$USER/enertef_work`); tables: `$CM_WORK/final_method/tables/tables.md`
and one CSV per table.

Estimated cost (not measured on DelftBlue): about 80 node-hours for A–G, of which A about 25; with 8–10 nodes at a time
about 1–2 days. The transmission jobs are the longest and are started first.

## Run elsewhere

```bash
python run.py local --only valantis --workers 4   # every stage of a share on this machine (FM_WORKERS cores per job)
python run.py list eval --only A              # the jobs of a stage
python data.py base dso1                      # one step by hand
python train.py shared
python evaluate.py base shared dso1 0 --variants final,original
python tables.py
```

## Files

| File | Role |
|---|---|
| `config.py` | use cases, settings of the method, scenarios, networks, evaluations |
| `data.py` | cases of one scenario and use case with the generators of `combined_method`, the combined method on them (baseline), and the graphs (`export_graphs.py`) |
| `export_graphs.py` | graphs in the format of `exp_multitask_ext.py` (+ TSO 4) |
| `model.py` | the shared network (architecture of `exp_multitask_ext.py`), training, saved networks, prediction |
| `train.py` | one network of `config.TRAIN`, leave-one-group-out, 3 seeds per round |
| `evaluate.py` | probabilities, decoding, refinement (variants), per-element decisions |
| `tables.py` | the tables of the paper, with paired 95% intervals |
| `run.py` | the job list of every stage; local runner |
| `run_valantis.ps1` | Valantis's share on Windows |
| `delftblue/` | SLURM scripts and `submit_all.sh` |

## Changes in `combined_method` (defaults unchanged)

Environment variables read by the case generators; without them every script gives exactly the earlier cases
(checked for DSO 1 against the stored features).

| Variable | Meaning | Files |
|---|---|---|
| `SIGV`, `SIGPQ` | voltage noise (p.u.), relative P/Q noise | `meas_cfg.py`, `exp_lv_pipeline.py`, `exp_final_feeder_ext.py`, `phase_cases.py`, `exp_mv.py`, `exp_final_mv.py`, `fw_ac.py` |
| `DWIN`, `DWIN_FW` | smoothing window of the variance distance (LV/MV samples, TSO hours) | `exp_lv_pipeline.py`, `exp_liu_features.py`, `exp_mv.py`, `exp_final_fw.py` |
| `LVMETER` | LV metering: `cust` (customers only) or a share of the customers | `exp_lv_pipeline.py` |
| `FWMETER` | share of the transmission buses with meters | `fw_ac.py` |
| `UNKNOWN` | share of customers without a recorded feeder / phase (DSO 2, 3; DSO 1 and TSO already had it) | `exp_final_feeder_ext.py`, `phase_cases.py`, `exp_final_phase_ext.py` |

Partial metering: an unmetered bus has no voltage in the residual; for the variance distance it takes the voltage of
the nearest metered bus; an unmetered customer has a pseudo-measurement (its mean consumption times the mean profile of
the metered customers); an LV junction bus has no meter and no injection.

## Status

DSO 1 was run end to end on a 2-core machine with its single-task network (data 5 min, training 3 min, evaluation
about 4 min per variant): combined method 95.14% (as in the paper), final method 99.03% with 40 of 72 cases exact,
original refinement 98.09%, refinement started from the truth 100% in every case. The six-head network was checked on
synthetic graphs of all six use cases. DSO 2–4 and TSO have not run on real cases yet (their data are not on that
machine): a failure in their first data or evaluation job on the cluster is possible and is the first thing to look
at in `logs/`.
