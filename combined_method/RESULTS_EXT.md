# Extensions of the combined method (Dong Liu, TU Delft)

All changes are in **new files** (`*_ext.py`, `metrics_ext.py`, `delftblue/`); the original code is untouched. Same data,
protocol and metric as the original: SimBench LV with personalized profiles (6 feeders × 12 cases = 72 cases), SimBench MV
(4 networks × 16 configurations = 64 cases), ACTIVSg2000 Far West (93 cases), |V| class 0.5 without phase angle,
register 80% correct. LV: training leave-one-feeder-out; MV and Far West: configurations of the same networks held out,
as in the original. Paired differences are against the original combination; the 95% CI treats the cases as independent
(cases of one feeder are correlated, so the real uncertainty is larger).

**Summary.** Replacing the random forest by other classifiers, by a stronger search (annealing, MILP) or by a joint
estimation of the line lengths changes little. Learning on the graph does: a trainable graph neural network in step 2
of the combination corrects 96.7% of the LV topology errors instead of 89.8% and gets the whole network right in 39% of
the cases instead of 1.4%. One graph model for five tasks (LV topology, customer-feeder, phase, MV switch states,
transmission topology) is as good as or better than the original method on four of them; MV switch states are its weak spot.

## New files

| File | Content |
|---|---|
| `run_all_ext.py` | copy of `run_all.py`: classifier of step 2 selectable (`MODEL`, `CALIB`); stages `lv_uc1_80`, `mv_uc4_80`, `far_west_uc1_80`; one done marker per MV network; Windows-safe links |
| `run_methods_ext.py` | runs every extension below: `--method gnn/gnnt/sa/milp/joint/uc2/uc3/mt/base/metrics`, `--scenario doc80/real`, `--set KEY=VALUE`, `--compare` |
| `simbench/exp_final_lv_ext.py` | UC1 with other classifiers in step 2 (gradient boosting, XGBoost, LightGBM, logistic regression, ± isotonic calibration); saves per-line decisions |
| `simbench/exp_gnn_lv_ext.py` | UC1, graph features: 2 rounds of fixed message passing on the candidate graph + rank among competing lines, gradient boosting |
| `simbench/exp_gnn_torch_lv_ext.py` | UC1, trainable edge-aware graph neural network (torch only) |
| `simbench/exp_sa_lv_ext.py` | UC1, simulated annealing / MCMC over radial trees with J as likelihood (replaces step 4) |
| `simbench/exp_milp_lv_ext.py` | UC1, single-shot MILP: binary line variables, linearised power flow, radiality (scipy / HiGHS) |
| `simbench/exp_joint_lv_ext.py` | UC1, joint estimation of topology and line length factors |
| `simbench/exp_final_feeder_ext.py` | UC2: original method + graph features; cache for the graph model |
| `simbench/exp_final_phase_ext.py` | UC3: original method; cache for the graph model |
| `simbench/exp_final_mv_ext.py` | UC4: export of the MV cases for the graph model; decisions of the original method |
| `far_west/exp_final_fw_ext.py` | Far West UC1: export of the transmission cases for the graph model |
| `simbench/exp_multitask_ext.py` | one graph format and one graph neural network for UC1-UC4 and Far West (multi-task, early stopping) |
| `metrics_ext.py` | metrics beyond accuracy (correction rate, introduced errors, exact topology, F1, MCC, Brier, AUC, inspection) |
| `delftblue/` | environment set-up and SLURM jobs for the TU Delft DelftBlue cluster (`README_DELFTBLUE.md`) |

Run, e.g.: `python run_all_ext.py --stage lv_uc1_80`, then `python run_methods_ext.py --method gnnt` and
`python run_methods_ext.py --compare`; the multi-task pipeline is in `delftblue/README_DELFTBLUE.md`.

## UC1, ideal register (80% correct)

| Method | Correct lines (%) | vs. combination |
|---|---|---|
| Documented register | 79.78 | |
| Random forest (Liu) alone | 80.22 | |
| Variance-Distance Spanning Tree | 94.79 | |
| Physics only (VDST + refinement) | 95.89 | |
| **Combination (original, random forest)** | **95.23** | |
| Other classifiers in step 2 (9 variants) | 94.81 – 95.27 | none clearly better |
| Annealing, pure physics / with forest prior | 94.60 / 95.61 | −0.63 / +0.38 ± 0.53 |
| MILP, pure physics / with forest gate | 89.73\* / 93.74\* | not solved to optimality on 5 of 6 feeders in 120 s |
| Joint topology + line lengths (physics only) | 95.67 | vs. 95.89 with fixed lengths |
| Graph features + gradient boosting | 97.00 | +1.77 ± 0.57 (47 better / 2 worse) |
| — control: same classifier, no graph features | 94.81 | −0.42 ± 0.28 |
| **Trainable GNN** | **98.22** | **+2.99 ± 0.56 (63 / 2)** |

\* MILP: mean over the cases with a solution (46 and 54 of 72).

## UC1, realistic register (20% spare cables, 20% of the lengths wrong by 10–30%)

| Method | Correct lines (%) | vs. combination |
|---|---|---|
| Documented register | 79.78 | |
| Random forest (Liu) alone | 69.54 | |
| Variance-Distance Spanning Tree | 83.46 | |
| Physics only | 84.54 | |
| **Combination (original)** | **89.67** | |
| Joint topology + line lengths (physics only) | 84.23 | −0.32 ± 0.36 vs. fixed lengths (length factors stay near 1) |
| Graph features + gradient boosting | 93.00 | +3.32 ± 0.69 (59 / 3) |
| — control: no graph features | 89.36 | −0.31 ± 0.54 |
| **Trainable GNN** | **94.31** | **+4.63 ± 1.07 (60 / 5)**; worse than the combination on the smallest feeder (rural1) |

## UC2 (customer-feeder), ideal register

| Method | Correct customers (%) |
|---|---|
| Documented | 79.12 |
| Combination (original; reproduces 94.2 of `RESULTS.md`) | 94.20 |
| Graph features + gradient boosting | 93.49 (before refinement 86.10, control without graph 81.65) |

The power-balance refinement dominates the final UC2 result; the graph features help the classifier (+4.5 points before refinement).

## One graph model for five tasks (towards a foundation model)

**Graph format.** Every case is one typed graph: LV buses, customers, virtual feeder and phase nodes, MV buses,
transmission buses; edges are candidate lines (UC1, UC4 ring lines, Far West branches; one shared encoder), customer → feeder
(UC2), customer → phase (UC3) and customer - customer context edges. Every node has the same 8 inputs from its own
measurements (std and mean of V, P, Q, degree, root flag). Shared edge-aware message passing (3 layers), one input encoder
per edge type and one output head per task. Decoding and physics refinement as in the original method of each task.
Training: 3 seeds, early stopping on a validation fold inside the training data (without it, UC2 overfits: 86.3% after
150 epochs instead of 95.4% after 40).

### Accuracy (early stopping; UC1: share of correct lines, UC4: ring lines, Far West: branches)

| Task | Original | Single-task GNN | One GNN, UC1-UC4 | One GNN, UC1-UC4 + Far West |
|---|---|---|---|---|
| UC1 topology (LV) | 95.14 | **98.14** (+3.00 ± 0.55) | 97.10 | 98.03 (+2.90 ± 0.64) |
| UC2 customer-feeder (LV) | 94.20 | 94.47 | 93.64 | 93.25 |
| UC3 phase (LV) | 98.90 | 98.24 | **98.94** | 98.62 |
| UC4 switch states (MV) | **99.31** | 99.07 | 99.17 | 99.17 |
| FW1 topology (transmission) | 99.30 | 99.30 | – | 99.22 |

### Beyond accuracy (`metrics_ext.py`)

Correction rate = share of the register errors corrected; introduced = correct register entries made wrong; exact = cases
with every element right; found@30% = register errors found by checking the 30% of the elements with the highest
probability of being wrong. "Shared" = the one model for all five tasks.

| Task | Method | Correction rate (%) | Introduced / case | Exact (%) | AUC | Found@30% (%) |
|---|---|---|---|---|---|---|
| UC1 | original | 89.8 | 2.75 | 1.4 | 0.954 | 85.7 |
| | single-task GNN | **96.7** (+8.0 ± 1.5) | **0.96** (−1.79 ± 0.33) | **38.9** | 0.993 | 90.5 |
| | shared GNN | 95.8 (+7.6 ± 1.8) | 1.19 (−1.56 ± 0.30) | 36.1 | 0.990 | 89.8 |
| UC2 | original | 83.1 | 1.46 | 15.3 | 0.750 | 62.9 |
| | single-task GNN | 88.7 (+4.1 ± 4.9) | 1.40 | 18.1 | **0.891** | **83.2** |
| | shared GNN | 89.3 (+4.0 ± 5.5) | 2.25 | 15.3 | 0.897 | 82.9 |
| UC3 | original | 96.0 | 0.40 | 61.1 | 0.989 | 98.2 |
| | single-task GNN | 95.5 (−0.7 ± 2.0) | 0.50 | 61.1 | 0.994 | 98.5 |
| | shared GNN | **98.3** (+1.6 ± 1.0) | 0.33 | 65.3 | 0.998 | 99.2 |
| UC4 | original | **76.0** | 0.16 | 62.5 | 0.980 | 97.9 |
| | single-task GNN | 63.5 (−9.8 ± 5.6) | 0.13 | 54.7 | 0.926 | 93.8 |
| | shared GNN | 68.2 (−6.3 ± 4.4) | 0.11 | 56.3 | 0.966 | 95.3 |
| FW1 | original | 98.8 | 0.48 | 49.5 | 0.997 | 99.7 |
| | single-task GNN | 98.1 (−0.6 ± 0.5) | 0.34 (−0.14 ± 0.13) | 51.6 | 0.998 | 99.9 |
| | shared GNN | 97.9 (−0.9 ± 0.5) | 0.37 | 46.2 | 0.998 | 99.8 |

**Reading.**
- UC1: the graph model corrects more register errors, introduces two thirds fewer and gets the whole network right in
  39% of the cases (original 1.4%).
- UC2: the correction rate is not significantly different, but the probabilities rank the doubtful customers much
  better: checking 30% of them finds 83% of the errors instead of 63%.
- Sharing one model helps the tasks with little data: UC3 +2.7 and UC4 +4.7 points over their single-task models; adding
  the transmission cases brings the shared model on UC1 back to the single-task level (36% exact instead of 28% without them).
- UC4 (MV switch states, few open points per network) is the weak spot: the graph model misses more moved open points
  than the original method.

## Limitations and next steps

Simulated data only (SimBench, one transmission area), 80% correct register, 3 seeds; UC4 and Far West test other
configurations of networks seen in training; confidence intervals treat cases as independent. Next: more and more varied
MV and LV networks (class weighting for the rare open points), training and testing on different networks and voltage
levels (zero- and few-shot), self-supervised pre-training, then measured DSO data.
