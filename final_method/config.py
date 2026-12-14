"""Settings and the list of experiments of the final method (shared graph neural network + final refinement).

Use cases: dso1 LV lines, dso2 customer-feeder, dso3 customer-phase, dso4 MV open points, tso1 branch states
(20% of the recorded states wrong), tso4 a misplaced outage. Every scenario is a set of environment variables of the
case generators in ../combined_method (DOCERR, SIGV, SIGPQ, UNKNOWN, MISSLIST, REG, LVMETER, MVMETER, FWMETER, DWIN,
DWIN_FW); the main experiments are the scenario "base".
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CM = os.path.join(REPO, "combined_method")
WORK = os.environ.get("CM_WORK", os.path.join(CM, "work"))          # root of every data folder
FM_WORK = os.environ.get("FM_WORK", os.path.join(WORK, "final_method"))  # graphs, models, results

# cores per job: FM_WORKERS, else the cores SLURM gives the job, else 2
WORKERS = int(os.environ.get("FM_WORKERS") or os.environ.get("SLURM_CPUS_PER_TASK") or 2)

UCS = ["dso1", "dso2", "dso3", "dso4", "tso1", "tso4"]
DSO, TSO = UCS[:4], UCS[4:]
TASK = {uc: k for k, uc in enumerate(UCS)}          # output head of each use case

# ------------------------------------------------------------------ the method (Section 3 of the paper)
TAU = 1e-3              # minimum relative gain of an accepted move
PMAX = 0.99             # transmission: never open a branch with p > PMAX
GNN = dict(HIDDEN=64, LAYERS=3, LR=1e-3, BATCH=8, EPOCHS=150, SEEDS=3, EVAL_EVERY=5, PATIENCE=6)

# Refinement variants evaluated on the same probabilities. "final" is the method; "original" the refinement of the
# combined method (probability gate, minimum gain 1%); the others are the sensitivity analysis (experiment G).
VARIANTS = {
    "final": dict(tau=TAU, pmax=PMAX, gate=None),
    "original": dict(tau=None, pmax=None, gate="original"),
    "tau0": dict(tau=0.0, pmax=PMAX, gate=None),
    "tau1e-4": dict(tau=1e-4, pmax=PMAX, gate=None),
    "tau1e-2": dict(tau=1e-2, pmax=PMAX, gate=None),
    "pmax0.95": dict(tau=TAU, pmax=0.95, gate=None),
    "pmax0.999": dict(tau=TAU, pmax=0.999, gate=None),
    "pmaxnone": dict(tau=TAU, pmax=None, gate=None),
    "oracle": dict(tau=TAU, pmax=None, gate=None, oracle=True),   # refinement started from the true topology
    # I: no decoding and no refinement, every element on its own (p > 0.5; the most probable feeder / phase)
    "none": dict(tau=None, pmax=None, gate=None, threshold=True),
}
TSO_ONLY_VARIANTS = {"pmax0.95", "pmax0.999", "pmaxnone"}

# ------------------------------------------------------------------ scenarios (data)
SCENARIOS = {
    # A, F, G: main experiments (register 80% correct, accuracy class 0.5, P and Q 1%, full metering)
    "base": dict(ucs=UCS, env={}),
    # B: share of wrong register entries (tso4 has one misplaced outage by definition)
    "err70": dict(ucs=["dso1", "dso2", "dso3", "dso4", "tso1"], env=dict(DOCERR="0.30")),
    "err90": dict(ucs=["dso1", "dso2", "dso3", "dso4", "tso1"], env=dict(DOCERR="0.10")),
    # C: meter accuracy, one quantity at a time
    "sigv02": dict(ucs=UCS, env=dict(SIGV="0.001")),        # voltage class 0.2
    "sigv10": dict(ucs=UCS, env=dict(SIGV="0.005")),        # voltage class 1.0
    "sigpq2": dict(ucs=UCS, env=dict(SIGPQ="0.02")),        # P, Q 2%
    # D: incomplete register
    "unk30": dict(ucs=["dso1", "dso2", "dso3", "tso1"], env=dict(UNKNOWN="0.30")),   # 30% of the states not recorded
    "miss50": dict(ucs=["dso1"], env=dict(MISSLIST="0.50")),  # the list lacks half of the omitted real lines
    "realistic": dict(ucs=["dso1", "tso1"], env=dict(REG="real")),   # spare cables, wrong lengths
    # E: partial metering (the network is retrained on the same metering, see TRAIN)
    "meter_cust": dict(ucs=["dso1"], env=dict(LVMETER="cust")),       # LV: customers only, no junction meters
    "meter75": dict(ucs=["dso1", "dso4", "tso1"], env=dict(LVMETER="0.75", MVMETER="0.75", FWMETER="0.75")),
    "meter50": dict(ucs=["dso1", "dso4", "tso1"], env=dict(LVMETER="0.5", MVMETER="0.5", FWMETER="0.5")),
    # G: smoothing window of the variance distance (15 min samples in LV, hourly in TSO)
    "dwin1": dict(ucs=["dso1", "tso1"], env=dict(DWIN="1", DWIN_FW="1")),
    "dwin30": dict(ucs=["dso1", "tso1"], env=dict(DWIN="30", DWIN_FW="8")),
}

# ------------------------------------------------------------------ trained networks
# data: use case -> scenario of its training cases (every use case not listed is not in the training set);
# mask: inputs set to zero (ablation). Every network is trained leave-one-group-out (Section 4): the network that
# scores a case never saw its LV feeder, its MV configuration group or its transmission configuration group.
ALL_BASE = {uc: "base" for uc in UCS}
TRAIN = {
    "shared": dict(data=ALL_BASE),
    "nophys": dict(data=ALL_BASE, mask="phys"),            # A: no residual inputs (Delta J, power gain, phase residual)
    "dso_only": dict(data={uc: "base" for uc in DSO}),     # A: transfer from transmission?
    **{f"st_{uc}": dict(data={uc: "base"}) for uc in UCS},  # A: one network per use case
    "own_err70": dict(data={**ALL_BASE, **{uc: "err70" for uc in SCENARIOS["err70"]["ucs"]}}),   # B: matched rate
    # D: trained on the same kind of register as the test (spare cables in the candidate list, wrong line lengths):
    # in "base" every candidate line outside the register is real, which a network trained only on "base" learns
    "own_realistic": dict(data={**ALL_BASE, **{uc: "realistic" for uc in SCENARIOS["realistic"]["ucs"]}}),
    **{f"own_{s}": dict(data={**ALL_BASE, **{uc: s for uc in SCENARIOS[s]["ucs"]}})              # E: same metering
       for s in ("meter_cust", "meter75", "meter50")},
    # I: end-to-end baseline, the same network on the measurement statistics, the register and the line data only:
    # no variance distance, no spanning-tree inputs, no residual inputs (model.RAW_COLS); evaluated without steps 3-4
    "raw": dict(data=ALL_BASE, mask="raw"),
    # H: a new use case with few training cases (train.py fewshot_<uc>): pre_<uc> is trained on the other five use cases;
    # fs_<uc>_<pct> = pre_<uc> fine-tuned on pct% of the use case's training cases, fsx_<uc>_<pct> = the same cases
    # from scratch
    **{f"fewshot_{uc}": dict(data=ALL_BASE, fewshot=uc) for uc in ("dso1", "tso4")},
}
FEWSHOT_UCS = ["dso1", "tso4"]          # LV lines; the misplaced transmission outage (the last head added)
FEWSHOT_PCT = [10, 25]                  # share of the use case's training cases (and of its validation cases)
# networks written by train.py fewshot_<uc> (evaluated like the others, not trained on their own)
NETS = dict(TRAIN, **{f"pre_{uc}": dict(data={u: "base" for u in UCS if u != uc}) for uc in FEWSHOT_UCS},
            **{f"{k}_{uc}_{p}": dict(data={uc: "base"}) for k in ("fs", "fsx") for uc in FEWSHOT_UCS for p in FEWSHOT_PCT})

# ------------------------------------------------------------------ evaluations: (scenario, network, variants, use cases)
EVALS = {
    "A": [("base", "shared", ["final", "original"], UCS),
          ("base", "nophys", ["final"], UCS),
          ("base", "dso_only", ["final"], DSO)] +
         [("base", f"st_{uc}", ["final"], [uc]) for uc in UCS],
    "B": [("base", "shared", ["final"], SCENARIOS["err70"]["ucs"]),          # the 80% reference of the same side
          ("err70", "shared", ["final"], SCENARIOS["err70"]["ucs"]),
          ("err90", "shared", ["final"], SCENARIOS["err90"]["ucs"]),
          ("err70", "own_err70", ["final"], SCENARIOS["err70"]["ucs"])],
    "C": [("base", "shared", ["final"], UCS)] + [(s, "shared", ["final"], UCS) for s in ("sigv02", "sigv10", "sigpq2")],
    "D": [("base", "shared", ["final"], ["dso1", "dso2", "dso3", "tso1"])] +
         [(s, "shared", ["final"], SCENARIOS[s]["ucs"]) for s in ("unk30", "miss50", "realistic")] +
         [("realistic", "own_realistic", ["final"], SCENARIOS["realistic"]["ucs"])],
    "E": [("base", "shared", ["final"], ["dso1", "dso4", "tso1"])] +
         [(s, n, ["final"], SCENARIOS[s]["ucs"]) for s in ("meter_cust", "meter75", "meter50")
          for n in ("shared", f"own_{s}")],
    "F": [("base", "shared", ["final", "oracle"], UCS)],
    "G": [("base", "shared", ["tau0", "tau1e-4", "tau1e-2"], UCS),
          ("base", "shared", ["pmax0.95", "pmax0.999", "pmaxnone"], TSO),
          ("dwin1", "shared", ["final"], ["dso1", "tso1"]),
          ("dwin30", "shared", ["final"], ["dso1", "tso1"])],
    # H: a new use case with few training cases; the reference is the shared network trained on all cases
    "H": [("base", "shared", ["final"], FEWSHOT_UCS)] +
         [("base", f"{k}_{uc}_{p}", ["final"], [uc]) for uc in FEWSHOT_UCS for p in FEWSHOT_PCT for k in ("fs", "fsx")],
    # I: end-to-end baseline (raw inputs, no steps 3-4) against the method, and the method's network without steps 3-4
    # (raw with "final": the end-to-end network followed by Steps 3-4, i.e. the method without Step 1)
    "I": [("base", "shared", ["final", "none"], UCS), ("base", "raw", ["none", "final"], UCS)],
}
# scenarios whose data each experiment needs, and networks it trains
NEEDS = {
    "A": dict(data=["base"], train=["shared", "nophys", "dso_only"] + [f"st_{uc}" for uc in UCS]),
    "B": dict(data=["base", "err70", "err90"], train=["shared", "own_err70"]),
    "C": dict(data=["base", "sigv02", "sigv10", "sigpq2"], train=["shared"]),
    "D": dict(data=["base", "unk30", "miss50", "realistic"], train=["shared", "own_realistic"]),
    "E": dict(data=["base", "meter_cust", "meter75", "meter50"], train=["shared", "own_meter_cust", "own_meter75", "own_meter50"]),
    "F": dict(data=["base"], train=["shared"]),
    "G": dict(data=["base", "dwin1", "dwin30"], train=["shared"]),
    "H": dict(data=["base"], train=["shared"] + [f"fewshot_{uc}" for uc in FEWSHOT_UCS]),
    "I": dict(data=["base"], train=["shared", "raw"]),
}

# number of evaluation parts per use case (parallel jobs; cases are split as case_index % parts)
PARTS = {"dso1": 2, "dso2": 1, "dso3": 1, "dso4": 2, "tso1": 16, "tso4": 11}

# ------------------------------------------------------------------ who runs what (no exchange of files between the two)
# Each side generates its own main-scenario data and trains its own networks; every table compares only results of
# the same side. Dong (DelftBlue): the main results and the heavy transmission scenarios. Valantis (laptop): the rest.
SPLIT = {"dong": ["A", "C", "E", "G"], "valantis": ["B", "D", "F", "H", "I"]}

