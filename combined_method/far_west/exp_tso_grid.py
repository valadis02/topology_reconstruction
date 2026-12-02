"""Diagnostic grid for the GNN in transmission (decoder only, no refinement, nothing written to the result folders).
One variant per call; the GNN settings come from the environment (GNN_EPOCHS, GNN_L, GNN_DROP, GNN_WD, GNN_NOBF,
GNN_SEEDS). NODOC=1 drops the register state from the inputs; JOINT=1 trains on TSO 1 and TSO 4 together.
Folds: GroupKFold(5) over the truth configurations, as in exp_final_fw.py / exp_final_fw7.py.
Prints and appends one line per use case to <FW_WORK>/tso_grid/results.txt.
usage: exp_tso_grid.py <name>"""
import glob
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import exp_final_fw as EF
import exp_final_fw7 as F7
import fw_ac as F
import pipeline as PL
from paths import FW_WORK

NAME = sys.argv[1]
t0 = time.time()
C1 = EF.load("uc1")
C4 = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{F7.SRC_OUT}/case_*.pkl"))]
for c in C1:
    c["X"]["group"] = "uc1:" + c["X"]["group"].astype(str)
drop = ["doc"] if os.environ.get("NODOC") == "1" else []
COLS = {"TSO 1": [c for c in EF.FINAL if c not in drop],
        "TSO 4": [c for c in EF.FINAL + ["conv_gain"] if c not in drop]}


def oof(C, cols):
    X = pd.concat([c["X"] for c in C], ignore_index=True); y = X["truth"].values; p = np.zeros(len(X))
    EF.gnn_meta(C)
    for tr, te in GroupKFold(5).split(X, groups=X.group):
        clf = EF.make_clf("final", X)
        clf.fit(X.iloc[tr][cols], y[tr]); p[te] = clf.predict_proba(X.iloc[te][cols])[:, 1]
    return p.reshape(len(C), F.E)


if os.environ.get("JOINT") == "1":
    P = oof(C1 + C4, COLS["TSO 4"]); PP = {"TSO 1": P[:len(C1)], "TSO 4": P[len(C1):]}
else:
    PP = {"TSO 1": oof(C1, COLS["TSO 1"]), "TSO 4": oof(C4, COLS["TSO 4"])}

os.makedirs(f"{FW_WORK}/tso_grid", exist_ok=True)
for uc, C in (("TSO 1", C1), ("TSO 4", C4)):
    P = PP[uc]; T = np.array([c["truth"] for c in C]); S = np.array([PL.decode(p) for p in P])
    out = (T == 0).ravel()
    fo, nt, ff = int(((S == 0) & (T == 0)).sum()), int((T == 0).sum()), int(((S == 0) & (T == 1)).sum())
    miss = (T == 0) & (S == 1)
    line = (f"{NAME:8s} {uc}: ROC-AUC {roc_auc_score(out, 1 - P.ravel()):.4f}  PR-AUC {average_precision_score(out, 1 - P.ravel()):.3f}"
            f" | {100 * (S == T).mean():.2f}% · out found {fo}/{nt} ({100 * fo / nt:.1f}%) · false out {ff}"
            f" | p on missed {np.median(P[miss]) if miss.any() else float('nan'):.3f} | {time.time() - t0:.0f} s")
    print(line, flush=True)
    open(f"{FW_WORK}/tso_grid/results.txt", "a").write(line + "\n")
