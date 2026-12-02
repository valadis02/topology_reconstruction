"""Transmission (Far West): one GNN trained on the cases of TSO 1 and TSO 4 together.
TSO 1 has 93 cases and TSO 4 62, so per use case the GNN learns from few graphs; both are the same network
under other outage scenarios. Folds: GroupKFold(5) over the truth configurations of both use cases together,
so every case is predicted by a network that never saw it. Features: the TSO 4 set (FINAL + conv_gain).
Writes the probabilities where exp_final_fw.py / exp_final_fw7.py look for them (OUTSFX), so their `run`
does the refinement without retraining, and prints the result of the decoder alone (proposed for transmission).
usage: exp_tso_joint.py      (env as for exp_final_fw.py, CLF=gnn, OUTSFX=<suffix>)"""
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

import exp_final_fw as EF
import exp_final_fw7 as F7
import fw_ac as F
import pipeline as PL

C1 = EF.load("uc1")
C4 = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{F7.SRC_OUT}/case_*.pkl"))]
for c in C1:
    c["X"]["group"] = "uc1:" + c["X"]["group"].astype(str)
COLS = EF.FINAL + ["conv_gain"]
X = pd.concat([c["X"] for c in C1 + C4], ignore_index=True)
n1 = len(C1) * F.E
print(f"[joint] TSO 1: {len(C1)} cases, TSO 4: {len(C4)} cases, {len(X)} rows", flush=True)

p = np.zeros(len(X))
CE = []
if int(os.environ.get("DRAWS", "1")) > 1:                 # extra register draws, training only (exp_tso_draws.py)
    import exp_tso_draws as TD
    CE = TD.load_extra()
    print(f"[joint] + {len(CE)} extra draws for training", flush=True)
XA = pd.concat([X] + [c["X"] for c in CE], ignore_index=True) if CE else X
EF.gnn_meta(C1 + C4 + CE)                                # bus-level inputs and graphs, rows in the order of XA
for k, (_, te) in enumerate(GroupKFold(5).split(X, groups=X.group)):
    test_groups = set(X.group.iloc[te])
    tr = np.where(~XA.group.isin(test_groups).values)[0]  # every case (and draw) of a test scenario stays out
    clf = EF.make_clf("final", XA)
    clf.fit(XA.iloc[tr][COLS], XA.truth.values[tr]); p[te] = clf.predict_proba(X.iloc[te][COLS])[:, 1]
    print(f"[joint] fold {k + 1}/5 done", flush=True)


def liu(C):                                              # Liu's forest per use case, unchanged
    Xl = pd.concat([c["X"] for c in C], ignore_index=True); q = np.zeros(len(Xl))
    for tr, te in GroupKFold(5).split(Xl, groups=Xl.group):
        m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        m.fit(Xl.iloc[tr][EF.LIU], Xl.iloc[tr].truth); q[te] = m.predict_proba(Xl.iloc[te][EF.LIU])[:, 1]
    return q.reshape(len(C), F.E)


P1 = dict(final=p[:n1].reshape(len(C1), F.E), liu=liu(C1))
P4 = dict(final=p[n1:].reshape(len(C4), F.E), liu=liu(C4))
os.makedirs(EF.OUT, exist_ok=True); os.makedirs(F7.OUT, exist_ok=True)
pickle.dump(P1, open(f"{EF.OUT}/probs_uc1.pkl", "wb"))
pickle.dump(P4, open(f"{F7.OUT}/probs.pkl", "wb"))

# decoder alone (no refinement): the method proposed for transmission
for uc, C, P in (("TSO 1", C1, P1), ("TSO 4", C4, P4)):
    acc, fo, nt, ff = [], 0, 0, 0
    for n, c in enumerate(C):
        s, t = PL.decode(P["final"][n]), np.asarray(c["truth"])
        acc.append((s == t).mean()); fo += int(((s == 0) & (t == 0)).sum()); nt += int((t == 0).sum())
        ff += int(((s == 0) & (t == 1)).sum())
    print(f"[joint] {uc} no refinement: {100 * np.mean(acc):.2f}% · out found {fo}/{nt} ({100 * fo / nt:.1f}%) · "
          f"false out {ff}", flush=True)
print("written", EF.OUT, F7.OUT, flush=True)
