"""Extra training graphs for the transmission GNN: more register draws on the existing scenarios.
Every scenario keeps its month of AC power flow; draw j > 0 gives a new random register (and new meter noise),
exactly as the builders of fw_ac.py (TSO 1) and exp_final_fw7.py (TSO 4) would for that j. No new power flow.
The extra cases are used for training only (exp_tso_joint.py with DRAWS > 1); the test cases stay the j = 0 ones,
and a draw is never in training when its scenario is in the test fold.
usage: exp_tso_draws.py build <lo> <hi>   (jobs lo..hi of the list; env DRAWS = draws per scenario, default 2)"""
import glob
import os
import pickle
import sys
import zlib

import numpy as np

import exp_final_fw as EF
import exp_final_fw7 as F7
import fw_ac as F
import pipeline as PL
from paths import FW_WORK

DRAWS = int(os.environ.get("DRAWS", "2"))
DIR = f"{FW_WORK}/tso_draws" + ("_month" if os.environ.get("MONTH") == "1" else "")


def jobs():
    """(use case, index of the j = 0 case, scenario id) for every existing test case."""
    out = []
    for i, (tid, j) in enumerate(F.case_list()):
        if j == 0 and os.path.exists(f"{F.CASES}/uc1_{i:03d}.pkl"):
            out.append(("uc1", i, tid))
    for n, (tid, j, truth, f) in enumerate(F7.cases()):
        if os.path.exists(f"{F7.SRC_OUT}/case_{n:03d}.pkl"):
            out.append(("fw7", n, tid))
    return out


def finish(X, Vm, Va):
    for k, v in EF.extra_features(Vm, Va).items():
        X[k] = v
    X["dJ"] = np.clip(np.nan_to_num(X["dJ"], nan=0.0, posinf=1.0, neginf=-10.0), -10, 1)
    return X


_T, _C7 = {}, []


def build_uc1(tid, j):
    if not _T:
        _T.update({t: (st, dd) for t, st, dd in F.truths()})
    truth, d = _T[tid]
    rng = np.random.default_rng(zlib.crc32(f"acuc1{tid}#{j}".encode()))           # as fw_ac.build for draw j
    Vm, S, Va = F.measurements(d, rng)
    doc = truth.copy(); k = rng.choice(F.E, size=int(round(float(os.environ.get("DOCERR", "0.20")) * F.E)), replace=False)
    doc[k] = 1 - doc[k]
    doc, unk = F.hide_states(doc, f"uc1{tid}#{j}")
    X = F.features(doc, Vm, S, Va, unk=unk); X["truth"] = truth; X["group"] = "uc1:" + str(tid); X["case"] = f"{tid}#{j}"
    return dict(X=finish(X, Vm, Va), Vm=Vm, S=S, Va=Va, truth=truth, doc=doc)


def build_fw7(n, j):
    if not _C7:
        _C7.extend(F7.cases())
    tid, _, truth, f = _C7[n]
    d = dict(np.load(f)); ok = d["ok"].astype(bool)
    d = {k: (v[ok] if k in ("V", "A", "Pinj", "Ftie", "Qinj", "Qtie") else v) for k, v in d.items()}
    rng = np.random.default_rng(zlib.crc32(f"fw7{tid}#{j}".encode()))             # as exp_final_fw7.build for draw j
    Vm, S, Va = F.measurements(d, rng)
    doc = truth.copy(); outs = np.where(truth == 0)[0]
    while True:                                                                    # one outage reported on a wrong branch
        hide = rng.choice(outs); wrong = rng.choice(PL.CAND)
        if truth[wrong] == 1:
            t = doc.copy(); t[hide] = 1; t[wrong] = 0
            if PL.connected_ok(t):
                doc = t; break
    doc, unk = F.hide_states(doc, f"fw7{tid}#{j}")
    X = F.features(doc, Vm, S, Va, unk=unk); X["truth"] = truth; X["group"] = tid; X["case"] = f"{tid}#{j}"
    return dict(X=finish(X, Vm, Va), Vm=Vm, S=S, Va=Va, truth=truth, doc=doc)


def path(uc, i, j):
    return f"{DIR}/{uc}_{i:03d}_d{j}.pkl"


def load_extra():
    """Every extra draw built so far, as (list of cases) in a fixed order."""
    C = []
    for uc, i, tid in jobs():
        for j in range(1, DRAWS):
            p = path(uc, i, j)
            if os.path.exists(p):
                C.append(pickle.load(open(p, "rb")))
    return C


if __name__ == "__main__" and sys.argv[1] == "build":
    os.makedirs(DIR, exist_ok=True)
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    for q, (uc, i, tid) in enumerate(jobs()):
        if not lo <= q < hi:
            continue
        for j in range(1, DRAWS):
            p = path(uc, i, j)
            if os.path.exists(p):
                continue
            c = build_uc1(tid, j) if uc == "uc1" else build_fw7(i, j)
            pickle.dump(c, open(p, "wb"))
        print(uc, i, "done", flush=True)
