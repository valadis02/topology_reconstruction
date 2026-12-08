"""Graphs of the shared network for one use case of one scenario (runs in the scenario's environment, see data.py).

Uses the graph format of ../combined_method/simbench/exp_multitask_ext.py (typed nodes and edges, one output head per
use case) and its graph builders; adds the transmission outage case (tso4) with its own head.
Output: <FM_WORK>/graphs/<FM_SCENARIO>/<use case>.pkl = dict(graphs={case: graph}, meta={case: dict(fold, group, ...)})
usage: python export_graphs.py <use case>
"""
import glob
import os
import pickle
import sys

import numpy as np

import config as C

UC = sys.argv[1]
sys.argv = sys.argv[:1]
sys.path.insert(0, C.CM)
sys.path.insert(0, os.path.join(C.CM, "simbench"))
import model as MD  # noqa: E402  (sets the graph sizes of the shared network)

DM = MD.DM
from paths import SB_WORK, FW_WORK  # noqa: E402
SFX = "_month"
LV_FEEDERS = DM.LV_FEEDERS


def lv_fold(cs):
    return LV_FEEDERS.index(cs.split("#")[0])


def dso1():
    import exp_liu_features as LF
    Cx = pickle.load(open(f"{SB_WORK}/lv_ctx_class_0.5_tdm{SFX}.pkl", "rb"))
    X, _ = LF.add_features("class_0.5"); X = X.reset_index(drop=True)
    G, M = {}, {}
    for cs, g in X.groupby("case", sort=False):
        G[cs] = DM.graph_uc1(Cx[cs], g)
        M[cs] = dict(fold=lv_fold(cs), group=cs.split("#")[0], edges=list(g.edge))
    return G, M


def dso2():
    D = pickle.load(open(f"{SB_WORK}/uc2_cache{SFX}.pkl", "rb"))
    G, M = {}, {}
    for cs, g in D["X"].groupby("case", sort=False):
        truth, doc, Pc, head, K = D["cases"][cs]; V, Vs = D["VV"][cs]
        G[cs] = DM.graph_uc2(g, D["Cs"][cs], V, Vs, Pc, head, K)
        M[cs] = dict(fold=lv_fold(cs), group=cs.split("#")[0], K=int(K))
    return G, M


def dso3():
    D = pickle.load(open(f"{SB_WORK}/uc3_cache{SFX}.pkl", "rb"))
    G, M = {}, {}
    for cs, entry in D.items():
        G[cs] = DM.graph_uc3(entry)
        M[cs] = dict(fold=lv_fold(cs), group=cs.split("#")[0])
    return G, M


def dso4():
    D = pickle.load(open(f"{SB_WORK}/uc4_cache{SFX}.pkl", "rb"))
    G, M = {}, {}
    for cs, entry in D.items():
        G[cs] = DM.graph_uc4(entry)
        M[cs] = dict(fold=int(entry["cfg"].split("#")[1]) % 4, group=entry["net"], cand=list(entry["cand"]))
    return G, M


def tso1():
    D = pickle.load(open(f"{FW_WORK}/fw_cache{SFX}.pkl", "rb"))
    G, M = {}, {}
    for cs, entry in D.items():
        G[cs] = DM.graph_fw1(entry)
        M[cs] = dict(fold=int(entry["fold"]), group=entry["group"], n=int(entry["n"]))
    return G, M


def tso4():
    sys.path.insert(0, os.path.join(C.CM, "far_west"))
    import exp_final_fw as EF
    import exp_final_fw7 as F7
    import fw_ac as F
    deg = np.bincount(np.concatenate([F.FI, F.TI]), minlength=F.N)
    files = sorted(glob.glob(f"{F7.SRC_OUT}/case_*.pkl"))
    if not files:
        sys.exit(f"no TSO 4 cases in {F7.SRC_OUT}")
    entries = {}
    for n, f in enumerate(files):
        c = pickle.load(open(f, "rb")); X = c["X"]
        Vm, S = np.asarray(c["Vm"], float), np.asarray(c["S"])
        xn = np.array([DM.node_row(Vm[:, k], Vm[:, F.REF], S.real[:, k], S.imag[:, k], deg[k], k == F.REF) for k in range(F.N)])
        entries[X.case.iloc[0]] = dict(n=n, group=str(X.group.iloc[0]), xn=xn, ends=[(int(a), int(b)) for a, b in zip(F.FI, F.TI)],
                                       xe=X[EF.FINAL].to_numpy(float), y=np.asarray(c["truth"], float))
    groups = sorted({e["group"] for e in entries.values()})
    G, M = {}, {}
    for cs, entry in entries.items():
        g = DM.graph_fw1(entry); g["tk"] = np.where(g["tk"] >= 0, C.TASK["tso4"], g["tk"])
        G[cs] = g
        M[cs] = dict(fold=groups.index(entry["group"]) % 5, group=entry["group"], n=entry["n"])
    return G, M


if __name__ == "__main__":
    G, M = globals()[UC]()
    if UC != "tso4":
        for g in G.values():
            g["tk"] = np.where(g["tk"] >= 0, C.TASK[UC], g["tk"])
    out = os.path.join(C.FM_WORK, "graphs", os.environ["FM_SCENARIO"])
    os.makedirs(out, exist_ok=True)
    pickle.dump(dict(graphs=G, meta=M), open(os.path.join(out, f"{UC}.pkl"), "wb"))
    print(f"wrote {out}/{UC}.pkl: {len(G)} cases", flush=True)
