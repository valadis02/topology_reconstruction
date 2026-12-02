"""EXTENSION: metrics beyond accuracy, for every use case (UC1-UC4, Far West) and every method.

Per element (candidate line, customer, ring line, branch): t = true state, d = documented state, s = decided state,
q = the model's probability that the documented state is WRONG (binary p: q = p if d = 0 else 1 - p;
multi-class P: q = 1 - P[i, d_i] / sum_k P[i, k]). Pooled over all cases of a use case:

  accuracy           mean over cases of the share of elements with s = t
  correction rate    #(d != t and s = t) / #(d != t)          register errors that were fixed
  introduced errors  #(d = t and s != t), total and per case    correct register entries that were made wrong
  change precision   #(s != d and s = t) / #(s != d)          share of the proposed changes that are right
  exact topology     share of cases with every element right
  detection F1, MCC  "the register is wrong here" (d != t) vs "the method changes it" (s != d)
  Brier, AUC         calibration and ranking quality of q for d != t
  found @k%          inspection: per case, check the k% (5, 10, 20, 30) of elements with the highest q; share of the
                     register errors found that way (what a DSO would get from a field check of those elements).
                     With about 20% of the register wrong, found@5% can be at most about 25%.
Paired differences against the original combination (per case): correction rate and introduced errors.

Inputs (written by the decoding steps): multitask_<tasks>[_quick][_es]/dec_<task>_*.pkl (graph models),
final_lv_month/dec_*.pkl, dec_base_uc2/uc3_month.pkl, final_mv85_month/dec_base_*.pkl, final_fw_month/uc1_*.json
+ probs_uc1.pkl (original method).
usage: CM_WORK=... [QUICK=1] [EARLY=1] python metrics_ext.py      -> prints the tables, writes <WORK root>/metrics<suffix>.csv
"""
import glob
import json
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import WORK  # noqa: E402

ROOT = os.path.dirname(WORK.rstrip("/\\"))
LV = os.path.join(ROOT, "lv_doc80", "simbench")
MV = os.path.join(ROOT, "mv_doc80", "simbench")
FW = os.path.join(ROOT, "far_west_doc80", "far_west")
SUFM = "_month" if os.environ.get("MONTH", "1") == "1" else ""
QS = ("_quick" if os.environ.get("QUICK") == "1" else "") + ("_es" if os.environ.get("EARLY") == "1" else "")
TASKS = ("uc1", "uc2", "uc3", "uc4", "fw1")
NAMES = {"uc1": "UC1 topology (LV)", "uc2": "UC2 customer-feeder (LV)", "uc3": "UC3 phase (LV)",
         "uc4": "UC4 switch states (MV)", "fw1": "FW1 topology (transmission)"}


def load_pickles(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        out.update(pickle.load(open(f, "rb")))
    return out


def q_of(r):
    """probability that the documented state is wrong, or None"""
    d = np.asarray(r["d"])
    if "P" in r and r["P"] is not None:
        P = np.asarray(r["P"], float)
        Pn = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
        return 1 - Pn[np.arange(len(d)), np.clip(d, 0, P.shape[1] - 1)]
    if "p" in r and r["p"] is not None:
        p = np.asarray(r["p"], float)
        return np.where(d == 0, p, 1 - p)
    return None


def baselines():
    """decisions of the original combination, per task: {case: dict(t, d, s, p or P)}"""
    B = {"uc1": load_pickles(f"{LV}/final_lv{SUFM}/dec_*.pkl")}
    for t in ("uc2", "uc3"):
        f = f"{LV}/dec_base_{t}{SUFM}.pkl"
        B[t] = pickle.load(open(f, "rb")) if os.path.exists(f) else {}
    B["uc4"] = load_pickles(f"{MV}/final_mv85{SUFM}/dec_base_*.pkl")
    fw = {}
    pf = f"{FW}/final_fw{SUFM}/probs_uc1.pkl"
    Pfw = pickle.load(open(pf, "rb"))["final"] if os.path.exists(pf) else None
    for f in sorted(glob.glob(f"{FW}/final_fw{SUFM}/uc1_*.json")):
        r = json.load(open(f)); n = int(re.findall(r"uc1_(\d+)\.json", f)[0])
        fw[r["case"]] = dict(t=np.array(r["truth"]), d=np.array(r["doc"]), s=np.array(r["combined"]),
                             p=None if Pfw is None else np.asarray(Pfw[n]))
    B["fw1"] = fw
    return B


def graph_runs():
    """{run name: {task: {case: decisions}}} for the folders with the requested suffix"""
    runs = {}
    for d in sorted(glob.glob(f"{LV}/multitask_*")):
        name = os.path.basename(d)[len("multitask_"):]
        base, suf = name, ""
        for part in ("_es", "_quick"):
            if base.endswith(part):
                base, suf = base[: -len(part)], part + suf
        if suf != QS:
            continue
        per = {t: load_pickles(f"{d}/dec_{t}_*.pkl") for t in TASKS}
        if any(per.values()):
            runs[base] = per
    return runs


def per_case(r):
    t, d, s = np.asarray(r["t"]), np.asarray(r["d"]), np.asarray(r["s"])
    err = d != t
    return dict(n=len(t), err=int(err.sum()), fixed=int((err & (s == t)).sum()), introduced=int((~err & (s != t)).sum()),
                changed=int((s != d).sum()), changed_ok=int(((s != d) & (s == t)).sum()),
                acc=float((s == t).mean()), exact=bool((s == t).all()))


def metrics(D):
    """D: {case: decisions}. Returns (pooled metrics dict, per-case DataFrame)."""
    from sklearn.metrics import matthews_corrcoef, roc_auc_score
    rows = []
    Y, S, Q = [], [], []
    found = {0.05: [0, 0], 0.10: [0, 0], 0.20: [0, 0], 0.30: [0, 0]}
    for cs, r in D.items():
        pc = per_case(r); pc["case"] = cs; rows.append(pc)
        t, d, s = np.asarray(r["t"]), np.asarray(r["d"]), np.asarray(r["s"])
        Y.append(d != t); S.append(s != d)
        q = q_of(r)
        if q is not None:
            Q.append(q)
            order = np.argsort(-q)
            for frac in found:
                top = order[: max(1, int(np.ceil(frac * len(q))))]
                found[frac][0] += int((d != t)[top].sum()); found[frac][1] += int((d != t).sum())
    R = pd.DataFrame(rows)
    y, sp = np.concatenate(Y), np.concatenate(S)
    tp = int((y & sp).sum()); fp = int((~y & sp).sum()); fn = int((y & ~sp).sum())
    out = dict(cases=len(R), accuracy=100 * R.acc.mean(),
               correction_rate=100 * R.fixed.sum() / max(R.err.sum(), 1),
               introduced_total=int(R.introduced.sum()), introduced_per_case=R.introduced.mean(),
               change_precision=100 * R.changed_ok.sum() / max(R.changed.sum(), 1) if R.changed.sum() else np.nan,
               exact_topology=100 * R.exact.mean(),
               detection_F1=100 * 2 * tp / max(2 * tp + fp + fn, 1),
               MCC=matthews_corrcoef(y, sp) if y.any() and sp.any() else np.nan)
    if len(Q) == len(Y) and Q:
        q = np.concatenate(Q)
        out["Brier"] = float(((q - y) ** 2).mean())
        out["AUC"] = float(roc_auc_score(y, q)) if y.any() and (~y).any() else np.nan
        for frac, (a, b) in found.items():
            out[f"found@{int(frac * 100)}%"] = 100 * a / max(b, 1)
    return out, R.set_index("case")


def paired(Ra, Rb, col):
    """per-case paired difference a - b (correction rate in points, or introduced errors per case)"""
    M = Ra.join(Rb, lsuffix="_a", rsuffix="_b", how="inner")
    if col == "correction":
        a = 100 * M.fixed_a / M.err_a.clip(lower=1); b = 100 * M.fixed_b / M.err_b.clip(lower=1)
    else:
        a, b = M.introduced_a.astype(float), M.introduced_b.astype(float)
    dlt = a - b; n = len(dlt)
    return dlt.mean(), (1.96 * dlt.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan, n


def main():
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    B = baselines(); runs = graph_runs()
    allrows = []
    for task in TASKS:
        if not B.get(task):
            print(f"\n{NAMES[task]}: original-method decisions missing, skipped"); continue
        rows, per = [], {}
        doc = {cs: dict(t=r["t"], d=r["d"], s=r["d"]) for cs, r in B[task].items()}
        for name, D in [("documented", doc), ("combined (original)", B[task])] + \
                       [(f"GNN {run}", per_run[task]) for run, per_run in runs.items() if per_run.get(task)]:
            m, R = metrics(D); m["method"] = name; rows.append(m); per[name] = R
        T = pd.DataFrame(rows).set_index("method")
        print(f"\n===== {NAMES[task]}  ({T.cases.iloc[0]} cases; percent unless noted) =====")
        print(T.drop(columns="cases").round(3).to_string())
        print("paired vs the original combination (95% CI treats cases as independent):")
        for name, R in per.items():
            if name.startswith("GNN"):
                c = paired(R, per["combined (original)"], "correction"); i = paired(R, per["combined (original)"], "introduced")
                print(f"  {name:>24s}: correction rate {c[0]:+6.2f} ± {c[1]:.2f} points,"
                      f" introduced errors per case {i[0]:+6.2f} ± {i[1]:.2f}   (n={c[2]})")
        T["task"] = task; allrows.append(T.reset_index())
    if allrows:
        path = os.path.join(ROOT, f"metrics{QS}.csv")
        pd.concat(allrows).to_csv(path, index=False); print("\nsaved", path)


if __name__ == "__main__":
    main()
