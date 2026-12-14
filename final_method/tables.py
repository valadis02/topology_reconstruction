"""Tables of the paper from the results of evaluate.py and the baselines of data.py.

    python tables.py            prints every table and writes <FM_WORK>/tables/<name>.csv and tables.md

Accuracy per use case (in %): dso1 share of lines in the right state (min of precision and recall of the line set),
dso2 / dso3 customers on the right feeder / phase, dso4 ring lines in the right state, tso1 / tso4 branches in the
right state. Paired differences: mean over the cases of the per-case difference, 95% interval 1.96 sd / sqrt(n).
"""
import glob
import json
import os
import pickle

import numpy as np
import pandas as pd

import config as C

OUT = os.path.join(C.FM_WORK, "tables")
NAMES = {"dso1": "DSO 1 LV lines", "dso2": "DSO 2 customer-feeder", "dso3": "DSO 3 customer-phase",
         "dso4": "DSO 4 MV open points", "tso1": "TSO 1 branch states", "tso4": "TSO 4 misplaced outage"}
MD_LINES = []


# ------------------------------------------------------------------ loading
def results(s, net, var, uc):
    rows = []
    for f in sorted(glob.glob(os.path.join(C.FM_WORK, "results", s, net, var, f"{uc}_*.pkl"))):
        rows += pickle.load(open(f, "rb"))
    return rows


def frame(rows):
    return pd.DataFrame([{k: v for k, v in r.items() if np.isscalar(v) or isinstance(v, str)} for r in rows])


def baseline(s, uc):
    """Register, Variance-Distance Spanning Tree and the combined method (random forest) on the same cases."""
    w = os.path.join(C.WORK, f"fm_{s}")
    try:
        if uc == "dso1":
            R = pd.concat([pd.read_csv(f) for f in glob.glob(f"{w}/simbench/final_lv_month/res_*.csv")])
            vd = [c for c in R.columns if c.startswith("variance_distance")]
            return pd.DataFrame(dict(case=R.case, register=R.documented, vdst=R[vd[0]] if vd else np.nan, cm=R.combined))
        if uc in ("dso2", "dso3"):
            name = "feeder" if uc == "dso2" else "phase"
            R = pd.read_csv(f"{w}/simbench/final_{name}_ext_month.csv")
            return pd.DataFrame(dict(case=R.case, register=R.documented,
                                     vdst=R.get("variance_distance_spanning_tree", np.nan), cm=R.combined))
        if uc == "dso4":
            R = pd.concat([pd.read_csv(f) for f in glob.glob(f"{w}/simbench/final_mv85_month/res_*.csv")])
            P = R.pivot_table(index="case", columns="method", values="acc").reset_index()
            return pd.DataFrame(dict(case=P.case, register=P.documented, vdst=P.variance_distance_spanning_tree, cm=P.combined))
        if uc in ("tso1", "tso4"):
            if uc == "tso1":
                files = sorted(glob.glob(f"{w}/far_west/final_fw_month/uc1_*.json")); names = None
            else:
                files = sorted(glob.glob(f"{w}/far_west/final_fw7_month/res_*.json"))
                meta = pickle.load(open(os.path.join(C.FM_WORK, "graphs", s, "tso4.pkl"), "rb"))["meta"]
                names = {m["n"]: cs for cs, m in meta.items()}
            rows = []
            for f in files:
                r = json.load(open(f)); t = np.array(r["truth"])
                cs = r.get("case") or names.get(int(os.path.basename(f)[4:7]))
                rows.append(dict(case=cs, register=(np.array(r["doc"]) == t).mean(),
                                 vdst=(np.array(r["variance_distance_spanning_tree"]) == t).mean(),
                                 cm=(np.array(r["combined"]) == t).mean()))
            return pd.DataFrame(rows) if rows else None
    except (ValueError, FileNotFoundError, KeyError):
        return None


def paired(a, b):
    d = 100 * (np.asarray(a, float) - np.asarray(b, float)); d = d[~np.isnan(d)]
    if len(d) < 2:
        return ""
    return f"{d.mean():+.2f} ± {1.96 * d.std(ddof=1) / np.sqrt(len(d)):.2f}"


def show(name, df, note=""):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    try:
        body = df.to_markdown(index=False, floatfmt=".2f")
    except ImportError:                                  # no tabulate package
        body = df.round(2).to_string(index=False)
    txt = f"\n## {name}\n" + (note + "\n\n" if note else "\n") + body + "\n"
    print(txt); MD_LINES.append(txt)


def acc(rows, key="acc"):
    return 100 * np.mean([r[key] for r in rows]) if rows else np.nan


# ------------------------------------------------------------------ operational metrics
def beyond(rows):
    """Corrections of the register, inspection ranking and calibration of q_e (elements with a recorded state)."""
    if not rows:
        return {}
    corr = intro = ch = good = 0; nerr = 0; q_all, w_all = [], []
    for r in rows:
        t, d, s, p = map(np.asarray, (r["t"], r["d"], r["s"], r["p"]))
        k = d >= 0; err = (d != t) & k
        nerr += err.sum(); corr += (err & (s == t)).sum(); intro += ((~err) & k & (s != t)).sum()
        ch += ((s != d) & k).sum(); good += ((s != d) & k & (s == t)).sum()
        q = np.where(d == 1, 1 - p, p)[k]; q_all.append(q); w_all.append(err[k])
    q, w = np.concatenate(q_all), np.concatenate(w_all).astype(int)
    from sklearn.metrics import roc_auc_score
    order = np.argsort(-q); n30 = int(round(0.3 * len(q)))
    return dict(corrected=100 * corr / max(nerr, 1), introduced_per_case=intro / len(rows),
                change_precision=100 * good / max(ch, 1), exact=100 * np.mean([r["exact"] for r in rows]),
                auc=roc_auc_score(w, q) if 0 < w.sum() < len(w) else np.nan, brier=np.mean((q - w) ** 2),
                found_at_30=100 * w[order[:n30]].sum() / max(w.sum(), 1))


# ------------------------------------------------------------------ tables
def table_A():
    rows, ops = [], []
    for uc in C.UCS:
        base = baseline("base", uc)
        F = {n: frame(results("base", n, "final", uc)) for n in ("shared", f"st_{uc}", "nophys", "dso_only")}
        O = frame(results("base", "shared", "original", uc))
        sh = F["shared"]
        r = dict(use_case=NAMES[uc])
        if base is not None and len(sh):
            m = sh.merge(base, on="case", how="left")
            r.update(register=100 * m.register.mean(), vdst=100 * m.vdst.mean(), cm=100 * m.cm.mean())
            r["shared_minus_cm"] = paired(m.acc, m.cm)
        if len(sh):
            r.update(shared_decoded=100 * sh.acc_dec.mean(), shared_original_ref=100 * O.acc.mean() if len(O) else np.nan,
                     shared=100 * sh.acc.mean(), exact=100 * sh.exact.mean())
        st = F[f"st_{uc}"]
        if len(st) and len(sh):
            m = sh.merge(st[["case", "acc"]], on="case", suffixes=("", "_st"))
            r.update(single_task=100 * st.acc.mean(), shared_minus_single=paired(m.acc, m.acc_st))
        for n in ("nophys", "dso_only"):
            if len(F[n]):
                r[n] = 100 * F[n].acc.mean()
        if len(sh):
            r["seconds_per_case"] = sh.seconds.mean()
        rows.append(r)
        ops.append(dict(use_case=NAMES[uc], **beyond(results("base", "shared", "final", uc))))
    show("A_main", pd.DataFrame(rows), "Accuracy (%) on the main experiments; shared = the method (Section 3).")
    show("A_beyond_accuracy", pd.DataFrame(ops), "Register corrections, inspection and calibration of q_e (shared network).")


def table_B():
    rows = []
    for uc in C.UCS:
        r = dict(use_case=NAMES[uc])
        for s, lab in (("err70", "70"), ("base", "80"), ("err90", "90")):
            res = results(s, "shared", "final", uc); b = baseline(s, uc)
            if res:
                r[f"shared_{lab}"] = acc(res)
            if b is not None:
                r[f"cm_{lab}"] = 100 * b.cm.mean(); r[f"register_{lab}"] = 100 * b.register.mean()
        own = results("err70", "own_err70", "final", uc)
        if own:
            r["trained_at_70_test_70"] = acc(own)
        rows.append(r)
    show("B_error_rate", pd.DataFrame(rows), "Accuracy (%) against the share of correct register entries; the network is "
         "trained at 80% unless stated.")


def table_C():
    rows = []
    for uc in C.UCS:
        r = dict(use_case=NAMES[uc])
        for s, lab in (("sigv02", "V class 0.2"), ("base", "V class 0.5, PQ 1% (main)"), ("sigv10", "V class 1.0"),
                       ("sigpq2", "PQ 2%")):
            res = results(s, "shared", "final", uc); b = baseline(s, uc)
            r[lab] = acc(res) if res else np.nan
            r[f"CM, {lab}"] = 100 * b.cm.mean() if b is not None else np.nan
        rows.append(r)
    show("C_meter_accuracy", pd.DataFrame(rows), "Accuracy (%) of the method and of the combined method (CM).")


def table_D():
    rows = []
    for s, lab in (("unk30", "30% of the states not recorded"), ("miss50", "list lacks half of the omitted real lines"),
                   ("realistic", "realistic register (spare cables, wrong lengths)")):
        for uc in C.SCENARIOS[s]["ucs"]:
            res = results(s, "shared", "final", uc)
            if not res:
                continue
            f, b = frame(res), baseline(s, uc)
            ref = results("base", "shared", "final", uc)
            r = dict(scenario=lab, use_case=NAMES[uc], shared=100 * f.acc.mean(), exact=100 * f.exact.mean(),
                     cm=100 * b.cm.mean() if b is not None else np.nan, main_scenario=acc(ref) if ref else np.nan)
            if "ceiling" in f:
                r["ceiling"] = 100 * f.ceiling.mean()
            own = frame(results(s, f"own_{s}", "final", uc))
            if len(own):                                   # network trained on the same kind of register
                r.update(trained_same_register=100 * own.acc.mean(), exact_trained_same_register=100 * own.exact.mean(),
                         decoded=100 * f.acc_dec.mean(), decoded_trained_same_register=100 * own.acc_dec.mean())
            rows.append(r)
    show("D_incomplete_register", pd.DataFrame(rows), "ceiling: the best accuracy the candidate list allows; shared is "
         "trained on the main scenario, trained_same_register on the same kind of register as the test; decoded: before "
         "the refinement.")


def table_E():
    rows = []
    for s, lab in (("meter_cust", "LV: customers only"), ("meter75", "75% metered"), ("meter50", "50% metered")):
        for uc in C.SCENARIOS[s]["ucs"]:
            sh, own, b = results(s, "shared", "final", uc), results(s, f"own_{s}", "final", uc), baseline(s, uc)
            if sh or own:
                ref = results("base", "shared", "final", uc)
                rows.append(dict(metering=lab, use_case=NAMES[uc], full_metering=acc(ref) if ref else np.nan,
                                 trained_full_metering=acc(sh) if sh else np.nan,
                                 trained_same_metering=acc(own) if own else np.nan,
                                 cm=100 * b.cm.mean() if b is not None else np.nan))
    show("E_partial_metering", pd.DataFrame(rows))


def table_F():
    rows = []
    for uc in C.UCS:
        orc, fin = results("base", "shared", "oracle", uc), results("base", "shared", "final", uc)
        if not orc:
            continue
        f = frame(orc)
        r = dict(use_case=NAMES[uc], truth_kept=100 * np.mean((f.acc == 1) & (f.moves == 0)),
                 accuracy_from_truth=100 * f.acc.mean(), method=acc(fin) if fin else np.nan)
        dj = [np.asarray(x["dj_truth"]) for x in orc if "dj_truth" in x]
        if dj and uc in ("dso1", "tso1", "tso4"):         # flipping the true state changes J by less than tau
            r["weak_elements_%"] = 100 * np.mean(np.concatenate([d > -C.TAU for d in dj]))
        elif dj and uc == "dso2":                          # a customer whose best move changes J by less than tau
            weak = []
            for x, d in zip(orc, dj):
                t = np.asarray(x["t"]); n = int(t.sum()); K = len(t) // n
                weak.append(np.where(t.reshape(n, K).astype(bool), -np.inf, d.reshape(n, K)).max(1) > -C.TAU)
            r["weak_elements_%"] = 100 * np.mean(np.concatenate(weak))
        elif dj and uc == "dso3":
            r["weak_elements_%"] = 100 * np.mean(np.concatenate(
                [np.where(np.asarray(x["t"]).reshape(-1, 3).astype(bool), np.inf, d.reshape(-1, 3)).min(1) < 1 + C.TAU
                 for x, d in zip(orc, dj)]))
        rows.append(r)
    show("F_identifiability", pd.DataFrame(rows), "truth_kept: share of cases where the refinement started from the "
         "true topology makes no move; weak elements: flipping the true state changes the residual by less than tau.")


def table_G():
    rows = []
    for uc in C.UCS:
        r = dict(use_case=NAMES[uc])
        for v in ("tau0", "tau1e-4", "final", "tau1e-2"):
            res = results("base", "shared", v, uc)
            r["tau=" + {"tau0": "0", "tau1e-4": "1e-4", "final": "1e-3 (method)", "tau1e-2": "1e-2"}[v]] = acc(res) if res else np.nan
        if uc in C.TSO:
            for v in ("pmax0.95", "final", "pmax0.999", "pmaxnone"):
                res = results("base", "shared", v, uc)
                r["pmax=" + {"pmax0.95": "0.95", "final": "0.99 (method)", "pmax0.999": "0.999", "pmaxnone": "none"}[v]] = acc(res) if res else np.nan
        for s, lab in (("dwin1", "window 1"), ("base", "window 4 h (method)"), ("dwin30", "window 7.5 h / 8 h")):
            res = results(s, "shared", "final", uc)
            if res:
                r[lab] = acc(res)
        rows.append(r)
    show("G_sensitivity", pd.DataFrame(rows), "Accuracy (%) of the method with one setting changed.")


def table_H():
    rows = []
    for uc in C.FEWSHOT_UCS:
        full = frame(results("base", "shared", "final", uc)); b = baseline("base", uc)
        for pct in C.FEWSHOT_PCT:
            fs, fx = frame(results("base", f"fs_{uc}_{pct}", "final", uc)), frame(results("base", f"fsx_{uc}_{pct}", "final", uc))
            if not len(fs) and not len(fx):
                continue
            r = dict(use_case=NAMES[uc], training_cases=f"{pct}%",
                     register=100 * b.register.mean() if b is not None else np.nan,
                     from_scratch=100 * fx.acc.mean() if len(fx) else np.nan,
                     exact_from_scratch=100 * fx.exact.mean() if len(fx) else np.nan,
                     fine_tuned=100 * fs.acc.mean() if len(fs) else np.nan,
                     exact_fine_tuned=100 * fs.exact.mean() if len(fs) else np.nan,
                     all_cases_shared=100 * full.acc.mean() if len(full) else np.nan)
            if len(fs) and len(fx):
                m = fs.merge(fx[["case", "acc"]], on="case", suffixes=("", "_x"))
                r["fine_tuned_minus_scratch"] = paired(m.acc, m.acc_x)
            rows.append(r)
    show("H_new_use_case_few_cases", pd.DataFrame(rows), "A use case added with few training cases: the network trained "
         "on the other five use cases and fine-tuned, against the same cases from scratch (same seeds, same test cases); "
         "all_cases_shared: the shared network trained on every case.")


def table_I():
    rows = []
    for uc in C.UCS:
        sh, sn, rw, rf = (frame(results("base", n, v, uc)) for n, v in
                          (("shared", "final"), ("shared", "none"), ("raw", "none"), ("raw", "final")))
        b = baseline("base", uc)
        r = dict(use_case=NAMES[uc])
        if b is not None:
            r.update(register=100 * b.register.mean(), vdst=100 * b.vdst.mean(), cm=100 * b.cm.mean())
        for f, lab in ((rw, "end_to_end_raw"), (sn, "method_inputs_no_steps_3_4"), (rf, "raw_inputs_with_steps_3_4"),
                       (sh, "method")):
            if len(f):
                r[lab] = 100 * f.acc.mean(); r[f"exact_{lab}"] = 100 * f.exact.mean()
        if len(sh) and len(rw):
            m = sh.merge(rw[["case", "acc"]], on="case", suffixes=("", "_raw"))
            r["method_minus_raw"] = paired(m.acc, m.acc_raw)
        if len(sh) and len(rf):                            # what Step 1 adds within the full method
            m = sh.merge(rf[["case", "acc"]], on="case", suffixes=("", "_rf"))
            r["method_minus_raw_with_steps_3_4"] = paired(m.acc, m.acc_rf)
        rows.append(r)
    show("I_end_to_end_baseline", pd.DataFrame(rows), "end_to_end_raw: the same network on the register, the "
         "spread / mean of V, P, Q, voltage correlations and line data (no variance distance, spanning-tree or residual "
         "inputs), every element on its own; method_inputs_no_steps_3_4: the method's network without decoding and "
         "refinement; raw_inputs_with_steps_3_4: the end-to-end network followed by decoding and refinement (the method "
         "without Step 1); method: the full method.")


if __name__ == "__main__":
    for t in (table_A, table_B, table_C, table_D, table_E, table_F, table_G, table_H, table_I):
        try:
            t()
        except Exception as ex:                          # a table with missing inputs must not stop the others
            print(f"{t.__name__}: skipped ({type(ex).__name__}: {ex})")
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "tables.md"), "w").write("".join(MD_LINES))
    print("tables in", OUT)
