"""Score the cases of one scenario and one use case with a trained network, decode, refine, and keep every decision.

    python evaluate.py <scenario> <network> <use case> <part> [--variants final,original,...]

part = 0 .. config.PARTS[use case] - 1 (cases are split as index % parts). The job runs in the environment of the
scenario (data.scenario_env); started from a shell, it sets that environment itself.
Variants (config.VARIANTS): the refinement of the method ("final", Section 3.4 of the paper), the refinement of the
combined method ("original"), the sensitivity settings and "oracle" (the refinement started from the true topology,
plus the change of the residual when each element of the true topology is flipped: the identifiability check) and
"none" (no decoding and no refinement: every element on its own, p > 0.5 or the most probable feeder / phase).
Output: <FM_WORK>/results/<scenario>/<network>/<variant>/<use case>_<part>.pkl, a list with one dict per case:
  case, group, metrics of the decoded topology (*_dec) and of the refined one, and per element (in the order of the
  candidate list): t true state, d register state (-1 = not recorded), p probability, s_dec, s refined state.
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

import config as C

ap = argparse.ArgumentParser()
ap.add_argument("scenario"); ap.add_argument("network"); ap.add_argument("uc"); ap.add_argument("part", type=int)
ap.add_argument("--variants", default="final")
A = ap.parse_args()
if os.environ.get("FM_SCENARIO") != A.scenario or os.environ.get("FM_UC") != A.uc:   # run in the scenario's env
    import data
    e = data.scenario_env(A.scenario, A.uc); e["FM_UC"] = A.uc
    import subprocess                                  # (not os.execve: on Windows it does not wait)
    sys.exit(subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(__file__)] + sys.argv[1:], env=e).returncode)

sys.argv = sys.argv[:1]
import model as MD  # noqa: E402

sys.path.insert(0, os.path.join(C.CM, "simbench")); sys.path.insert(0, os.path.join(C.CM, "far_west"))
from paths import SB_WORK  # noqa: E402

UC, TASK = A.uc, C.TASK[A.uc]
VARIANTS = [v for v in A.variants.split(",") if not (v in C.TSO_ONLY_VARIANTS and UC not in C.TSO)]


def settings(v):
    """(gate (lo, hi) or None, minimum gain, pmax or None, start from truth) of a variant for this use case."""
    s = C.VARIANTS[v]
    if s.get("gate") == "original":                      # the combined method (RESULTS.md, METHOD.md)
        return dict(dso1=((0.05, 0.95), 0.01), dso2=(None, 0.0), dso3=((0.0, 0.95), 0.05), dso4=((0.05, 0.95), 0.01),
                    tso1=((0.05, 0.95), 0.01), tso4=((0.05, 0.95), 0.01))[UC] + (None, False)
    return (None, s["tau"], s.get("pmax"), bool(s.get("oracle")))


def threshold(v):
    """True for the variant without steps 3 and 4 (experiment I)."""
    return bool(C.VARIANTS[v].get("threshold"))


# ------------------------------------------------------------------ use case 1: LV lines
def run_dso1(cases, P, meta, var):
    import networkx as nx
    import exp_final_lv as F
    L = F.L
    Cx = pickle.load(open(f"{SB_WORK}/lv_ctx_class_0.5_tdm_month.pkl", "rb"))
    gate, mg, _, oracle = settings(var)
    F.GATE = gate if gate else (-1.0, 2.0)
    out = []
    for cs in cases:
        c = Cx[cs]; edges = meta[cs]["edges"]; p = P[cs]; L.MASK = c.get("mask")
        te = {frozenset(e) for e in c["tg"].edges()}; de = {frozenset(e) for e in c["doc"].edges()}
        unk = np.isclose(GR[cs]["xe"][GR[cs]["tk"] >= 0][:, 5], 0.5)
        t0 = time.time()
        if threshold(var):                              # no decoding, no refinement: the lines with p > 0.5
            Gd = nx.Graph(); Gd.add_nodes_from(c["nodes"]); Gd.add_edges_from(c["fixed"])
            Gd.add_edges_from(e for e, q in zip(edges, p) if q > 0.5)
            Gr = Gd
        else:
            Gd = L.decode(c["nodes"], c["fixed"], edges, p)
            start = nx.Graph(c["tg"]) if oracle else Gd
            Gr = F.refine(start, set(edges), c, p=None if oracle else dict(zip(edges, p)), min_gain=mg, max_iter=1000)
        vec = lambda G: np.array([int(frozenset(e) in {frozenset(x) for x in G.edges()}) for e in edges])
        avail = te & ({frozenset(e) for e in edges} | {frozenset(e) for e in c["fixed"]})
        r = dict(case=cs, group=meta[cs]["group"], acc_dec=F.share(Gd, c["tg"]), acc=F.share(Gr, c["tg"]),
                 acc_reg=F.share(c["doc"], c["tg"]), ceiling=len(avail) / len(te), moves=Gr.graph.get("moves", 0),
                 limit=int(Gr.graph.get("stopped") == "limit"), seconds=time.time() - t0,
                 t=np.array([int(frozenset(e) in te) for e in edges]),
                 d=np.where(unk, -1, np.array([int(frozenset(e) in de) for e in edges])), p=p, s_dec=vec(Gd), s=vec(Gr))
        r["exact"] = int(r["acc"] == 1.0); r["exact_dec"] = int(r["acc_dec"] == 1.0)
        if oracle:                                      # identifiability: change of J when one true state is flipped
            T = {frozenset(e) for e in c["tg"].edges()}
            sv = F.sigmas(c, T)
            J = lambda es: L.resid_J(L.zred(c["nodes"], es, c["par"], c["med"], c["root"]), c["P"], c["Q"], c["V"], None, sv, 1.0)
            J0 = J(T)
            r["dj_truth"] = np.array([(J0 - J(T ^ {frozenset(e)})) / J0 for e in edges])
        out.append(r)
    return out


# ------------------------------------------------------------------ use case 2: customer -> feeder
def correct_uc2(Pc, head, lab, K, free, mg, max_moves=1000):
    """Power-balance refinement (exp_final_feeder.py): best single customer move while the relative gain > mg."""
    lab = lab.copy(); moves = 0
    R = head - np.stack([Pc[:, lab == f].sum(1) for f in range(K)], 1)
    for _ in range(max_moves):
        best, bi, bf = mg * (R ** 2).sum(), None, None
        for i in np.where(free)[0]:
            a = lab[i]; p = Pc[:, i]; base = (R[:, a] ** 2).sum()
            for f in range(K):
                if f == a:
                    continue
                g = base + (R[:, f] ** 2).sum() - ((R[:, a] + p) ** 2).sum() - ((R[:, f] - p) ** 2).sum()
                if g > best:
                    best, bi, bf = g, i, f
        if bi is None:
            break
        R[:, lab[bi]] += Pc[:, bi]; R[:, bf] -= Pc[:, bi]; lab[bi] = bf; moves += 1
    return lab, moves


def assign_rows(cases, P, Mfun, refine, var, extra=None):
    gate, mg, _, oracle = settings(var)
    out = []
    for cs in cases:
        truth, doc, Mx, ctx = Mfun(cs)
        dec = Mx.argmax(1)
        free = np.ones(len(dec), bool) if gate is None else Mx.max(1) < gate[1]
        t0 = time.time()
        s, moves = (dec.copy(), 0) if threshold(var) else refine(ctx, truth.copy() if oracle else dec, free, mg)
        K = Mx.shape[1]
        oh = lambda lab: (np.asarray(lab)[:, None] == np.arange(K)[None, :]).astype(int).ravel()
        dd = np.where(np.asarray(doc)[:, None] < 0, -1, oh(doc).reshape(-1, K)).ravel()
        r = dict(case=cs, group=cs.split("#")[0], acc_dec=(dec == truth).mean(), acc=(s == truth).mean(),
                 acc_reg=(doc == truth).mean(), moves=moves, seconds=time.time() - t0,
                 t=oh(truth), d=dd, p=Mx.ravel(), s_dec=oh(dec), s=oh(s))
        r["exact"] = int(r["acc"] == 1.0); r["exact_dec"] = int(r["acc_dec"] == 1.0)
        if oracle and extra:
            r.update(extra(ctx, truth))
        out.append(r)
    return out


def run_dso2(cases, P, meta, var):
    D = pickle.load(open(f"{SB_WORK}/uc2_cache_month.pkl", "rb"))

    def Mfun(cs):
        truth, doc, Pc, head, K = D["cases"][cs]
        g = D["X"][D["X"].case == cs].sort_values(["i", "f"])
        Mx = np.zeros((int(g.i.max()) + 1, K)); Mx[g.i.values, g.f.values] = P[cs]
        return np.asarray(truth), np.asarray(doc), Mx, (np.asarray(Pc, float), np.asarray(head, float), K)

    def refine(ctx, lab, free, mg):
        return correct_uc2(ctx[0], ctx[1], lab, ctx[2], free, mg)

    def ident(ctx, truth):                             # relative change of the balance residual for each single move
        Pc, head, K = ctx
        R = head - np.stack([Pc[:, truth == f].sum(1) for f in range(K)], 1); J0 = (R ** 2).sum()
        g = np.zeros((len(truth), K))
        for i in range(len(truth)):
            a = truth[i]
            for f in range(K):
                if f != a:
                    g[i, f] = ((R[:, a] ** 2).sum() + (R[:, f] ** 2).sum() - ((R[:, a] + Pc[:, i]) ** 2).sum()
                               - ((R[:, f] - Pc[:, i]) ** 2).sum()) / J0
        return dict(dj_truth=g.ravel())
    return assign_rows(cases, P, Mfun, refine, var, ident)


# ------------------------------------------------------------------ use case 3: customer -> phase
def run_dso3(cases, P, meta, var):
    D = pickle.load(open(f"{SB_WORK}/uc3_cache_month.pkl", "rb"))
    DM = MD.DM
    gate, _, _, _ = settings(var)
    rounds = 6 if gate is not None else 1000

    def Mfun(cs):
        e = D[cs]; g = e["X"].sort_values(["i", "ph"])
        Mx = np.zeros((int(g.i.max()) + 1, 3)); Mx[g.i.values, g.ph.values] = P[cs]
        c = {k: (v.astype(complex) if k == "S" else (v.astype(float) if k in ("Vc", "Vs") else v)) for k, v in e["c"].items()}
        return np.asarray(e["truth"]), np.asarray(e["doc"]), Mx, (c, e["Zc"].astype(complex))

    def refine(ctx, lab, free, mg):
        c, Zc = ctx; lab = lab.copy(); n = 0
        for n in range(1, rounds + 1):                 # simultaneous moves (DM.refine_uc3, with the round count)
            R = DM.physics_resid_uc3(c, Zc, lab)
            cur = R[np.arange(len(lab)), lab]
            move = free & (cur > (1 + mg) * R.min(1))
            if not move.any():
                n -= 1; break
            lab[move] = R.argmin(1)[move]
        return lab, n

    def ident(ctx, truth):                             # own residual against the best other phase, at the truth
        c, Zc = ctx; R = DM.physics_resid_uc3(c, Zc, truth)
        return dict(dj_truth=(R / R[np.arange(len(truth)), truth][:, None]).ravel())
    return assign_rows(cases, P, Mfun, refine, var, ident)


# ------------------------------------------------------------------ use case 4: MV open points
def run_dso4(cases, P, meta, var):
    import exp_final_mv as FMV
    import exp_mv as Mv
    gate, mg, _, oracle = settings(var)
    _, ctx, _ = FMV.data()
    infos = {c: Mv.net_info(c) for c in Mv.MV_NETS}
    out = []
    for cs in cases:
        code, c_ = cs.split("#")[0], int(cs.split("#")[1]); info = infos[code]; cx = ctx[cs]
        nodes, Vn, Pm, Qm = FMV.meas(code, info, c_)
        nodes, Vm, _, Pm, Qm = Mv.augment(info, nodes, Vn.values, None, Pm, Qm)
        cand = meta[cs]["cand"]; p = P[cs][: len(cand)]
        dec = Mv.decode(info, nodes, p, cand)
        if threshold(var):                              # no decoding: each ring line on its own
            dec = np.asarray(dec).copy(); dec[cand] = (np.asarray(p) > 0.5).astype(dec.dtype)
        truth, doc = np.asarray(cx["truth"]), np.asarray(cx["doc"])
        free = set(cand) if gate is None else {k for k, q in zip(cand, p) if gate[0] < q < gate[1]}
        orig = Mv.swap_gains

        def swaps(*a, **kw):                           # exchanges among the free ring lines only
            J0, best, sw = orig(*a, **kw)
            return J0, best, [x for x in sw if x[1] in free and x[2] in free]
        Mv.swap_gains = swaps
        t0 = time.time()
        try:
            start = truth.copy() if oracle else np.asarray(dec)
            s = start.copy() if threshold(var) else Mv.greedy_exchange(
                nodes, info, start, Pm, Qm, Vm, None, adaptive=True, min_gain=mg, max_iter=6 if gate is not None else 1000)
        finally:
            Mv.swap_gains = orig
        s = np.asarray(s); md, mr = FMV.metrics(np.asarray(dec), truth, doc), FMV.metrics(s, truth, doc)
        r = dict(case=cs, group=code, acc_dec=md["acc"], acc=mr["acc"], acc_reg=FMV.metrics(doc, truth, doc)["acc"],
                 open_found_dec=md["open_found"], open_found=mr["open_found"], false_open_dec=md["false_open"],
                 false_open=mr["false_open"], exact_dec=md["exact"], exact=mr["exact"],
                 moves=int((s != start).sum() // 2), seconds=time.time() - t0,
                 t=truth[cand], d=doc[cand], p=p, s_dec=np.asarray(dec)[cand], s=s[cand])
        out.append(r)
    return out


# ------------------------------------------------------------------ transmission: branch states, misplaced outage
def tso_rows(cases, P, meta, var, load_case):
    import fw_ac as Fa
    import pipeline as PLf
    gate, mg, pmax, oracle = settings(var)
    os.environ["FWPMAX"] = str(pmax if pmax is not None else 2.0)
    out = []
    for cs in cases:
        c = load_case(meta[cs]["n"]); p = P[cs]
        truth, doc = np.asarray(c["truth"]), np.asarray(c["doc"])
        sub = slice(None, None, 3); va = None if c.get("Va") is None else c["Va"][sub]
        t0 = time.time()
        if threshold(var):                              # no decoding, no refinement: the branches with p > 0.5
            dec = (np.asarray(p) > 0.5).astype(int); s = dec.copy(); last = dict(moves=0, limit=0)
        else:
            dec = PLf.decode(p)
            start = truth.copy() if oracle else dec
            s = Fa.refine(start, c["S"][sub], c["Vm"][sub], p=None if oracle else p,
                          gate=gate if gate else (-1.0, 2.0), top=0, Va=va, min_gain=mg, max_iter=6 if gate else 1000)
            last = dict(Fa.refine.last); s = np.asarray(s)
        unk = np.isclose(GR[cs]["xe"][:, 5], 0.5)
        r = dict(case=cs, group=meta[cs]["group"], seconds=time.time() - t0, moves=last["moves"], limit=last["limit"],
                 t=truth, d=np.where(unk, -1, doc), p=p, s_dec=np.asarray(dec), s=s)
        for tag, st in (("_dec", np.asarray(dec)), ("", s), ("_reg", doc)):
            r["acc" + tag] = (st == truth).mean(); r["exact" + tag] = int((st == truth).all())
            r["out_found" + tag] = int(((st == 0) & (truth == 0)).sum()); r["false_out" + tag] = int(((st == 0) & (truth == 1)).sum())
        r["out_total"] = int((truth == 0).sum())
        if oracle:                                      # identifiability: Delta J of every branch flipped at the truth
            X = Fa.features(truth, c["Vm"], c["S"], c.get("Va"))
            r["dj_truth"] = np.clip(np.nan_to_num(X["dJ"].values, nan=0.0, posinf=1.0, neginf=-10.0), -10, 1)
        out.append(r)
    return out


def run_tso1(cases, P, meta, var):
    import exp_final_fw as EF
    Cl = EF.load("uc1")
    return tso_rows(cases, P, meta, var, lambda n: Cl[n])


def run_tso4(cases, P, meta, var):
    import glob
    import exp_final_fw7 as F7
    files = sorted(glob.glob(f"{F7.SRC_OUT}/case_*.pkl"))
    return tso_rows(cases, P, meta, var, lambda n: pickle.load(open(files[n], "rb")))


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    spec = C.NETS[A.network]
    GALL, MALL = MD.load_graphs({UC: A.scenario}, spec.get("mask"))
    GR = {k[1]: g for k, g in GALL.items()}; META = {k[1]: m for k, m in MALL.items()}
    allc = sorted(GR); mine = [cs for i, cs in enumerate(allc) if i % C.PARTS[UC] == A.part]
    nets = MD.load_networks(A.network)
    P = {}
    for cs in mine:
        g = GR[cs]; p = MD.predict(nets, g, META[cs]["fold"])
        P[cs] = p[g["tk"] == TASK]
    for v in VARIANTS:
        out_dir = os.path.join(C.FM_WORK, "results", A.scenario, A.network, v)
        path = os.path.join(out_dir, f"{UC}_{A.part}.pkl")
        if os.path.exists(path):
            print("exists", path); continue
        os.makedirs(out_dir, exist_ok=True)
        t = time.time()
        rows = globals()[f"run_{UC}"](mine, P, META, v)
        pickle.dump(rows, open(path, "wb"))
        acc = np.mean([r["acc"] for r in rows]) if rows else float("nan")
        print(f"[eval] {A.scenario} {A.network} {v} {UC} part {A.part}: {len(rows)} cases, accuracy {100 * acc:.2f}% "
              f"({time.time() - t:.0f} s)", flush=True)
