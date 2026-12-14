"""Figures of the paper drawn from the results of final_method (main scenario, shared network).

    python figures.py            # writes FM_WORK/figures/fig_lv_example.pdf, fig_tso_example.pdf, fig_inspection.pdf

fig_lv_example   one LV feeder (DSO 1): the register, the end-to-end network (experiment I, variant "none") and
                 PG-TopoReg, on the SimBench bus coordinates. The case is the one with the median accuracy of
                 PG-TopoReg among the cases of feeders with at least 30 buses (printed, for the caption).
fig_tso_example  the Far West area (TSO 1): the register and PG-TopoReg, schematic layout; branches whose flip at
                 the true topology changes the residual by less than tau (experiment F) are marked. Median case.
fig_inspection   share of the register errors found against the share of entries verified, most doubtful first
                 (q_e), pooled over the cases of each use case, as in table A_beyond_accuracy.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pg", default="shared"); ap.add_argument("--pg-variant", default="final")
ap.add_argument("--raw", default="raw"); ap.add_argument("--raw-variant", default="none")
ap.add_argument("--only", default="lv,tso,inspection")
A = ap.parse_args()

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 9, "pdf.fonttype": 42})
GOOD, BAD, OFF, WEAK = "#2e7d32", "#c62828", "#bdbdbd", "#ef8f00"
OUT = os.path.join(C.FM_WORK, "figures"); os.makedirs(OUT, exist_ok=True)


def results(net, var, uc):
    import glob
    rows = []
    for f in sorted(glob.glob(os.path.join(C.FM_WORK, "results", "base", net, var, f"{uc}_*.pkl"))):
        rows += pickle.load(open(f, "rb"))
    return {r["case"]: r for r in rows}


# ------------------------------------------------------------------ DSO 1: one LV feeder
def fig_lv():
    import networkx as nx
    import simbench as sb
    pg, rw = results(A.pg, A.pg_variant, "dso1"), results(A.raw, A.raw_variant, "dso1")
    meta = pickle.load(open(os.path.join(C.FM_WORK, "graphs", "base", "dso1.pkl"), "rb"))["meta"]
    Cx = pickle.load(open(os.path.join(C.WORK, "fm_base", "simbench", "lv_ctx_class_0.5_tdm_month.pkl"), "rb"))
    cases = [cs for cs in pg if cs in rw and len(Cx[cs]["nodes"]) >= 30]
    if not cases:
        print("fig_lv_example: no results"); return
    acc = np.array([pg[cs]["acc"] for cs in cases]); med = np.median(acc)
    cs = cases[int(np.argmin(np.abs(acc - med) + 1e-9 * np.arange(len(acc))))]
    c, edges = Cx[cs], meta[cs]["edges"]
    code = cs.split("#")[0]; net = sb.get_simbench_net(code)
    geo = net.bus.geo if "geo" in net.bus else None
    pos = {}
    for b in c["nodes"]:
        if geo is not None and isinstance(geo.get(int(b)), str):
            pos[b] = tuple(json.loads(geo[int(b)])["coordinates"])
        elif hasattr(net, "bus_geodata") and int(b) in net.bus_geodata.index:
            pos[b] = (net.bus_geodata.x[int(b)], net.bus_geodata.y[int(b)])
    if len(pos) < len(c["nodes"]):                      # no coordinates: layout of the true tree
        pos = nx.kamada_kawai_layout(c["tg"])
    fixed = [frozenset(e) for e in c["fixed"]]
    E = [frozenset(e) for e in edges]
    true = {frozenset(e) for e in c["tg"].edges()}

    def panel(ax, on, title):
        on = set(on) | set(fixed)
        G = nx.Graph(); G.add_nodes_from(c["nodes"]); G.add_edges_from(tuple(e) for e in on)
        wrong = [e for e in on if e not in true]; miss = [e for e in true if e not in on]
        for e in set(E) - on - true:                     # candidates out of service, rightly
            a, b = tuple(e); ax.plot(*zip(pos[a], pos[b]), color=OFF, lw=0.6, ls=":", zorder=1)
        for e in on:
            a, b = tuple(e); ax.plot(*zip(pos[a], pos[b]), color=BAD if e in wrong else GOOD, lw=1.6, zorder=2)
        for e in miss:
            a, b = tuple(e); ax.plot(*zip(pos[a], pos[b]), color=BAD, lw=1.2, ls=(0, (3, 2)), zorder=2)
        iso = [n for n in c["nodes"] if n != c["root"] and not nx.has_path(G, n, c["root"])]
        loops = len(nx.cycle_basis(G))
        xs = np.array([pos[n] for n in c["nodes"]])
        ax.scatter(xs[:, 0], xs[:, 1], s=6, color="k", zorder=3)
        if iso:
            xi = np.array([pos[n] for n in iso]); ax.scatter(xi[:, 0], xi[:, 1], s=40, facecolors="none",
                                                            edgecolors=WEAK, lw=1.2, zorder=4)
        ax.scatter(*pos[c["root"]], s=50, marker="s", color="k", zorder=4)
        ax.set_title(f"{title}\n{len(wrong)} wrong, {len(miss)} missing\n{loops} loops, {len(iso)} buses cut off",
                     loc="left", fontsize=8)
        ax.set_aspect("equal"); ax.axis("off")

    reg = [e for e, d in zip(E, pg[cs]["d"]) if d == 1]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.4))
    panel(axs[0], reg, "(a) Register")
    panel(axs[1], [e for e, s in zip(E, rw[cs]["s"]) if s == 1], "(b) End-to-end network")
    panel(axs[2], [e for e, s in zip(E, pg[cs]["s"]) if s == 1], "(c) PG-TopoReg")
    h = [Line2D([], [], color=GOOD, lw=1.6, label="in service, right"),
         Line2D([], [], color=BAD, lw=1.6, label="in service, wrong"),
         Line2D([], [], color=BAD, lw=1.2, ls=(0, (3, 2)), label="real line missing"),
         Line2D([], [], color=OFF, lw=0.8, ls=":", label="candidate, out of service"),
         Line2D([], [], marker="s", color="k", ls="", label="transformer"),
         Line2D([], [], marker="o", mfc="none", mec=WEAK, ls="", label="bus cut off")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    f = os.path.join(OUT, "fig_lv_example.pdf"); fig.savefig(f, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
    print(f"fig_lv_example: {cs} ({len(c['nodes'])} buses), accuracy register {pg[cs]['acc_reg']:.4f}, "
          f"end-to-end {rw[cs]['acc']:.4f}, PG-TopoReg {pg[cs]['acc']:.4f}; median over {len(cases)} cases -> {f}")


# ------------------------------------------------------------------ TSO 1: Far West
def fig_tso():
    import networkx as nx
    pg, orc = results(A.pg, A.pg_variant, "tso1"), results(A.pg, "oracle", "tso1")
    G = pickle.load(open(os.path.join(C.FM_WORK, "graphs", "base", "tso1.pkl"), "rb"))["graphs"]
    cases = [cs for cs in pg if cs in G]
    if not cases:
        print("fig_tso_example: no results"); return
    acc = np.array([pg[cs]["acc"] for cs in cases]); med = np.median(acc)
    cs = cases[int(np.argmin(np.abs(acc - med) + 1e-9 * np.arange(len(acc))))]
    g = G[cs]; lab = g["tk"] >= 0; ei = g["ei"][:, lab].T
    r = pg[cs]; t, d, s = (np.asarray(r[k]) for k in ("t", "d", "s"))
    weak = (np.asarray(orc[cs]["dj_truth"]) > -C.TAU) if cs in orc and "dj_truth" in orc[cs] else np.zeros(len(t), bool)
    H = nx.Graph(); H.add_edges_from(map(tuple, ei))
    pos = nx.kamada_kawai_layout(H)

    def panel(ax, st, title):
        for (a, b), ti, si, wi in zip(ei, t, st, weak):
            if wi:
                ax.plot(*zip(pos[a], pos[b]), color=WEAK, lw=4.0, alpha=0.45, zorder=1, solid_capstyle="round")
            if si != ti:
                ax.plot(*zip(pos[a], pos[b]), color=BAD, lw=1.8, ls="-" if si == 1 else (0, (3, 2)), zorder=3)
            elif si == 1:
                ax.plot(*zip(pos[a], pos[b]), color="#616161", lw=0.8, zorder=2)
            else:
                ax.plot(*zip(pos[a], pos[b]), color=OFF, lw=0.7, ls=":", zorder=2)
        xs = np.array(list(pos.values())); ax.scatter(xs[:, 0], xs[:, 1], s=4, color="k", zorder=4)
        ax.set_title(f"{title}\n{int((st != t).sum())} of {len(t)} branch states wrong", loc="left", fontsize=8)
        ax.set_aspect("equal"); ax.axis("off")

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
    panel(axs[0], np.where(d < 0, 1, d), "(a) Register")
    panel(axs[1], s, "(b) PG-TopoReg")
    h = [Line2D([], [], color="#616161", lw=0.8, label="in service, right"),
         Line2D([], [], color=OFF, lw=0.8, ls=":", label="out of service, right"),
         Line2D([], [], color=BAD, lw=1.8, label="wrongly in service"),
         Line2D([], [], color=BAD, lw=1.8, ls=(0, (3, 2)), label="wrongly out of service"),
]
    if weak.any():                                       # only when the case has weakly identifiable branches
        h.append(Line2D([], [], color=WEAK, lw=4, alpha=0.45, label=r"weakly identifiable ($|\Delta J| < \tau$)"))
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    f = os.path.join(OUT, "fig_tso_example.pdf"); fig.savefig(f, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
    print(f"fig_tso_example: {cs}, accuracy register {r['acc_reg']:.4f}, PG-TopoReg {r['acc']:.4f}, "
          f"{int(weak.sum())} weak branches; median over {len(cases)} cases -> {f}")


# ------------------------------------------------------------------ inspection curves
def fig_inspection():
    names = {"dso1": "DSO 1", "dso2": "DSO 2", "dso3": "DSO 3", "dso4": "DSO 4", "tso1": "TSO 1", "tso4": "TSO 4"}
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.plot([0, 100], [0, 100], color="k", lw=0.8, ls=":", label="random")
    for uc, lab in names.items():
        R = results(A.pg, A.pg_variant, uc)
        if not R:
            continue
        q_all, w_all = [], []
        for r in R.values():
            t, d, p = (np.asarray(r[k]) for k in ("t", "d", "p"))
            k = d >= 0
            q_all.append(np.where(d == 1, 1 - p, p)[k]); w_all.append(((d != t) & k)[k])
        q, w = np.concatenate(q_all), np.concatenate(w_all).astype(float)
        o = np.argsort(-q); x = 100 * np.arange(1, len(q) + 1) / len(q); y = 100 * np.cumsum(w[o]) / max(w.sum(), 1)
        ax.plot(x, y, lw=1.2, label=lab)
        print(f"fig_inspection: {lab} found at 30% = {np.interp(30, x, y):.1f}%")
    ax.axvline(30, color="gray", lw=0.6, ls="--")
    ax.set_xlim(0, 50); ax.set_ylim(0, 101)
    ax.set_xlabel("Register entries verified, most doubtful first (%)"); ax.set_ylabel("Register errors found (%)")
    ax.legend(frameon=False, fontsize=7, loc="lower right"); ax.grid(alpha=0.2)
    fig.tight_layout()
    f = os.path.join(OUT, "fig_inspection.pdf"); fig.savefig(f, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
    print(f"fig_inspection -> {f}")


if __name__ == "__main__":
    todo = A.only.split(",")
    for k, fn in (("lv", fig_lv), ("tso", fig_tso), ("inspection", fig_inspection)):
        if k in todo:
            try:
                fn()
            except Exception as e:                       # one figure failing does not stop the others
                print(f"{k}: failed ({type(e).__name__}: {e})")
