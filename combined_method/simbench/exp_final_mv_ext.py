"""EXTENSION (FM step 3, use case 4): export the MV switch-state cases in the unified graph format. Original files untouched.

Runs after the original UC4 pipeline (run_all_ext.py --stage mv_uc4_80 calls it at the end, env of the mv_doc80 scenario).
Reads the original features and contexts through exp_final_mv.data() and writes, per case, only what the graph model needs:
  nodes (MV buses, + the HV slack bus when it is the reference), 8 node inputs per bus from the measurements,
  candidate lines (ring lines) with the 6 original features and the label (1 = closed),
  fixed lines (non-ring lines documented closed, busbar couplings) with log r, log x,
  truth / documented status of every line, network and configuration.
Output: <SB_WORK>/uc4_cache<_month>.pkl
usage: MVSET=85 MONTH=1 python exp_final_mv_ext.py              (export)
       MVSET=85 MONTH=1 python exp_final_mv_ext.py base <net>   (decisions of the original method on one MV network,
                                                                 for the metrics: <OUT of exp_final_mv>/dec_base_<net>.pkl)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import os
import pickle
import sys

import numpy as np

import exp_final_mv as FMV  # noqa: E402
import exp_mv as M  # noqa: E402
from paths import SB_WORK  # noqa: E402

FINAL = FMV.FINAL


def node_row(V=None, Vref=None, P=None, Q=None, deg=0, root=0.0):
    """Same 8 node inputs as exp_multitask_ext.node_row (kept identical on purpose)."""
    f = [V.std() if V is not None else 0.0, (V - Vref).std() if V is not None and Vref is not None else 0.0,
         P.std() if P is not None else 0.0, Q.std() if Q is not None else 0.0,
         P.mean() if P is not None else 0.0, Q.mean() if Q is not None else 0.0]
    f = [np.sign(x) * np.log10(abs(x) + 1e-9) if x != 0 else 0.0 for x in f]
    return f + [float(deg), float(root)]


def main():
    X, ctx, P = FMV.data()
    infos = {c: M.net_info(c) for c in M.MV_NETS}
    out = {}
    for cs, ix in X.groupby("case").indices.items():
        code, c_, _ = cs.split("#"); info = infos[code]
        nodes, Vn, Pm, Qm = FMV.meas(code, info, int(c_))
        nodes, Vm, _, Pm, Qm = M.augment(info, nodes, Vn.values, None, Pm, Qm)
        g = X.iloc[ix]
        pos = {n: k for k, n in enumerate(nodes)}
        E = info["edges"]
        cand = [int(k) for k in g.k]
        candset = set(cand)
        fixed = [tuple(e) for e in info["bb"]] + [tuple(E[k]) for k in range(len(E)) if k not in candset and info["normal"][k]]
        fixed = [(a, b) for a, b in fixed if a in pos and b in pos]
        deg = np.zeros(len(nodes))
        for k in cand:
            for n in E[k]:
                deg[pos[n]] += 1
        for a, b in fixed:
            deg[pos[a]] += 1; deg[pos[b]] += 1
        root = info["roots"][0]; r = pos[root]
        xn = np.array([node_row(Vm[:, k], Vm[:, r], Pm[:, k], Qm[:, k], deg[k], n == root) for k, n in enumerate(nodes)])
        fx = []
        for a, b in fixed:
            rr, xx = info["par"].get(frozenset((a, b)), info["med"])
            fx.append([np.log10(max(rr, 1e-6)), np.log10(max(xx, 1e-6))])
        out[cs] = dict(net=code, cfg=f"{code}#{c_}", nodes=nodes, xn=xn,
                       cand=cand, cand_ends=[(pos[tuple(E[k])[0]], pos[tuple(E[k])[1]]) for k in cand],
                       xe=g[FINAL].to_numpy(float), y=g["label"].to_numpy(float),
                       fixed_ends=[(pos[a], pos[b]) for a, b in fixed], fixed_xe=np.array(fx).reshape(-1, 2),
                       truth=np.asarray(ctx[cs]["truth"]), doc=np.asarray(ctx[cs]["doc"]))
        print(cs, len(nodes), "buses", len(cand), "candidate lines", flush=True)
    sfx = "_month" if os.environ.get("MONTH") == "1" else ""
    path = f"{SB_WORK}/uc4_cache{sfx}.pkl"
    pickle.dump(out, open(path, "wb"))
    print("wrote", path, len(out), "cases")


def base(net_index):
    """The original UC4 combination (forest p -> radial decode -> gated exchange), per ring line, as exp_final_mv.py."""
    X, ctx, P = FMV.data()
    infos = {c: M.net_info(c) for c in M.MV_NETS}
    code = M.MV_NETS[net_index]; info = infos[code]
    out = {}
    for cs, ix in X.groupby("case").indices.items():
        if not cs.startswith(code + "#"):
            continue
        c_ = int(cs.split("#")[1]); cx = ctx[cs]
        nodes, Vn, Pm, Qm = FMV.meas(code, info, c_)
        nodes, Vm, _, Pm, Qm = M.augment(info, nodes, Vn.values, None, Pm, Qm)
        cand = list(X.k.iloc[ix]); p = P["final"][ix]
        dec = M.decode(info, nodes, p, cand)
        comb = FMV.gated_exchange(nodes, info, dec, Pm, Qm, Vm, p, cand)
        t, d = np.asarray(cx["truth"]), np.asarray(cx["doc"])
        out[cs] = dict(t=t[cand], d=d[cand], s13=np.asarray(dec)[cand], s=np.asarray(comb)[cand], p=np.asarray(p))
        print(cs, flush=True)
    pickle.dump(out, open(f"{FMV.OUT}/dec_base_{net_index}.pkl", "wb"))
    print(code, "base decisions done", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "base":
        base(int(sys.argv[2]))
    else:
        main()
