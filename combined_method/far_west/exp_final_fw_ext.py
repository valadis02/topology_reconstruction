"""EXTENSION (FM, transmission level): export the Far West use-case-1 cases in the unified graph format. Original files untouched.

Runs after the original Far West UC1 pipeline (run_all_ext.py --stage far_west_uc1_80 calls it at the end,
env of the far_west_doc80 scenario, cwd far_west/). Reads the cases through exp_final_fw.load("uc1") and writes, per case:
  91 buses with the 8 node inputs (|V| class 0.5, P and Q of the bus, reference bus = the area reference),
  108 branches (all candidates) with the 7 original features and the label (1 = in service),
  truth / documented status, the truth configuration (group, e.g. single_000), its fold (0-4) and the position n in
  load() (for decoding).
Output: <FW_WORK>/fw_cache<_month>.pkl
usage: MONTH=1 python exp_final_fw_ext.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import os
import pickle
import sys

import numpy as np

from paths import FW_CODE, FW_WORK  # noqa: E402
sys.path.insert(0, FW_CODE)
import exp_final_fw as EF  # noqa: E402
import fw_ac as F  # noqa: E402


def node_row(V=None, Vref=None, P=None, Q=None, deg=0, root=0.0):
    """Same 8 node inputs as exp_multitask_ext.node_row (kept identical on purpose)."""
    f = [V.std() if V is not None else 0.0, (V - Vref).std() if V is not None and Vref is not None else 0.0,
         P.std() if P is not None else 0.0, Q.std() if Q is not None else 0.0,
         P.mean() if P is not None else 0.0, Q.mean() if Q is not None else 0.0]
    f = [np.sign(x) * np.log10(abs(x) + 1e-9) if x != 0 else 0.0 for x in f]
    return f + [float(deg), float(root)]


def main():
    C = EF.load("uc1")
    deg = np.bincount(np.concatenate([F.FI, F.TI]), minlength=F.N)
    out = {}
    for n, c in enumerate(C):
        X = c["X"]
        cs = X.case.iloc[0]
        Vm, S = np.asarray(c["Vm"], float), np.asarray(c["S"])
        xn = np.array([node_row(Vm[:, k], Vm[:, F.REF], S.real[:, k], S.imag[:, k], deg[k], k == F.REF) for k in range(F.N)])
        out[cs] = dict(n=n, group=str(X.group.iloc[0]), xn=xn, ends=[(int(a), int(b)) for a, b in zip(F.FI, F.TI)],
                       xe=X[EF.FINAL].to_numpy(float), y=np.asarray(c["truth"], float),
                       truth=np.asarray(c["truth"]), doc=np.asarray(c["doc"]))
    groups = sorted({e["group"] for e in out.values()})          # truth configurations, e.g. single_000, multi_004
    for e in out.values():
        e["fold"] = groups.index(e["group"]) % 5                     # 5 groups of configurations, as the original 5-fold
    sfx = "_month" if os.environ.get("MONTH") == "1" else ""
    path = f"{FW_WORK}/fw_cache{sfx}.pkl"
    pickle.dump(out, open(path, "wb"))
    print("wrote", path, len(out), "cases,", F.N, "buses,", F.E, "branches")


if __name__ == "__main__":
    main()
