"""TSO 1 and TSO 4 checks for the review (final GNN method).

  python run_tso_review.py A [workers] [old suffix]   refinement only, on the GNN probabilities of an earlier final run:
                                         J before/after each move on the same hours (SAMEHOURS=1), and how
                                         the search ends (moves, iteration limit). Minutes to a few hours.
  python run_tso_review.py B [workers]   full: new cases with dJ on the same hours (SAMEHOURS_FEAT=1),
                                         new GNN, refinement. As long as a full TSO run.
Needs CM_WORK (or combined_method/work) with the earlier final run (A) or the month of AC power flow (B).
Prints the old and new results side by side."""
import glob
import json
import os
import shutil
import sys

import numpy as np

import run_all as R
import final_table as FT

mode = sys.argv[1].upper() if len(sys.argv) > 1 else "A"
w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
OLDSFX = sys.argv[3] if len(sys.argv) > 3 else "_final_gnn"    # folder suffix of the earlier final run
FWD = os.path.join(R.WORK, R.TSO, "far_west")
OLD1, OLD4 = os.path.join(FWD, "final_fw_month" + OLDSFX), os.path.join(FWD, "final_fw7_month" + OLDSFX)
GNN = dict(FWSTEP=1, FWHOURS=720, FWK=5, DOCERR="0.20", ANGLE="0.1", CLF="gnn", FE="", FWGLO="-1", FWGHI="2",
           MINGAIN="0.001", FWPMAX="0.99", DRAWS="2", GNN_THREADS="1")

if mode == "A":
    for f in (f"{OLD1}/probs_uc1.pkl", f"{OLD4}/probs.pkl"):
        if not os.path.exists(f):
            sys.exit(f"missing {f}: no earlier final GNN run in {R.WORK}. Set CM_WORK to the folder of that run, or use mode B.")
    sfx = "_final_gnn_samehours"
    for old, new, name in ((OLD1, FWD + "/final_fw_month" + sfx, "probs_uc1.pkl"), (OLD4, FWD + "/final_fw7_month" + sfx, "probs.pkl")):
        os.makedirs(new, exist_ok=True)
        if not os.path.exists(f"{new}/{name}"):
            shutil.copy(f"{old}/{name}", f"{new}/{name}")          # same classifier output, no retraining
    e = R.env(R.TSO, OUTSFX=sfx, SAMEHOURS="1", SAMEHOURS_FEAT="0", **GNN)
    R.parallel([(["exp_final_fw.py", "uc1", "run", str(a), str(a + 6)], R.FW_CODE, e, "review_A_") for a in range(0, 96, 6)] +
               [(["exp_final_fw7.py", "run", str(a), str(a + 6)], R.FW_CODE, e, "review_A_") for a in range(0, 66, 6)], w)
    scen, new1, new4 = R.TSO, "final_fw_month" + sfx, "final_fw7_month" + sfx
else:
    q, cfg = R.fw_inputs(w)                                         # skipped where the power flows exist
    scen = R.TSO + "_samehours"
    e0 = R.env(scen, FWSTEP=1, FWHOURS=720, FWK=5)
    d = os.path.join(e0["CM_WORK"], "far_west"); os.makedirs(d, exist_ok=True)
    for name in ("scen_q_month", "scen_multi_q_month", "scen_fw7_month"):
        if not os.path.exists(os.path.join(d, name)):
            R.link(os.path.join(q, name), os.path.join(d, name))
    e = R.env(scen, OUTSFX="_final_gnn", SAMEHOURS="1", SAMEHOURS_FEAT="1", **GNN)
    n1 = 3 * (len(cfg["singles"]) + len(cfg["multi"])); n4 = len(cfg["seven_out"]) + 5
    R.parallel([(["fw_ac.py", "build", "uc1", str(a), str(min(a + 4, n1))], R.FW_CODE, e) for a in range(0, n1, 4)] +
               [(["exp_final_fw7.py", "build", str(a), str(min(a + 4, n4))], R.FW_CODE, e) for a in range(0, n4, 4)], w)
    R.parallel([(["exp_tso_draws.py", "build", str(a), str(a + 10)], R.FW_CODE, e, "final_gnn_") for a in range(0, 160, 10)], w)
    R.run(["exp_tso_joint.py"], R.FW_CODE, e, "final_gnn_")
    R.parallel([(["exp_final_fw.py", "uc1", "run", str(a), str(a + 6)], R.FW_CODE, e, "final_gnn_") for a in range(0, 96, 6)] +
               [(["exp_final_fw7.py", "run", str(a), str(a + 6)], R.FW_CODE, e, "final_gnn_") for a in range(0, 66, 6)], w)
    new1, new4 = "final_fw_month_final_gnn", "final_fw7_month_final_gnn"


def search_stats(folder, pat):
    fs = sorted(glob.glob(os.path.join(folder, pat)))
    s = [json.load(open(f)).get("search") for f in fs]
    s = [x for x in s if x]
    if not s:
        return "–"
    m = np.array([x["moves"] for x in s])
    return f"moves mean {m.mean():.1f}, max {m.max()}, iteration limit reached in {sum(x['limit'] for x in s)}/{len(s)}"


print("\n=== TSO, old (earlier final run) vs new ===")
for uc, old, new, pat in (("TSO 1", "final_fw_month" + OLDSFX, new1, "uc1_*.json"), ("TSO 4", "final_fw7_month" + OLDSFX, new4, "res_*.json")):
    FT.TSO = R.TSO; xo = FT.fw(R.WORK, old, pat)
    FT.TSO = scen; xn = FT.fw(R.WORK, new, pat)
    print(f"{uc}  old: {FT.fmt(uc, xo)}   new: {FT.fmt(uc, xn)}")
    print(f"       search (new): {search_stats(os.path.join(R.WORK, scen, 'far_west', new), pat)}")
