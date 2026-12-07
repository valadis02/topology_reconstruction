"""TSO 1 and TSO 4 with the final GNN method when the register gives no state for a share of the branches.
usage: python run_tso_unknown.py [share=0.3] [workers=4]
Reuses the month of AC power flow of an earlier run (work/fw_scenarios); only the cases, the GNN and the
refinement are new. Unknown branches are taken as in service for the residual's reference model and get
'doc' = 0.5 as GNN input. Results: work/far_west_doc80_angle01_unk<share>/ (final_table.py --work ...)."""
import os
import sys

import run_all as R

share = sys.argv[1] if len(sys.argv) > 1 else "0.3"
w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
scen = f"{R.TSO}_unk{int(round(100 * float(share)))}"
q, cfg = R.fw_inputs(w)                                        # skipped where the power flows exist
e0 = R.env(scen, FWSTEP=1, FWHOURS=720, FWK=5)
d = os.path.join(e0["CM_WORK"], "far_west"); os.makedirs(d, exist_ok=True)
for name in ("scen_q_month", "scen_multi_q_month", "scen_fw7_month"):
    if not os.path.exists(os.path.join(d, name)):
        R.link(os.path.join(q, name), os.path.join(d, name))
e = R.env(scen, FWSTEP=1, FWHOURS=720, FWK=5, DOCERR="0.20", ANGLE="0.1", UNKNOWN=share, CLF="gnn", FE="",
          OUTSFX="_final_gnn", FWGLO="-1", FWGHI="2", MINGAIN="0.001", FWPMAX="0.99", DRAWS="2", GNN_THREADS="1")
n1 = 3 * (len(cfg["singles"]) + len(cfg["multi"])); n4 = len(cfg["seven_out"]) + 5
print(f"[TSO, {share} of the states unknown] test cases", flush=True)
R.parallel([(["fw_ac.py", "build", "uc1", str(a), str(min(a + 4, n1))], R.FW_CODE, e) for a in range(0, n1, 4)] +
           [(["exp_final_fw7.py", "build", str(a), str(min(a + 4, n4))], R.FW_CODE, e) for a in range(0, n4, 4)], w)
print("[TSO] extra register draws, joint GNN, refinement", flush=True)
R.parallel([(["exp_tso_draws.py", "build", str(a), str(a + 10)], R.FW_CODE, e, "final_gnn_") for a in range(0, 160, 10)], w)
R.run(["exp_tso_joint.py"], R.FW_CODE, e, "final_gnn_")
R.parallel([(["exp_final_fw.py", "uc1", "run", str(a), str(a + 6)], R.FW_CODE, e, "final_gnn_") for a in range(0, 96, 6)] +
           [(["exp_final_fw7.py", "run", str(a), str(a + 6)], R.FW_CODE, e, "final_gnn_") for a in range(0, 66, 6)], w)
import final_table as FT                                         # same metrics as the main table
FT.TSO = scen
for uc, d, pat in (("TSO 1", "final_fw_month_final_gnn", "uc1_*.json"), ("TSO 4", "final_fw7_month_final_gnn", "res_*.json")):
    x = FT.fw(R.WORK, d, pat)
    print(uc, f"({share} of the states unknown):", FT.fmt(uc, x), flush=True)
