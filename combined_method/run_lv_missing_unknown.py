"""DSO 1 (SimBench LV, 80%) with the final GNN method: baseline and two variants.
usage: python run_lv_missing_unknown.py <scenario>   scenario in base | miss50 | miss100 | unk30"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all as R
SC = {"base": ("lv_doc80", {}), "miss50": ("lv_doc80_miss50", dict(MISSLIST="0.5")),
      "miss100": ("lv_doc80_miss100", dict(MISSLIST="1.0")), "unk30": ("lv_doc80_unk30", dict(UNKNOWN="0.3"))}
name = sys.argv[1]; scen, extra = SC[name]
cache = R.lv_profiles(2); R.link_cache(cache, scen)
e = R.env(scen, DOCERR="0.20", CANDS="all", **extra)
R.parallel([(["exp_lv_pipeline.py", "class_0.5", str(i)], R.SB_CODE, e) for i in range(len(R.LV))], 2)
R.run(["exp_lv_pipeline.py", "class_0.5", "combine"], R.SB_CODE, e)
g = R.env(scen, DOCERR="0.20", CANDS="all", CLF="gnn", FE="", SUFFIX="_month_final_gnn",
          GNN_THREADS="2", **R.FINAL, **extra)
R.run(["exp_final_lv.py", "0"], R.SB_CODE, g, "final_gnn_")
R.parallel([(["exp_final_lv.py", str(i)], R.SB_CODE, g, "final_gnn_") for i in range(1, len(R.LV))], 2)
print("RUN DONE", name, flush=True)
