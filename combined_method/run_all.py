"""Reproduce every result of the combined method.

    python run_all.py --stage lv --workers 2            # SimBench LV, use cases 1-3, 70/80/90%
    python run_all.py --stage lv_realistic --workers 2  # realistic asset register, use cases 1 and 3
    python run_all.py --stage selftrain                 # use case 1, training only from the register (80%)
    python run_all.py --stage mv --workers 2            # SimBench MV, use case 4, 70/80/90% + half metered
    python run_all.py --stage far_west --workers 2      # Far West, use cases 1 and 4 (80%), full mode
    python run_all.py --stage far_west_fast --workers 2 # Far West, fast mode + wrong lengths, 70/80/90%
    python run_all.py --stage collect                   # copy the per-case results to work/results/
    python run_all.py --stage tables                    # print the tables from work/results/
    python run_all.py --stage original --workers 2      # original method, the six main experiments (80%)
    python run_all.py --stage final --clf xgb_tuned     # final method (FINAL_METHOD.md), same six experiments
    python run_all.py --stage final --clf tabfm         # final method with TabFM as the classifier
    python run_all.py --stage final --clf gnn           # final method with the graph neural network

Each scenario runs in its own folder under work/ (or CM_WORK). Steps whose output
exists are skipped, so an interrupted run can be started again. All random choices
are seeded: a rerun gives the shipped numbers. SimBench uses the personalized
customer profiles (PERSONALIZED_PROFILES.md).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SB_CODE, FW_CODE = os.path.join(HERE, "simbench"), os.path.join(HERE, "far_west")
WORK = os.environ.get("CM_WORK", os.path.join(HERE, "work"))
FW_DATA = os.environ.get("ACTIVSG_DATA", os.path.join(FW_CODE, "data"))
LV = ["1-LV-rural1--0-sw", "1-LV-semiurb4--0-sw", "1-LV-urban6--0-sw",
      "1-LV-rural2--0-sw", "1-LV-rural3--0-sw", "1-LV-semiurb5--0-sw"]
MV = ["1-MV-rural--0-sw", "1-MV-semiurb--0-sw", "1-MV-urban--0-sw", "1-MV-comm--0-sw"]
LEVELS = {70: "0.30", 80: "0.20", 90: "0.10"}           # documentation correct -> DOCERR
BASE = dict(os.environ, MONTH="1", TDM="1", SUFFIX="_month", ONLYJ0="1", GLO="0.05", GHI="0.95",
            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", ACTIVSG_DATA=FW_DATA)


def env(scenario, **kw):
    e = dict(BASE, CM_WORK=os.path.join(WORK, scenario)); e.update({k: str(v) for k, v in kw.items()})
    return e


def run(args, cwd, e, tag=""):
    """Run one step unless its done-marker exists. tag: separates variants that use the same arguments."""
    # characters not allowed in file names (Windows paths in the arguments) become "-"
    out = os.path.join(e["CM_WORK"], "done", tag + re.sub(r'[\\/:*?"<>|]', "-", "_".join(args))[:150])
    if os.path.exists(out):
        return
    print("  $", " ".join(args), f"[{os.path.basename(e['CM_WORK'])}]", flush=True)
    r = subprocess.run([sys.executable, "-W", "ignore"] + args, cwd=cwd, env=e)
    if r.returncode:
        print(f"  ! exit {r.returncode}: {' '.join(args)}", flush=True); return
    os.makedirs(os.path.dirname(out), exist_ok=True); open(out, "w").close()


def parallel(jobs, w):
    with ThreadPoolExecutor(w) as ex:
        list(ex.map(lambda j: run(*j), jobs))


def link(src, dst):
    """Symbolic link where allowed (Linux, macOS, Windows developer mode), else a copy."""
    try:
        os.symlink(src, dst)
    except OSError:
        (shutil.copytree if os.path.isdir(src) else shutil.copy)(src, dst)


def lv_profiles(w):
    """One month of LV power flow with personalized profiles, shared by every LV scenario."""
    e = env("lv_profiles", INDIV="1")
    parallel([(["sb_sim.py", c], SB_CODE, e) for c in LV], w)
    return os.path.join(e["CM_WORK"], "simbench", "sb_cache_month")


def link_cache(cache, scenario):
    d = os.path.join(WORK, scenario, "simbench"); os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, "sb_cache_month")):
        link(cache, os.path.join(d, "sb_cache_month"))


def lv_uc1(e, w):
    parallel([(["exp_lv_pipeline.py", "class_0.5", str(i)], SB_CODE, e) for i in range(len(LV))], w)
    run(["exp_lv_pipeline.py", "class_0.5", "combine"], SB_CODE, e)
    run(["exp_final_lv.py", "0"], SB_CODE, e)                      # trains the forests once
    parallel([(["exp_final_lv.py", str(i)], SB_CODE, e) for i in range(1, len(LV))], w)


def lv(w):
    cache = lv_profiles(w)
    for L, err in LEVELS.items():
        s = f"lv_doc{L}"; link_cache(cache, s)
        print(f"[SimBench LV {L}%] use case 1 (no trusted line), 2, 3", flush=True)
        lv_uc1(env(s, DOCERR=err, CANDS="all"), w)
        run(["exp_final_feeder.py"], SB_CODE, env(s, DOCERR=err, ASSIGN_GATE="1.01"))
        run(["exp_final_phase.py"], SB_CODE, env(s, DOCERR=err))
        run(["exp_final_feeder.py"], SB_CODE, env(s, DOCERR=err, NOHEAD="1"))
    s = "lv_doc70_missing"; link_cache(cache, s)
    print("[SimBench LV 70%] use case 2 with 30% of the labels missing", flush=True)
    run(["exp_final_feeder.py"], SB_CODE, env(s, DOCERR="0.30", DOCMODE="missing", ASSIGN_GATE="1.01"))


def lv_realistic(w):
    cache = lv_profiles(w)
    for L, err in LEVELS.items():
        s = f"lv_realistic_doc{L}"; link_cache(cache, s)
        print(f"[SimBench LV {L}%] realistic register: use cases 1 and 3", flush=True)
        lv_uc1(env(s, DOCERR=err, CANDS="all", REG="real"), w)
        run(["exp_final_phase.py"], SB_CODE, env(s, DOCERR=err, REG="real"))


def selftrain(w):
    e = env("lv_realistic_doc80", DOCERR="0.20", CANDS="all", REG="real")
    print("[SimBench LV 80%] use case 1, training only from the register", flush=True)
    parallel([(["exp_lv_selftrain.py", str(i)], SB_CODE, e) for i in range(len(LV))], w)


def mv_level(L, err, w, meter=None):
    s = f"mv_doc{L}" + ("_meter50" if meter else "")
    e = env(s, DOCERR=err, MVSET="85", **({"MVMETER": meter} if meter else {}))
    cache = os.path.join(e["CM_WORK"], "simbench", "mv_cache85_month"); os.makedirs(cache, exist_ok=True)
    for i, code in enumerate(MV):
        # the simulated configurations depend only on how many open points are moved; share them
        m = subprocess.run([sys.executable, "-W", "ignore", "-c",
                            f"import simbench as sb, mv_sim as M, os; net=sb.get_simbench_net(M.MV_NETS[{i}]); "
                            f"n=int((M.mv_model(net)[3]==0).sum()); print(max(1, round(float(os.environ['DOCERR'])*n)))"],
                           cwd=SB_CODE, env=e, capture_output=True, text=True).stdout.strip().splitlines()[-1]
        se = env(f"mv_sim_m{m}", DOCERR=err, MVSET="85", INDIV="1", NETS=i)
        run(["mv_sim.py", "100000", f"net{i}"], SB_CODE, se)        # one done-marker per network
        src = os.path.join(se["CM_WORK"], "simbench", "mv_cache85_month")
        for f in os.listdir(src):
            if f.startswith(code) and not os.path.exists(os.path.join(cache, f)):
                link(os.path.join(src, f), os.path.join(cache, f))
    parallel([(["exp_mv.py", "class_0.5", c, f"{lo}-{lo + 4}"], SB_CODE, e) for c in MV for lo in (0, 4, 8, 12)], w)
    run(["-c", "import sys; sys.argv=['x','summary']; import exp_final_mv as E; E.data()"], SB_CODE, e)
    parallel([(["exp_final_mv.py", str(i)], SB_CODE, e) for i in (0, 1, 3)] +
             [(["exp_final_mv.py", "2", f"{lo}-{lo + 4}"], SB_CODE, e) for lo in (0, 4, 8, 12)], w)


def mv(w):
    for L, err in LEVELS.items():
        print(f"[SimBench MV {L}%] use case 4", flush=True)
        mv_level(L, err, w)
    print("[SimBench MV 80%] use case 4, half of the MV/LV substations metered", flush=True)
    mv_level(80, "0.20", w, meter="0.5")


def fw_inputs(w):
    need = ["case_ACTIVSg2000.m", "ts/load_MW.csv", "ts/load_MVAR.csv", "ts/ren_MW.csv"]
    miss = [f for f in need if not os.path.exists(os.path.join(FW_DATA, f))]
    if miss:
        sys.exit(f"Far West inputs missing in {FW_DATA}: {miss}. See README (Far West data).")
    e = env("fw_scenarios", FWSTEP=1, FWHOURS=720, FWK=5)
    q = os.path.join(e["CM_WORK"], "far_west")
    e.update(FWOUT_MULTI=os.path.join(q, "scen_multi_q_month"), FWOUT7=os.path.join(q, "scen_fw7_month"))
    if not os.path.exists(os.path.join(FW_DATA, "activsg2000_pp.json")):
        run(["build_net.py"], FW_CODE, e)
    cfg = json.load(open(os.path.join(FW_CODE, "configs.json")))
    os.makedirs(os.path.join(q, "scen_q_month"), exist_ok=True)
    print("[Far West] one month of hourly AC power flow per configuration (many hours)", flush=True)
    parallel([(["generate.py", "4000", "720", str(s), str(s + 1), os.path.join(q, "scen_q_month")], FW_CODE, e)
              for s in cfg["singles"]] +
             [(["gen_multi.py", str(i), str(i + 1)], FW_CODE, e) for i in cfg["multi"]] +
             [(["gen_fw7.py", str(i), str(i + 1)], FW_CODE, e) for i in cfg["seven_out"]], w)
    return q, cfg


def fw_scenario(s, q, cfg, w, uc4, **kw):
    e = env(s, FWSTEP=1, FWHOURS=720, FWK=5, **kw)
    d = os.path.join(e["CM_WORK"], "far_west"); os.makedirs(d, exist_ok=True)
    for name in ("scen_q_month", "scen_multi_q_month", "scen_fw7_month"):
        if not os.path.exists(os.path.join(d, name)):
            link(os.path.join(q, name), os.path.join(d, name))
    n1 = 3 * (len(cfg["singles"]) + len(cfg["multi"]))
    step = max(1, n1 // (4 * w))
    parallel([(["fw_ac.py", "build", "uc1", str(a), str(min(a + step, n1))], FW_CODE, e) for a in range(0, n1, step)], w)
    run(["exp_final_fw.py", "uc1", "run", "0", "0"], FW_CODE, e)  # trains the forests once
    parallel([(["exp_final_fw.py", "uc1", "run", str(a), str(a + 6)], FW_CODE, e) for a in range(0, 96, 6)], w)
    if uc4:
        n4 = len(cfg["seven_out"]) + 5; step = max(1, n4 // (4 * w))
        parallel([(["exp_final_fw7.py", "build", str(a), str(min(a + step, n4))], FW_CODE, e) for a in range(0, n4, step)], w)
        run(["exp_final_fw7.py", "run", "0", "0"], FW_CODE, e)
        parallel([(["exp_final_fw7.py", "run", str(a), str(a + 6)], FW_CODE, e) for a in range(0, 66, 6)], w)


def far_west(w):
    q, cfg = fw_inputs(w)
    print("[Far West 80%] use cases 1 and 4, full mode", flush=True)
    fw_scenario("far_west_doc80", q, cfg, w, True, DOCERR="0.20")


def far_west_fast(w):
    q, cfg = fw_inputs(w)
    for L, err in LEVELS.items():
        print(f"[Far West {L}%] fast mode (every 2nd hour, every other case), wrong lengths", flush=True)
        fw_scenario(f"far_west_fast_realistic_doc{L}", q, cfg, w, L == 80, DOCERR=err, REG="real", FWSUB=2, FWHALF=1)


# --------------------------------------------------------------------------------------------------
# Final method (December 2026), --clf gnn: a graph neural network on the candidate branches (bus-level inputs)
#   instead of the random forest, greedy refinement with no probability gate and a minimum gain of 0.1%, one pass.
#   Few scenarios -> more training data from the same grid: MV trained on all four networks (exp_final_mv.py),
#   TSO 1 and TSO 4 trained together plus a second register draw per scenario (exp_tso_joint.py, exp_tso_draws.py).
#   In transmission the refinement never opens a branch the GNN rates in service with p > 0.99 (FWPMAX).
# Earlier variants (--clf xgb_tuned / tabfm): neighbourhood features (rel, loc), the same refinement and a second
#   pass (the physics features are recomputed around the first-pass estimate, then retrained).
# Compared with the original method (random forest, gate 0.05-0.95, minimum gain 1%, one pass), register 80%:
#   DSO 1 LV, 2 feeder, 3 phase, 4 MV (all substations metered); TSO 1 and 4 on Far West with PMU angles.
# --------------------------------------------------------------------------------------------------
FINAL = dict(GLO="-1", GHI="2", MINGAIN="0.001")
TSO = "far_west_doc80_angle01"


def original(w):
    """Original method on the six main experiments (also the inputs of the final method)."""
    cache = lv_profiles(w); s = "lv_doc80"; link_cache(cache, s)
    print("[original] DSO use cases 1-3 (LV 80%)", flush=True)
    lv_uc1(env(s, DOCERR="0.20", CANDS="all"), w)
    run(["exp_final_feeder.py"], SB_CODE, env(s, DOCERR="0.20", ASSIGN_GATE="1.01"))
    run(["exp_final_phase.py"], SB_CODE, env(s, DOCERR="0.20"))
    print("[original] DSO use case 4 (MV 80%)", flush=True)
    mv_level(80, "0.20", w)
    q, cfg = fw_inputs(w)
    print("[original] TSO use cases 1 and 4 (Far West 80%, PMU angles 0.1 deg)", flush=True)
    fw_scenario(TSO, q, cfg, w, True, DOCERR="0.20", ANGLE="0.1")


def final_gnn(w):
    """Final method (GNN, one pass) on the six main experiments; runs original() first if needed."""
    original(w)
    t, clf = "final_gnn_", "gnn"
    xt = dict(GNN_THREADS=str(min(8, os.cpu_count() or 1)))
    print("[final gnn] DSO use case 1 (LV)", flush=True)
    e = env("lv_doc80", DOCERR="0.20", CANDS="all", CLF=clf, FE="", SUFFIX="_month_final_gnn", **FINAL, **xt)
    run(["exp_final_lv.py", "0"], SB_CODE, e, t)                    # trains once
    parallel([(["exp_final_lv.py", str(i)], SB_CODE, e, t) for i in range(1, len(LV))], w)
    print("[final gnn] DSO use cases 2 and 3", flush=True)
    for script in ("exp_final_feeder.py", "exp_final_phase.py"):
        run([script], SB_CODE, env("lv_doc80", DOCERR="0.20", CLF=clf, ASSIGN_GATE="1.01", SUFFIX2="_final_gnn",
                                   **FINAL, **xt), t)
    print("[final gnn] DSO use case 4 (MV, trained on all four networks)", flush=True)
    e = env("mv_doc80", DOCERR="0.20", MVSET="85", VAR=clf, FE="", OUTTAG="", MVALL="1", **FINAL, **xt)
    run(["-c", "import sys; sys.argv=['x','summary']; import exp_final_mv as E; E.data()"], SB_CODE, e, t + "p1_")
    parallel([(["exp_final_mv.py", str(i)], SB_CODE, e, t) for i in (0, 1, 3)] +
             [(["exp_final_mv.py", "2", f"{lo}-{lo + 4}"], SB_CODE, e, t) for lo in (0, 4, 8, 12)], w)
    print("[final gnn] TSO 1 and 4 (trained together, extra register draws, bound p > 0.99)", flush=True)
    e = env(TSO, FWSTEP=1, FWHOURS=720, FWK=5, DOCERR="0.20", ANGLE="0.1", CLF=clf, FE="", OUTSFX="_final_gnn",
            FWGLO="-1", FWGHI="2", MINGAIN="0.001", FWPMAX="0.99", DRAWS="2", GNN_THREADS="1")
    parallel([(["exp_tso_draws.py", "build", str(a), str(a + 10)], FW_CODE, e, t) for a in range(0, 160, 10)], w)
    run(["exp_tso_joint.py"], FW_CODE, e, t)
    parallel([(["exp_final_fw.py", "uc1", "run", str(a), str(a + 6)], FW_CODE, e, t) for a in range(0, 96, 6)] +
             [(["exp_final_fw7.py", "run", str(a), str(a + 6)], FW_CODE, e, t) for a in range(0, 66, 6)], w)
    subprocess.run([sys.executable, os.path.join(HERE, "final_table.py"), "--work", WORK, "--clf", clf])


def final(w, clf):
    """Final method with classifier clf on the six main experiments; runs original() first if needed."""
    if clf == "gnn":
        return final_gnn(w)
    original(w)
    t = f"final_{clf}_"
    gnn = clf == "gnn"                      # the GNN gets bus-level inputs and its graph instead of rel / loc
    fe_lv, fe_mv = ("", "") if gnn else ("rel,loc", "rel")
    xt = dict(GNN_THREADS=str(min(8, os.cpu_count() or 1))) if gnn else {}
    # DSO 1: LV
    print(f"[final {clf}] DSO use case 1 (LV)", flush=True)
    e = env("lv_doc80", DOCERR="0.20", CANDS="all", CLF=clf, FE=fe_lv, PASS2="1", SUFFIX=f"_month_final_{clf}", **FINAL, **xt)
    run(["exp_final_lv.py", "0"], SB_CODE, e, t)                    # trains both passes once
    parallel([(["exp_final_lv.py", str(i)], SB_CODE, e, t) for i in range(1, len(LV))], w)
    # DSO 2 and 3 (the grid columns are not used; combined_p2 is the final method)
    print(f"[final {clf}] DSO use cases 2 and 3", flush=True)
    for script in ("exp_final_feeder.py", "exp_final_phase.py"):
        run([script], SB_CODE, env("lv_doc80", DOCERR="0.20", CLF=clf, ASSIGN_GATE="1.01", PASS2="1",
                                   SUFFIX2=f"_final_{clf}", **FINAL, **xt), t)
    # DSO 4: MV, first pass, residual around it, second pass
    print(f"[final {clf}] DSO use case 4 (MV)", flush=True)
    s = "mv_doc80"; mvo = os.path.join(WORK, s, "simbench", f"final_mv85_month_{clf}")
    e1 = env(s, DOCERR="0.20", MVSET="85", VAR=clf, FE=fe_mv, OUTTAG="", **FINAL, **xt)
    run(["-c", "import sys; sys.argv=['x','summary']; import exp_final_mv as E; E.data()"], SB_CODE, e1, t + "p1_")
    e2 = env(s, DOCERR="0.20", MVSET="85", VAR=clf, FE=fe_mv, OUTTAG="_p2", MVPASS2="1",
             P1SRC=os.path.join(mvo, "data.pkl"), **FINAL, **xt)
    parallel([(["exp_final_mv.py", "ext", str(i)], SB_CODE, e2, t) for i in range(len(MV))], w)
    run(["-c", "import sys; sys.argv=['x','summary']; import exp_final_mv as E; E.data()"], SB_CODE, e2, t + "p2_")
    parallel([(["exp_final_mv.py", str(i)], SB_CODE, e2, t) for i in (0, 1, 3)] +
             [(["exp_final_mv.py", "2", f"{lo}-{lo + 4}"], SB_CODE, e2, t) for lo in (0, 4, 8, 12)], w)
    # TSO 1 and 4: first pass, second-pass features, second pass
    for uc, script, pre, n in (("uc1", "exp_final_fw.py", ["uc1"], 96), ("uc4", "exp_final_fw7.py", [], 66)):
        print(f"[final {clf}] TSO {uc}", flush=True)
        e = env(TSO, FWSTEP=1, FWHOURS=720, FWK=5, DOCERR="0.20", ANGLE="0.1", CLF=clf, FE=fe_lv,
                OUTSFX=f"_final_{clf}", FWGLO="-1", FWGHI="2", MINGAIN="0.001", **xt)
        run([script] + pre + ["run", "0", "0"], FW_CODE, e, t)
        parallel([([script] + pre + ["pass2", str(a), str(a + 6)], FW_CODE, e, t) for a in range(0, n, 6)], w)
        e2 = dict(e, PASS2="1")
        run([script] + pre + ["run", "0", "0"], FW_CODE, e2, t + "p2_")
        parallel([([script] + pre + ["run", str(a), str(a + 6)], FW_CODE, e2, t + "p2_") for a in range(0, n, 6)], w)
    subprocess.run([sys.executable, os.path.join(HERE, "final_table.py"), "--work", WORK, "--clf", clf])


def collect():
    R = os.path.join(WORK, "results")
    pairs = []
    for L in LEVELS:
        pairs += [(f"lv_doc{L}/simbench/final_lv_month", f"simbench_lv_doc{L}/uc1_final_lv"),
                  (f"lv_doc{L}/simbench/final_feeder_month.csv", f"simbench_lv_doc{L}/uc2_feeder.csv"),
                  (f"lv_doc{L}/simbench/final_phase_month.csv", f"simbench_lv_doc{L}/uc3_phase.csv"),
                  (f"lv_doc{L}/simbench/final_feeder_nohead_month.csv", f"simbench_lv_doc{L}/uc2_feeder_no_head_metering.csv"),
                  (f"lv_realistic_doc{L}/simbench/final_lv_month", f"simbench_lv_realistic_doc{L}/uc1_final_lv"),
                  (f"lv_realistic_doc{L}/simbench/final_phase_month.csv", f"simbench_lv_realistic_doc{L}/uc3_phase.csv"),
                  (f"mv_doc{L}/simbench/final_mv85_month", f"simbench_mv_doc{L}/uc4_final_mv"),
                  (f"far_west_fast_realistic_doc{L}/far_west/final_fw_month", f"far_west_fast_realistic_doc{L}/uc1_final_fw")]
    pairs += [("lv_doc70_missing/simbench/final_feeder_missing_month.csv", "simbench_lv_doc70/uc2_feeder_30pct_unlabelled.csv"),
              ("lv_realistic_doc80/simbench/final_lv_month_selftrain", "simbench_lv_realistic_doc80/uc1_selftrain"),
              ("mv_doc80_meter50/simbench/final_mv85_month", "simbench_mv_doc80_meter50/uc4_final_mv"),
              ("far_west_doc80/far_west/final_fw_month", "far_west_doc80/uc1_final_fw"),
              ("far_west_doc80/far_west/final_fw7_month", "far_west_doc80/uc4_final_fw"),
              ("far_west_fast_realistic_doc80/far_west/final_fw7_month", "far_west_fast_realistic_doc80/uc4_final_fw")]
    for a, b in pairs:
        src, dst = os.path.join(WORK, a), os.path.join(R, b)
        if not os.path.exists(src):
            print("  missing:", a); continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.pkl"))
        else:
            shutil.copy(src, dst)
    print("collected in", R)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["lv", "lv_realistic", "selftrain", "mv", "far_west",
                                                       "far_west_fast", "collect", "tables", "original", "final"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--clf", default="xgb_tuned", choices=["xgb_tuned", "tabfm", "gnn"], help="classifier of the final method")
    a = ap.parse_args()
    if a.stage == "final":
        final(a.workers, a.clf)
    elif a.stage == "collect":
        collect()
    elif a.stage == "tables":
        subprocess.run([sys.executable, os.path.join(HERE, "make_tables.py"), "--dir", os.path.join(WORK, "results")])
    else:
        globals()[a.stage](a.workers)
