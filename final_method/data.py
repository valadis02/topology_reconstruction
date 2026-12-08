"""Data of the final_method experiments: the cases of one scenario and one use case, the original combined method on
them (the baseline of the tables) and the graphs of the shared network.

    python data.py prep [--workers W]                  power flows shared by every scenario (run once, first)
    python data.py <scenario> <use case> [--workers W] cases + baseline + graphs of one scenario and use case

Every scenario lives in <CM_WORK>/fm_<scenario>; finished steps leave a marker there and are skipped when the job is
run again (after a time-out, resubmit). The graphs go to <FM_WORK>/graphs/<scenario>/<use case>.pkl.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import config as C

sys.path.insert(0, C.CM)
import run_all as R  # noqa: E402  (env, lv_profiles, fw_inputs, link)

SB_CODE, FW_CODE = R.SB_CODE, R.FW_CODE
UC_ENV = {"dso1": dict(CANDS="all"), "dso2": dict(ASSIGN_GATE="1.01"), "dso3": {}, "dso4": dict(MVSET="85"),
          "tso1": dict(FWSTEP="1", FWHOURS="720", FWK="5", ANGLE="0.1"),
          "tso4": dict(FWSTEP="1", FWHOURS="720", FWK="5", ANGLE="0.1")}


def scenario_env(s, uc):
    kw = dict(DOCERR="0.20", FM_SCENARIO=s, FM_WORK=C.FM_WORK)
    kw.update(UC_ENV[uc]); kw.update(C.SCENARIOS[s]["env"])
    return R.env(f"fm_{s}", **kw)


def step(args, cwd, e, tag=""):
    """One step, skipped if its marker exists; a failure stops the job (non-zero exit for SLURM)."""
    out = os.path.join(e["CM_WORK"], "done", "fm_" + tag + re.sub(r'[\\/:*?"<>|]', "-", "_".join(args))[:150])
    if os.path.exists(out):
        return
    print("  $", " ".join(args), f"[{os.path.basename(e['CM_WORK'])}]", flush=True)
    r = subprocess.run([sys.executable, "-W", "ignore"] + args, cwd=cwd, env=e)
    if r.returncode:
        sys.exit(f"step failed (exit {r.returncode}): {' '.join(args)}")
    os.makedirs(os.path.dirname(out), exist_ok=True); open(out, "w").close()


def parallel(jobs, w):
    with ThreadPoolExecutor(max(1, w)) as ex:
        list(ex.map(lambda j: step(*j), jobs))


def link(src, dst):
    """Symbolic link; a copy where links are not allowed (Windows without developer mode)."""
    if os.path.lexists(dst):
        return
    try:
        os.symlink(src, dst, target_is_directory=os.path.isdir(src))
    except FileExistsError:                      # another job of the same scenario linked it first
        pass
    except (OSError, NotImplementedError):
        import shutil
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def mv_moved(i, docerr):
    """How many open points of MV network i are moved at this error rate (the simulations depend only on this)."""
    e = R.env("mv_tmp", DOCERR=docerr, MVSET="85")
    out = subprocess.run([sys.executable, "-W", "ignore", "-c",
                          f"import simbench as sb, mv_sim as M, os; net=sb.get_simbench_net(M.MV_NETS[{i}]); "
                          f"n=int((M.mv_model(net)[3]==0).sum()); print(max(1, round(float(os.environ['DOCERR'])*n)))"],
                         cwd=SB_CODE, env=e, capture_output=True, text=True)
    if out.returncode:
        sys.exit(out.stderr[-2000:])
    return out.stdout.strip().splitlines()[-1]


def mv_sim_env(i, docerr):
    m = mv_moved(i, docerr)
    return R.env(f"mv_sim_m{m}", DOCERR=docerr, MVSET="85", INDIV="1", NETS=i)


def prep(w):
    """Power flows shared by every scenario: LV month, MV configurations for each error rate, Far West month."""
    print("[prep] LV power flow (personalized profiles)", flush=True)
    R.lv_profiles(w)
    rates = sorted({C.SCENARIOS[s]["env"].get("DOCERR", "0.20") for s in C.SCENARIOS if "dso4" in C.SCENARIOS[s]["ucs"]})
    print("[prep] MV configurations for the error rates", rates, flush=True)
    for docerr in rates:
        for i in range(len(R.MV)):
            step(["mv_sim.py", "100000", f"net{i}"], SB_CODE, mv_sim_env(i, docerr))
    print("[prep] Far West: one month of hourly AC power flow per configuration", flush=True)
    R.fw_inputs(w)


def lv_link(e):
    d = os.path.join(e["CM_WORK"], "simbench"); os.makedirs(d, exist_ok=True)
    link(os.path.join(R.WORK, "lv_profiles", "simbench", "sb_cache_month"), os.path.join(d, "sb_cache_month"))


def export(uc, e):
    step([os.path.join(C.HERE, "export_graphs.py"), uc], C.HERE, e, tag=f"{e['FM_SCENARIO']}_")


def dso1(e, w):
    lv_link(e)
    parallel([(["exp_lv_pipeline.py", "class_0.5", str(i)], SB_CODE, e) for i in range(len(R.LV))], w)
    step(["exp_lv_pipeline.py", "class_0.5", "combine"], SB_CODE, e)
    step(["exp_final_lv.py", "0"], SB_CODE, e)                     # baseline: trains the forests once
    parallel([(["exp_final_lv.py", str(i)], SB_CODE, e) for i in range(1, len(R.LV))], w)


def dso2(e, w):
    lv_link(e)
    step(["exp_final_feeder_ext.py"], SB_CODE, e)                 # cases, baseline, cache of the graph model


def dso3(e, w):
    lv_link(e)
    step(["exp_final_phase_ext.py"], SB_CODE, e)


def dso4(e, w):
    cache = os.path.join(e["CM_WORK"], "simbench", "mv_cache85_month"); os.makedirs(cache, exist_ok=True)
    for i, code in enumerate(R.MV):
        se = mv_sim_env(i, e["DOCERR"])
        step(["mv_sim.py", "100000", f"net{i}"], SB_CODE, se)    # normally done in prep
        src = os.path.join(se["CM_WORK"], "simbench", "mv_cache85_month")
        for f in os.listdir(src):
            if f.startswith(code):
                link(os.path.join(src, f), os.path.join(cache, f))
    parallel([(["exp_mv.py", "class_0.5", c, f"{lo}-{lo + 4}"], SB_CODE, e) for c in R.MV for lo in (0, 4, 8, 12)], w)
    step(["-c", "import sys; sys.argv=['x','summary']; import exp_final_mv as E; E.data()"], SB_CODE, e)
    parallel([(["exp_final_mv.py", str(i)], SB_CODE, e) for i in (0, 1, 3)] +
             [(["exp_final_mv.py", "2", f"{lo}-{lo + 4}"], SB_CODE, e) for lo in (0, 4, 8, 12)], w)
    step(["exp_final_mv_ext.py"], SB_CODE, e)                     # cache of the graph model


def fw_link(e):
    q = os.path.join(R.WORK, "fw_scenarios", "far_west")
    d = os.path.join(e["CM_WORK"], "far_west"); os.makedirs(d, exist_ok=True)
    for name in ("scen_q_month", "scen_multi_q_month", "scen_fw7_month"):
        link(os.path.join(q, name), os.path.join(d, name))


def tso1(e, w):
    fw_link(e)
    cfg = json.load(open(os.path.join(FW_CODE, "configs.json")))
    n1 = 3 * (len(cfg["singles"]) + len(cfg["multi"])); st = max(1, n1 // (4 * max(1, w)))
    parallel([(["fw_ac.py", "build", "uc1", str(a), str(min(a + st, n1))], FW_CODE, e) for a in range(0, n1, st)], w)
    step(["exp_final_fw.py", "uc1", "run", "0", "0"], FW_CODE, e)  # baseline: trains the forests once
    parallel([(["exp_final_fw.py", "uc1", "run", str(a), str(a + 6)], FW_CODE, e) for a in range(0, 96, 6)], w)
    step(["exp_final_fw_ext.py"], FW_CODE, e)                     # cache of the graph model


def tso4(e, w):
    fw_link(e)
    cfg = json.load(open(os.path.join(FW_CODE, "configs.json")))
    n4 = len(cfg["seven_out"]) + 5; st = max(1, n4 // (4 * max(1, w)))
    parallel([(["exp_final_fw7.py", "build", str(a), str(min(a + st, n4))], FW_CODE, e) for a in range(0, n4, st)], w)
    step(["exp_final_fw7.py", "run", "0", "0"], FW_CODE, e)
    parallel([(["exp_final_fw7.py", "run", str(a), str(a + 6)], FW_CODE, e) for a in range(0, 66, 6)], w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario"); ap.add_argument("uc", nargs="?")
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    a = ap.parse_args()
    if a.scenario == "prep":
        return prep(a.workers)
    if a.scenario not in C.SCENARIOS or a.uc not in C.SCENARIOS[a.scenario]["ucs"]:
        sys.exit(f"unknown scenario / use case: {a.scenario} {a.uc}")
    print(f"[data] {a.scenario} {a.uc}  {C.SCENARIOS[a.scenario]['env']}", flush=True)
    e = scenario_env(a.scenario, a.uc)
    globals()[a.uc](e, a.workers)
    export(a.uc, e)
    print(f"[data] {a.scenario} {a.uc} done", flush=True)


if __name__ == "__main__":
    main()
