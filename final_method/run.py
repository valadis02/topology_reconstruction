"""All experiments of the paper as a list of jobs in four stages: data -> train -> eval -> tables.

    python run.py count <stage> [--only A,B]        number of jobs of a stage (for a SLURM array)
    python run.py list  <stage> [--only A,B]        the jobs of a stage, one per line
    python run.py job   <stage> <index> [--only ..] run one job (SLURM_ARRAY_TASK_ID)
    python run.py local [--only A,B] [--workers W]  everything on this machine, stage after stage

stage: prep | data | train | eval | tables.  --only: experiments of config.EVALS, e.g. A,B, or the share of one
person (config.SPLIT): --only dong (A, C, E, G on DelftBlue) or --only valantis (B, D, F on the laptop).
Every job skips work that is already finished, so a stage can be submitted again after a time-out.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import config as C

HERE = C.HERE


def experiments(only):
    if only in C.SPLIT:                                   # --only dong | valantis
        only = ",".join(C.SPLIT[only])
    return [e for e in C.EVALS if not only or e in only.split(",")]


def jobs(stage, only):
    ex = experiments(only)
    if stage == "prep":
        return [["data.py", "prep"]]
    if stage == "data":
        need = []
        for e in ex:
            for s in C.NEEDS[e]["data"]:
                for uc in C.SCENARIOS[s]["ucs"]:
                    if [s, uc] not in need:
                        need.append([s, uc])
        # the TSO data jobs are the longest: start them first
        need.sort(key=lambda j: (not j[1].startswith("tso"), j[0] != "base"))
        return [["data.py", s, uc] for s, uc in need]
    if stage == "train":
        nets = []
        for e in ex:
            for n in C.NEEDS[e]["train"]:
                if n not in nets:
                    nets.append(n)
        return [["train.py", n, "--round", str(r)] for n in nets for r in range(6)]
    if stage == "eval":
        out = []
        for e in ex:
            for s, n, variants, ucs in C.EVALS[e]:
                for uc in ucs:
                    for part in range(C.PARTS[uc]):
                        j = ["evaluate.py", s, n, uc, str(part), "--variants", ",".join(variants)]
                        if j not in out:
                            out.append(j)
        out.sort(key=lambda j: not j[3].startswith("tso"))           # the transmission searches first
        return out
    if stage == "tables":
        return [["tables.py"]]
    sys.exit(f"unknown stage {stage}")


def run_job(args):
    print("$", " ".join(args), flush=True)
    return subprocess.run([sys.executable, "-W", "ignore"] + args, cwd=HERE).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["count", "list", "job", "local"])
    ap.add_argument("stage", nargs="?"); ap.add_argument("index", nargs="?", type=int)
    ap.add_argument("--only", default=os.environ.get("FM_ONLY", ""))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "count":
        print(len(jobs(a.stage, a.only)))
    elif a.cmd == "list":
        for k, j in enumerate(jobs(a.stage, a.only)):
            print(k, " ".join(j))
    elif a.cmd == "job":
        J = jobs(a.stage, a.only)
        if a.index >= len(J):
            sys.exit(f"index {a.index} >= {len(J)} jobs")
        sys.exit(run_job(J[a.index]))
    else:
        for stage in ("prep", "data", "train", "eval", "tables"):
            J = jobs(stage, a.only)
            print(f"=== {stage}: {len(J)} jobs", flush=True)
            with ThreadPoolExecutor(a.workers if stage in ("eval", "train") else 1) as ex:
                codes = list(ex.map(run_job, J))
            if any(codes) and stage != "tables":
                sys.exit(f"{sum(1 for c in codes if c)} jobs of stage {stage} failed")


if __name__ == "__main__":
    main()
