"""Train one network of config.TRAIN, leave-one-group-out.

Round r holds out group r of every use case (LV feeder r; MV configuration group r, r < 4; transmission configuration
group r, r < 5) and uses group (r + 1) mod 6 for early stopping; the rest is the training set. Each round trains
config.GNN["SEEDS"] networks with different seeds (the ensemble) and saves them in <FM_WORK>/models/<name>/.

    python train.py <name>              all six rounds
    python train.py <name> --round r    one round (a SLURM array task)

fewshot_<uc> (experiment H) writes several networks per round: pre_<uc> (the other five use cases, usual training),
then for every pct of config.FEWSHOT_PCT the same pct% of the use case's training and validation cases (one random
draw per round, nested: the 10% cases are part of the 25%) trains fs_<uc>_<pct> (pre_<uc> fine-tuned, same seed) and
fsx_<uc>_<pct> (from scratch). The test group of the round is never used.
"""
import argparse
import os
import time

import numpy as np

import config as C
import model as MD


def train_round(name, r, G, M, threads):
    te = [k for k in G if M[k]["fold"] == r]
    if not te:
        return
    v = (r + 1) % 6
    tr = [G[k] for k in G if M[k]["fold"] not in (r, v)]
    va = [G[k] for k in G if M[k]["fold"] == v]
    import torch
    os.makedirs(MD.model_dir(name), exist_ok=True)
    for s in range(C.GNN["SEEDS"]):
        path = os.path.join(MD.model_dir(name), f"r{r}_s{s}.pt")
        if os.path.exists(path):
            continue
        t = time.time()
        state, st, ep = MD.fit(tr, va, s, threads)
        torch.save(dict(state=state, stats=st, epoch=ep, round=r, seed=s), path)
        with open(os.path.join(MD.model_dir(name), "train_log.txt"), "a") as f:
            f.write(f"round {r} seed {s}: {len(tr)} training / {len(va)} validation graphs, kept epoch {ep}, "
                    f"{time.time() - t:.0f} s\n")
        print(f"{name} round {r} seed {s} kept epoch {ep} ({time.time() - t:.0f} s)", flush=True)


def _save(name, r, s, tr, va, fit_out, t):
    import torch
    state, st, ep = fit_out
    os.makedirs(MD.model_dir(name), exist_ok=True)
    torch.save(dict(state=state, stats=st, epoch=ep, round=r, seed=s), os.path.join(MD.model_dir(name), f"r{r}_s{s}.pt"))
    with open(os.path.join(MD.model_dir(name), "train_log.txt"), "a") as f:
        f.write(f"round {r} seed {s}: {len(tr)} training / {len(va)} validation graphs, kept epoch {ep}, "
                f"{time.time() - t:.0f} s\n")
    print(f"{name} round {r} seed {s}: {len(tr)} training graphs, kept epoch {ep} ({time.time() - t:.0f} s)", flush=True)


def fewshot_round(uc, r, G, M, threads):
    tgt = sorted(k for k in G if k[0] == uc)
    if not any(M[k]["fold"] == r for k in tgt):
        return
    import torch
    others = {k: g for k, g in G.items() if k[0] != uc}
    Mo = {k: M[k] for k in others}
    train_round(f"pre_{uc}", r, others, Mo, threads)                 # the five other use cases, usual rounds
    folds = sorted({M[k]["fold"] for k in tgt})
    v = folds[(folds.index(r) + 1) % len(folds)]                     # validation group of the use case itself
    pool_tr = [k for k in tgt if M[k]["fold"] not in (r, v)]
    pool_va = [k for k in tgt if M[k]["fold"] == v]
    rng = np.random.default_rng(1000 + 10 * r + C.TASK[uc])
    o_tr, o_va = rng.permutation(len(pool_tr)), rng.permutation(len(pool_va))
    for pct in C.FEWSHOT_PCT:
        tr = [G[pool_tr[i]] for i in o_tr[:max(2, round(pct / 100 * len(pool_tr)))]]
        va = [G[pool_va[i]] for i in o_va[:max(1, round(pct / 100 * len(pool_va)))]]
        for s in range(C.GNN["SEEDS"]):
            for name, init in ((f"fsx_{uc}_{pct}", None), (f"fs_{uc}_{pct}", f"pre_{uc}")):
                if os.path.exists(os.path.join(MD.model_dir(name), f"r{r}_s{s}.pt")):
                    continue
                d = torch.load(os.path.join(MD.model_dir(init), f"r{r}_s{s}.pt"), weights_only=False) if init else None
                t = time.time()
                _save(name, r, s, tr, va, MD.fit(tr, va, s, threads, init=d), t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=sorted(C.TRAIN))
    ap.add_argument("--round", type=int)
    ap.add_argument("--threads", type=int, default=C.WORKERS)
    a = ap.parse_args()
    spec = C.TRAIN[a.name]
    os.makedirs(MD.model_dir(a.name), exist_ok=True)
    G, M = MD.load_graphs(spec["data"], spec.get("mask"))
    print(f"[train] {a.name}: {len(G)} graphs " + str({uc: sum(1 for k in G if k[0] == uc) for uc in spec['data']}), flush=True)
    for r in ([a.round] if a.round is not None else range(6)):
        if spec.get("fewshot"):
            fewshot_round(spec["fewshot"], r, G, M, a.threads)
        else:
            train_round(a.name, r, G, M, a.threads)
    print(f"[train] {a.name} done", flush=True)


if __name__ == "__main__":
    main()
