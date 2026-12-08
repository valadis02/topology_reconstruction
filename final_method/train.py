"""Train one network of config.TRAIN, leave-one-group-out.

Round r holds out group r of every use case (LV feeder r; MV configuration group r, r < 4; transmission configuration
group r, r < 5) and uses group (r + 1) mod 6 for early stopping; the rest is the training set. Each round trains
config.GNN["SEEDS"] networks with different seeds (the ensemble) and saves them in <FM_WORK>/models/<name>/.

    python train.py <name>              all six rounds
    python train.py <name> --round r    one round (a SLURM array task)
"""
import argparse
import os
import time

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
        train_round(a.name, r, G, M, a.threads)
    print(f"[train] {a.name} done", flush=True)


if __name__ == "__main__":
    main()
