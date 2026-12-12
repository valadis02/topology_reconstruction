"""The shared graph neural network: architecture and graph builders of ../combined_method/simbench/exp_multitask_ext.py
(Dong Liu), with six output heads (the six use cases) and edge inputs of up to ten numbers (transmission with PMU
angles). Training as exp_multitask_ext.train_predict (binary cross-entropy averaged per use case and then over the use
cases of a batch, Adam, early stopping on a validation group); here the trained networks are kept on disk so that every
scenario is scored by the same networks.
"""
import copy
import glob
import os
import pickle
import sys

import numpy as np

import config as C

sys.path.insert(0, C.CM)
sys.path.insert(0, os.path.join(C.CM, "simbench"))
_argv = sys.argv
sys.argv = sys.argv[:1]                   # exp_multitask_ext reads its own arguments at import
import exp_multitask_ext as DM  # noqa: E402
sys.argv = _argv

DM.NE = 10                                # edge inputs: 7 in Dong's model; 10 for transmission with angle features
DM.N_TASKS = len(C.UCS)
for _k, _v in C.GNN.items():
    setattr(DM, _k, _v)

# inputs that carry the power-flow residual (ablation "phys"): column index per (use case, edge type)
PHYS_COLS = {"dso1": [3], "dso4": [3], "tso1": [3], "tso4": [3],      # Delta J_e
             "dso2": [2],                                             # power-balance gain
             "dso3": [4, 5]}                                          # phase residual and its rank
# inputs computed from the physics of the method (ablation "raw", experiment I): variance distance, its rank, the
# spanning-tree flag and Delta J (and the same three of the angles in transmission), the power-balance gain, the phase
# residual; plus the node input "spread of the voltage difference to the root" (column 1 of node_row). What stays: the
# register state, the spread / mean of V, P, Q per bus, voltage correlations, line data, degree, root flag.
RAW_COLS = {"dso1": [0, 1, 2, 3], "dso4": [0, 1, 2, 3], "tso1": [0, 1, 2, 3, 7, 8, 9], "tso4": [0, 1, 2, 3, 7, 8, 9],
            "dso2": [2], "dso3": [4, 5]}
RAW_NODE_COLS = [1]
LABEL_EDGE_TYPE = {"dso1": 0, "dso2": 1, "dso3": 3, "dso4": 0, "tso1": 0, "tso4": 0}


def load_graphs(spec, mask=None):
    """spec: use case -> scenario. Returns {(uc, case): graph}, {(uc, case): meta}."""
    G, M = {}, {}
    for uc, s in spec.items():
        path = os.path.join(C.FM_WORK, "graphs", s, f"{uc}.pkl")
        if not os.path.exists(path):
            sys.exit(f"missing {path}: run  python data.py {s} {uc}")
        d = pickle.load(open(path, "rb"))
        for cs, g in d["graphs"].items():
            if mask in ("phys", "raw"):
                g = dict(g); xe = g["xe"].copy()
                rows = g["et"] == LABEL_EDGE_TYPE[uc]
                xe[np.ix_(rows, (PHYS_COLS if mask == "phys" else RAW_COLS)[uc])] = 0.0
                g["xe"] = xe
                if mask == "raw":
                    xn = g["xn"].copy(); xn[:, RAW_NODE_COLS] = 0.0; g["xn"] = xn
            G[(uc, cs)] = g; M[(uc, cs)] = d["meta"][cs]
    return G, M


def _tensors(g, st):
    import torch
    xe = g["xe"].copy()
    for t in range(DM.N_EDGE_TYPES):
        m = g["et"] == t
        xe[m] = (xe[m] - st["edge"][t][0]) / st["edge"][t][1]
    return (torch.tensor((g["xn"] - st["mn"]) / st["sn"], dtype=torch.float32), torch.tensor(xe, dtype=torch.float32),
            torch.tensor(g["ei"], dtype=torch.long), torch.tensor(g["et"], dtype=torch.long),
            torch.tensor(g["tk"], dtype=torch.long), torch.tensor(g["y"], dtype=torch.float32))


def fit(train_graphs, val_graphs, seed, threads=2, init=None):
    """Same training as exp_multitask_ext.train_predict; returns (state_dict, input statistics, kept epoch).
    init: a saved network (dict state, stats) to start from (fine-tuning, experiment H); its input statistics are kept."""
    import torch
    torch.manual_seed(seed); torch.set_num_threads(threads)
    if init is not None:
        st = init["stats"]
    else:
        XN = np.concatenate([g["xn"] for g in train_graphs])
        st = dict(mn=XN.mean(0), sn=XN.std(0) + 1e-9, edge={}, n_in=XN.shape[1])
        for t in range(DM.N_EDGE_TYPES):
            rows = [g["xe"][g["et"] == t] for g in train_graphs]
            A = np.concatenate(rows) if sum(len(r) for r in rows) else np.zeros((1, DM.NE))
            st["edge"][t] = (A.mean(0), A.std(0) + 1e-9)
    tr = [_tensors(g, st) for g in train_graphs]
    va = [_tensors(g, st) for g in val_graphs] if val_graphs else []

    def merge(items):
        out, off = [[], [], [], [], [], []], 0
        for xn, xe, ei, et, tk, y in items:
            for k, v in enumerate((xn, xe, ei + off, et, tk, y)):
                out[k].append(v)
            off += xn.shape[0]
        return (torch.cat(out[0]), torch.cat(out[1]), torch.cat(out[2], 1), torch.cat(out[3]), torch.cat(out[4]),
                torch.cat(out[5]))

    model = DM.build_model(st["n_in"])
    if init is not None:
        model.load_state_dict(init["state"])
    opt = torch.optim.Adam(model.parameters(), lr=DM.LR, weight_decay=1e-4)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    rng = np.random.default_rng(seed)

    def val_loss():
        model.eval(); tot, cnt = np.zeros(DM.N_TASKS), np.zeros(DM.N_TASKS)
        with torch.no_grad():
            for xn, xe, ei, et, tk, y in va:
                out = model(xn, xe, ei, et, tk)
                for t in range(DM.N_TASKS):
                    m = tk == t
                    if bool(m.any()):
                        tot[t] += float(bce(out[m], y[m], reduction="sum")); cnt[t] += int(m.sum())
        model.train(); ok = cnt > 0
        return float((tot[ok] / cnt[ok]).mean()) if ok.any() else float("inf")

    best, best_state, best_ep, bad = float("inf"), None, DM.EPOCHS, 0
    for ep in range(DM.EPOCHS):
        model.train()
        order = rng.permutation(len(tr))
        for s0 in range(0, len(order), DM.BATCH):
            xn, xe, ei, et, tk, y = merge([tr[k] for k in order[s0:s0 + DM.BATCH]])
            out = model(xn, xe, ei, et, tk)
            losses = [bce(out[tk == t], y[tk == t]) for t in range(DM.N_TASKS) if bool((tk == t).any())]
            loss = sum(losses) / len(losses)
            opt.zero_grad(); loss.backward(); opt.step()
        if va and (ep + 1) % DM.EVAL_EVERY == 0:
            vl = val_loss()
            if vl < best - 1e-6:
                best, best_state, best_ep, bad = vl, copy.deepcopy(model.state_dict()), ep + 1, 0
            else:
                bad += 1
                if bad >= DM.PATIENCE:
                    break
    return (best_state if best_state is not None else model.state_dict()), st, best_ep


def model_dir(name):
    return os.path.join(C.FM_WORK, "models", name)


def load_networks(name):
    """{round: [(model, stats), ...]} of a trained network (one per seed)."""
    import torch
    out = {}
    for f in sorted(glob.glob(os.path.join(model_dir(name), "r*_s*.pt"))):
        r = int(os.path.basename(f)[1:].split("_")[0])
        d = torch.load(f, weights_only=False)
        m = DM.build_model(d["stats"]["n_in"]); m.load_state_dict(d["state"]); m.eval()
        out.setdefault(r, []).append((m, d["stats"]))
    if not out:
        sys.exit(f"no trained network {name} in {model_dir(name)}: run  python train.py {name}")
    return out


def predict(nets, g, fold):
    """Mean probability of the networks of the round that held out this case's group (the ensemble)."""
    import torch
    if fold not in nets:
        raise KeyError(f"no network for group {fold}")
    ps = []
    with torch.no_grad():
        for m, st in nets[fold]:
            ps.append(torch.sigmoid(m(*_tensors(g, st)[:5])).numpy())
    return np.mean(ps, 0)
