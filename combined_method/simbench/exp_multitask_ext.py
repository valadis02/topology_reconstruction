"""FM roadmap steps 2-3: ONE graph format and ONE graph neural network for use cases 1-4. Original files untouched.

Unified graph. Every case is a graph with typed nodes and typed edges:
  node types  0 LV bus (UC1)   1 customer (UC2, UC3)   2 feeder head, virtual (UC2)   3 phase, virtual (UC3)   4 MV bus (UC4)
              5 transmission bus (FW1: ACTIVSg2000 Far West, 91 buses, 108 branches, meshed)
  node input  the same 8 numbers for every node, from its own measurements (+ one-hot node type):
              std V, std (V - V_reference), std P, std Q, mean P, mean Q (injection sign), degree, is-root
  edge types  0 candidate line (UC1 LV lines, UC4 MV ring lines, FW1 transmission branches): the 6 features of the
                original method (+ the reference state of the branch for FW1)
              1 customer -> feeder node (UC2): the 4 original UC2 features
              2 customer - customer, 5 most correlated voltages (UC2, UC3): context, no label
              3 customer -> phase node (UC3): the 7 original UC3 features
              4 fixed line (UC4: non-ring lines and busbar couplings, always closed): log r, log x; context, no label
              Every edge type has its own input encoder (edge inputs padded to 7 numbers).
  task heads  one output head per use case (labelled edges only): UC1 line exists, UC2 customer on feeder,
              UC3 customer on phase, UC4 ring line closed.
Model: shared edge-aware message passing over ALL edges; loss = mean over the use cases in a batch.
Decoding as in the original methods:
  UC1  Kruskal on p -> physics refinement (gate GLO/GHI)                   columns uc1_steps_1_3, uc1
  UC2  highest p per customer -> power-balance refinement (every customer)  columns uc2_steps_1_3, uc2
  UC3  highest p per customer -> three-phase residual refinement (p < 0.95)  columns uc3_steps_1_3, uc3
  UC4  radial decode on p -> exchange of unsure ring lines (MV pipeline)     columns uc4_steps_1_3, uc4 (+ open points, false openings)
  FW1  supply-connected decode, then every p > 0.5 -> AC refinement (Far West pipeline)  columns fw1_steps_1_3, fw1
Folds (6 training rounds): round r tests LV feeder r (UC1-3, the feeder is unseen for every LV use case) and the UC4
configurations of group r (r < 4; configurations of each MV network split into 4 groups, as in the original UC4 protocol).

FW1 cases: one network, configurations split into 5 groups (truth configuration mod 5), as the original 5-fold protocol.
TASKS = all (uc1-uc4) | allfw (uc1-uc4 + fw1) | both (= uc1,uc2) | a comma list, e.g. uc1  or  uc3,uc4,fw1
Needs the caches: UC1 features (lv_doc80), UC2 (run_methods_ext.py --method uc2), UC3 (--method uc3),
UC4 (run_all_ext.py --stage mv_uc4_80).

Early stopping (EARLY=1): in training round r the fold (r+1) mod 6 is a validation set (taken out of the training data;
the test fold is never seen); the validation loss is checked every EVAL_EVERY epochs, the best model is kept, training
stops after PATIENCE checks without improvement (EPOCHS = upper limit). Results in folders *_es.
Environment: TASKS (all)  EARLY (1)  QUICK (1 = 40 epochs, 1 seed, folders *_quick)  EPOCHS (150)  HIDDEN (64)  LAYERS (3)  LR (1e-3)
             SEEDS (3)  THREADS (2)  BATCH (8)  MV_WORK (UC4 folder, default <CM_WORK>/../mv_doc80/simbench)
usage:  python exp_multitask_ext.py smoke                 self-test, synthetic graphs of all four use cases (seconds)
        python exp_multitask_ext.py <feeder index>        train (first call) + decode UC1-3 of that LV feeder
        python exp_multitask_ext.py uc4dec <net index>    decode UC4 of one MV network (env of mv_doc80, MT_DIR set)
        python exp_multitask_ext.py fwdec <part 0-7>      decode FW1, every 8th case (env of far_west_doc80, MT_DIR set)
        python exp_multitask_ext.py summary
        (normally all through  run_methods_ext.py --method mt --set TASKS=all)
"""
import os
import sys
import time

import numpy as np

QUICK = os.environ.get("QUICK") == "1"
_T = os.environ.get("TASKS", "all")
GROUPS = {"all": {"uc1", "uc2", "uc3", "uc4"}, "allfw": {"uc1", "uc2", "uc3", "uc4", "fw1"}, "both": {"uc1", "uc2"}}
TASKS = sorted(GROUPS.get(_T, set(_T.split(","))))
TAG = _T.replace(",", "+")
EPOCHS = int(os.environ.get("EPOCHS", 40 if QUICK else 150))
HIDDEN = int(os.environ.get("HIDDEN", 64))
LAYERS = int(os.environ.get("LAYERS", 3))
LR = float(os.environ.get("LR", 1e-3))
SEEDS = int(os.environ.get("SEEDS", 1 if QUICK else 3))
THREADS = int(os.environ.get("THREADS", 2))
BATCH = int(os.environ.get("BATCH", 8))
EARLY = os.environ.get("EARLY") == "1"                 # early stopping on a validation fold (inside the training data)
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 5))      # epochs between two validation checks
PATIENCE = int(os.environ.get("PATIENCE", 6))          # checks without improvement before stopping
NE, N_NODE_TYPES, N_EDGE_TYPES, N_TASKS = 7, 6, 5, 5
TASK_ID = {"uc1": 0, "uc2": 1, "uc3": 2, "uc4": 3, "fw1": 4}
UC1_COLS = ["log_dist", "dist_rank", "kruskal_in", "dJ", "log_corr", "doc"]
UC2_COLS = ["peer_top3", "peer_mean", "power_gain", "doc"]
UC3_COLS = ["sub_corr", "sub_rank", "peer_top3", "peer_mean", "resid", "resid_rank", "doc"]
FW_COLS = UC1_COLS + ["base_in"]                 # Far West: the UC1 features + the reference state of the branch
A_ = np.exp(2j * np.pi / 3)
PH = np.array([1, A_ ** -1, A_ ** -2])            # as phase_sim.PH


def slog(a):
    a = np.asarray(a, dtype=float)
    return np.sign(a) * np.log10(1 + np.abs(a))


def node_row(V=None, Vref=None, P=None, Q=None, deg=0, root=0.0):
    f = [V.std() if V is not None else 0.0, (V - Vref).std() if V is not None and Vref is not None else 0.0,
         P.std() if P is not None else 0.0, Q.std() if Q is not None else 0.0,
         P.mean() if P is not None else 0.0, Q.mean() if Q is not None else 0.0]
    f = [np.sign(x) * np.log10(abs(x) + 1e-9) if x != 0 else 0.0 for x in f]
    return f + [float(deg), float(root)]


def pad(x):
    x = np.asarray(x, float).reshape(len(x), -1) if len(x) else np.zeros((0, NE))
    return np.concatenate([x, np.zeros((x.shape[0], NE - x.shape[1]))], 1) if x.shape[1] < NE else x


def finish(xn_rows, node_type, ei, et, tk, xe, y):
    xn = np.concatenate([np.array(xn_rows, float), np.eye(N_NODE_TYPES)[node_type]], 1)
    ei = np.asarray(ei, int).reshape(2, -1)
    deg = np.bincount(ei.ravel(), minlength=len(xn)); xn[:, 6] = deg          # actual degree in this graph
    return dict(xn=xn, xe=np.asarray(xe, float), ei=ei, et=np.asarray(et, int), tk=np.asarray(tk, int), y=np.asarray(y, float))


def context_edges(C, k=5):
    n = C.shape[0]
    Cn = np.nan_to_num(np.asarray(C, float), nan=-np.inf); nn = np.argsort(-Cn, 1)[:, :min(k, n - 1)]
    ctx = sorted({(min(i, j), max(i, j)) for i in range(n) for j in nn[i] if i != j})
    a = np.array([p[0] for p in ctx], int); b = np.array([p[1] for p in ctx], int)
    xe = np.array([[np.nan_to_num(C[i, j])] for i, j in ctx]).reshape(-1, 1)
    return a, b, xe


# ----------------------------------------------------------------------------- graph builders
def graph_uc1(c, g):
    edges = list(g.edge); nodes = list(c["nodes"]); pos = {n: k for k, n in enumerate(nodes)}
    r = pos[c["root"]]
    xn = [node_row(c["V"][:, pos[n]], c["V"][:, r], c["P"][:, pos[n]], c["Q"][:, pos[n]], 0, n == c["root"]) for n in nodes]
    ei = [[pos[tuple(e)[0]] for e in edges], [pos[tuple(e)[1]] for e in edges]]
    xe = g[UC1_COLS].to_numpy(float).copy(); xe[:, 3] = slog(xe[:, 3])
    m = len(edges)
    return finish(xn, [0] * len(nodes), ei, [0] * m, [0] * m, pad(xe), g["label"].to_numpy(float))


def graph_uc2(g, C, V, Vs, Pc, head, K):
    """customers 0..n-1, feeder nodes n..n+K-1."""
    g = g.sort_values(["i", "f"]); n = int(g.i.max()) + 1
    Pinj, Hinj = -np.asarray(Pc, float), -np.asarray(head, float)
    xn = [node_row(V[:, i], Vs[:, 0], Pinj[:, i], None) for i in range(n)] + [node_row(None, None, Hinj[:, f], None) for f in range(K)]
    a1 = g.i.to_numpy(int); b1 = n + g.f.to_numpy(int)
    a2, b2, xe2 = context_edges(C)
    ei = np.concatenate([np.stack([a1, b1]), np.stack([a2, b2])], 1)
    et = np.concatenate([np.full(len(a1), 1), np.full(len(a2), 2)])
    tk = np.concatenate([np.full(len(a1), 1), np.full(len(a2), -1)])
    xe = np.concatenate([pad(np.nan_to_num(g[UC2_COLS].to_numpy(float))), pad(xe2)])
    y = np.concatenate([g.label.to_numpy(float), np.zeros(len(a2))])
    return finish(xn, [1] * n + [2] * K, ei, et, tk, xe, y)


def graph_uc3(entry):
    """customers 0..n-1, phase nodes n..n+2."""
    g = entry["X"].sort_values(["i", "ph"]); n = int(g.i.max()) + 1
    xn = list(entry["xn_cust"]) + list(entry["xn_phase"])
    a1 = g.i.to_numpy(int); b1 = n + g.ph.to_numpy(int)
    a2, b2, xe2 = context_edges(entry["Cc"])
    ei = np.concatenate([np.stack([a1, b1]), np.stack([a2, b2])], 1)
    et = np.concatenate([np.full(len(a1), 3), np.full(len(a2), 2)])
    tk = np.concatenate([np.full(len(a1), 2), np.full(len(a2), -1)])
    xe = np.concatenate([pad(np.nan_to_num(g[UC3_COLS].to_numpy(float))), pad(xe2)])
    y = np.concatenate([g.label.to_numpy(float), np.zeros(len(a2))])
    return finish(xn, [1] * n + [3] * 3, ei, et, tk, xe, y)


def graph_uc4(entry):
    m, f = len(entry["cand"]), len(entry["fixed_ends"])
    ends = list(entry["cand_ends"]) + list(entry["fixed_ends"])
    ei = np.array([[a for a, _ in ends], [b for _, b in ends]], int)
    xe = entry["xe"].copy(); xe[:, 3] = slog(xe[:, 3])
    xe = np.concatenate([pad(xe), pad(entry["fixed_xe"])])
    return finish(entry["xn"], [4] * len(entry["nodes"]), ei, [0] * m + [4] * f, [3] * m + [-1] * f, xe,
                  np.concatenate([entry["y"], np.zeros(f)]))


def graph_fw1(entry):
    m = len(entry["ends"])
    ei = np.array([[a for a, _ in entry["ends"]], [b for _, b in entry["ends"]]], int)
    xe = np.asarray(entry["xe"], float).copy(); xe[:, 3] = slog(xe[:, 3])
    return finish(entry["xn"], [5] * len(entry["xn"]), ei, [0] * m, [4] * m, pad(xe), np.asarray(entry["y"], float))


# ----------------------------------------------------------------------------- model
def build_model(n_in):
    import torch
    import torch.nn as nn

    def mlp(i, o):
        return nn.Sequential(nn.Linear(i, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, o))

    class MultiTaskGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.n0 = mlp(n_in, HIDDEN)
            self.enc = nn.ModuleList([mlp(NE, HIDDEN) for _ in range(N_EDGE_TYPES)])
            self.msg = nn.ModuleList([mlp(3 * HIDDEN, HIDDEN) for _ in range(LAYERS)])
            self.upd = nn.ModuleList([mlp(3 * HIDDEN, HIDDEN) for _ in range(LAYERS)])
            self.head = nn.ModuleList([nn.Sequential(nn.Linear(3 * HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(0.1),
                                                     nn.Linear(HIDDEN, 1)) for _ in range(N_TASKS)])

        def forward(self, xn, xe, ei, et, tk):
            h = self.n0(xn)
            e = sum(self.enc[t](xe) * (et == t).float().unsqueeze(1) for t in range(N_EDGE_TYPES))
            a, b = ei[0], ei[1]
            src = torch.cat([a, b]); dst = torch.cat([b, a])
            deg = torch.zeros(h.shape[0]).index_add_(0, dst, torch.ones(dst.shape[0])).clamp(min=1).unsqueeze(1)
            for msg, upd in zip(self.msg, self.upd):
                m = msg(torch.cat([h[dst], h[src], torch.cat([e, e])], 1))
                h = h + torch.zeros_like(h).index_add_(0, dst, m) / deg
                e = e + upd(torch.cat([h[a] + h[b], (h[a] - h[b]).abs(), e], 1))
            z = torch.cat([e, h[a] + h[b], (h[a] - h[b]).abs()], 1)
            H = torch.cat([hd(z) for hd in self.head], 1)                      # (E, N_TASKS)
            return H.gather(1, tk.clamp(min=0).unsqueeze(1)).squeeze(1)        # the head of each edge's task

    return MultiTaskGNN()


def train_predict(train_graphs, test_graphs, seed, val_graphs=None):
    """Returns (p for test_graphs, last training loss, epoch of the kept model)."""
    import copy
    import torch
    torch.manual_seed(seed); torch.set_num_threads(THREADS)
    XN = np.concatenate([g["xn"] for g in train_graphs]); mn, sn = XN.mean(0), XN.std(0) + 1e-9
    stats = {}
    for t in range(N_EDGE_TYPES):
        rows = [g["xe"][g["et"] == t] for g in train_graphs]
        A = np.concatenate(rows) if sum(len(r) for r in rows) else np.zeros((1, NE))
        stats[t] = (A.mean(0), A.std(0) + 1e-9)

    def T(g):
        xe = g["xe"].copy()
        for t in range(N_EDGE_TYPES):
            m = g["et"] == t
            xe[m] = (xe[m] - stats[t][0]) / stats[t][1]
        return (torch.tensor((g["xn"] - mn) / sn, dtype=torch.float32), torch.tensor(xe, dtype=torch.float32),
                torch.tensor(g["ei"], dtype=torch.long), torch.tensor(g["et"], dtype=torch.long),
                torch.tensor(g["tk"], dtype=torch.long), torch.tensor(g["y"], dtype=torch.float32))

    tr = [T(g) for g in train_graphs]
    va = [T(g) for g in val_graphs] if val_graphs else []

    def merge(items):
        out, off = [[], [], [], [], [], []], 0
        for xn, xe, ei, et, tk, y in items:
            for k, v in enumerate((xn, xe, ei + off, et, tk, y)):
                out[k].append(v)
            off += xn.shape[0]
        return torch.cat(out[0]), torch.cat(out[1]), torch.cat(out[2], 1), torch.cat(out[3]), torch.cat(out[4]), torch.cat(out[5])

    model = build_model(XN.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    rng = np.random.default_rng(seed); last = float("nan")

    def val_loss():
        """mean over the tasks present of the mean binary cross-entropy on the validation graphs"""
        model.eval()
        tot, cnt = np.zeros(N_TASKS), np.zeros(N_TASKS)
        with torch.no_grad():
            for xn, xe, ei, et, tk, y in va:
                out = model(xn, xe, ei, et, tk)
                for t in range(N_TASKS):
                    m = tk == t
                    if bool(m.any()):
                        tot[t] += float(bce(out[m], y[m], reduction="sum")); cnt[t] += int(m.sum())
        model.train()
        ok = cnt > 0
        return float((tot[ok] / cnt[ok]).mean()) if ok.any() else float("inf")

    best, best_state, best_ep, bad = float("inf"), None, EPOCHS, 0
    for ep in range(EPOCHS):
        model.train()
        order = rng.permutation(len(tr))
        for s0 in range(0, len(order), BATCH):
            xn, xe, ei, et, tk, y = merge([tr[k] for k in order[s0:s0 + BATCH]])
            out = model(xn, xe, ei, et, tk)
            losses = [bce(out[tk == t], y[tk == t]) for t in range(N_TASKS) if bool((tk == t).any())]
            loss = sum(losses) / len(losses)
            opt.zero_grad(); loss.backward(); opt.step(); last = loss.item()
        if va and (ep + 1) % EVAL_EVERY == 0:
            vl = val_loss()
            if vl < best - 1e-6:
                best, best_state, best_ep, bad = vl, copy.deepcopy(model.state_dict()), ep + 1, 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    res = []
    with torch.no_grad():
        for g in test_graphs:
            res.append(torch.sigmoid(model(*T(g)[:5])).numpy())
    return res, last, best_ep


# ----------------------------------------------------------------------------- smoke test
def _synthetic():
    import networkx as nx
    import pandas as pd
    rng = np.random.default_rng(0)
    G = {}
    for k in range(8):                                               # UC1-like
        n = int(rng.integers(12, 25)); tree = nx.random_labeled_tree(n, seed=int(rng.integers(1e9)))
        true = [frozenset(e) for e in tree.edges()]; dec = []
        while len(dec) < n // 2:
            a, b = (int(x) for x in rng.choice(n, 2, replace=False))
            if frozenset((a, b)) not in true and frozenset((a, b)) not in dec:
                dec.append(frozenset((a, b)))
        edges = true + dec; y = np.array([1.0] * len(true) + [0.0] * len(dec))
        c = dict(nodes=list(range(n)), root=0, V=1 + rng.normal(0, .01, (200, n)), P=rng.normal(0, 1, (200, n)), Q=rng.normal(0, 1, (200, n)))
        g = pd.DataFrame(dict(edge=edges, label=y, **{col: rng.normal(0, 1, len(edges)) + 1.2 * y for col in UC1_COLS}))
        G[("uc1", f"s{k}")] = graph_uc1(c, g)
    for k in range(8):                                               # UC2-like
        n, K, T = 20, 3, 200
        truth = rng.integers(0, K, n); Z = rng.normal(size=(T, K)); V = 1 + 0.01 * (Z[:, truth] + rng.normal(0, 1, (T, n)))
        C = np.corrcoef(V.T); np.fill_diagonal(C, np.nan)
        g = pd.DataFrame([dict(i=i, f=f, label=int(truth[i] == f), **{col: rng.normal() + 1.2 * (truth[i] == f) for col in UC2_COLS})
                          for i in range(n) for f in range(K)])
        Pc = np.abs(rng.normal(1, .3, (T, n))); head = np.stack([Pc[:, truth == f].sum(1) for f in range(K)], 1)
        G[("uc2", f"s{k}")] = graph_uc2(g, C, V, V[:, :1], Pc, head, K)
    for k in range(8):                                               # UC3-like
        n = 18; truth = rng.integers(0, 3, n); Z = rng.normal(size=(200, 3)); V = 1 + 0.01 * (Z[:, truth] + rng.normal(0, 1, (200, n)))
        C = np.corrcoef(V.T); np.fill_diagonal(C, np.nan)
        X = pd.DataFrame([dict(i=i, ph=ph, label=int(truth[i] == ph), **{col: rng.normal() + 1.2 * (truth[i] == ph) for col in UC3_COLS})
                          for i in range(n) for ph in range(3)])
        G[("uc3", f"s{k}")] = graph_uc3(dict(X=X, Cc=C, xn_cust=[node_row(V[:, i], Z[:, 0]) for i in range(n)],
                                             xn_phase=[node_row(Z[:, p]) for p in range(3)]))
    for k in range(8):                                               # UC4-like
        n = 30; tree = nx.random_labeled_tree(n, seed=int(rng.integers(1e9))); te = list(tree.edges())
        cand_ends = te[:8] + [tuple(int(x) for x in rng.choice(n, 2, replace=False)) for _ in range(4)]
        y = np.array([1.0] * 8 + [0.0] * 4)
        G[("uc4", f"s{k}")] = graph_uc4(dict(nodes=list(range(n)), xn=np.array([node_row(1 + rng.normal(0, .01, 100)) for _ in range(n)]),
                                             cand=list(range(12)), cand_ends=cand_ends, xe=rng.normal(0, 1, (12, 6)) + 1.2 * y[:, None],
                                             y=y, fixed_ends=te[8:], fixed_xe=rng.normal(0, 1, (len(te) - 8, 2))))
    for k in range(8):                                               # FW1-like (meshed, every branch a candidate)
        n = 25; g = nx.connected_watts_strogatz_graph(n, 4, 0.3, seed=int(rng.integers(1e9))); ends = list(g.edges())
        y = (rng.random(len(ends)) > 0.1).astype(float)
        G[("fw1", f"s{k}")] = graph_fw1(dict(ends=ends, xn=np.array([node_row(1 + rng.normal(0, .01, 100)) for _ in range(n)]),
                                             xe=rng.normal(0, 1, (len(ends), 7)) + 1.2 * y[:, None], y=y))
    return G


def smoke():
    global EPOCHS
    EPOCHS = min(EPOCHS, 30)
    G = _synthetic()
    tr = [G[k] for k in G if int(k[1][1:]) < 5]; tek = [k for k in G if int(k[1][1:]) >= 6]
    va = [G[k] for k in G if int(k[1][1:]) == 5]            # validation graphs: exercises the early-stopping path
    t = time.time()
    P, last, ep = train_predict(tr, [G[k] for k in tek], 0, val_graphs=va)
    for task in ("uc1", "uc2", "uc3", "uc4", "fw1"):
        acc = np.mean(np.concatenate([((p > .5) == (G[k]["y"] > .5))[G[k]["tk"] >= 0] for p, k in zip(P, tek) if k[0] == task]))
        print(f"{task} test accuracy {acc:.3f}")
    import torch
    print(f"smoke test OK  torch {torch.__version__}  last loss {last:.3f}  kept epoch {ep}  ({time.time() - t:.1f} s)  expected: all five clearly above 0.6")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "smoke":
    smoke(); sys.exit(0)

# ----------------------------------------------------------------------------- real data
import os as _os, sys as _sys  # noqa: E402
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
_ARGS = _sys.argv[1:3]
_sys.argv = _sys.argv[:2]
import glob  # noqa: E402
import pickle  # noqa: E402
import pandas as pd  # noqa: E402
from paths import SB_WORK, WORK  # noqa: E402

QS = ("_quick" if QUICK else "") + ("_es" if EARLY else "")
SUFM = "_month" if os.environ.get("MONTH") == "1" else ""
MT_DIR = os.environ.get("MT_DIR", f"{SB_WORK}/multitask_{TAG}{QS}")
MV_WORK = os.environ.get("MV_WORK", os.path.join(os.path.dirname(WORK.rstrip("/\\")), "mv_doc80", "simbench"))
FW_DIR = os.environ.get("FW_DIR", os.path.join(os.path.dirname(WORK.rstrip("/\\")), "far_west_doc80", "far_west"))
CACHE = {"uc2": f"{SB_WORK}/uc2_cache{SUFM}.pkl", "uc3": f"{SB_WORK}/uc3_cache{SUFM}.pkl", "uc4": f"{MV_WORK}/uc4_cache{SUFM}.pkl",
         "fw1": f"{FW_DIR}/fw_cache{SUFM}.pkl"}
LV_FEEDERS = ["1-LV-rural1--0-sw", "1-LV-semiurb4--0-sw", "1-LV-urban6--0-sw",
              "1-LV-rural2--0-sw", "1-LV-rural3--0-sw", "1-LV-semiurb5--0-sw"]       # = topology.data.SIMBENCH_FEEDERS


def correct_uc2(Pc, head, lab, K, free, max_moves=200):
    """Power-balance refinement of the original UC2 method (copied from exp_final_feeder.py)."""
    lab = lab.copy()
    R = head - np.stack([Pc[:, lab == f].sum(1) for f in range(K)], 1)
    for _ in range(max_moves):
        best, bi, bf = 0.0, None, None
        for i in np.where(free)[0]:
            a = lab[i]; p = Pc[:, i]; base = (R[:, a] ** 2).sum()
            for f in range(K):
                if f == a:
                    continue
                g = base + (R[:, f] ** 2).sum() - ((R[:, a] + p) ** 2).sum() - ((R[:, f] - p) ** 2).sum()
                if g > best:
                    best, bi, bf = g, i, f
        if bi is None:
            break
        R[:, lab[bi]] += Pc[:, bi]; R[:, bf] -= Pc[:, bi]; lab[bi] = bf
    return lab


def physics_resid_uc3(c, Zc, lab):
    """Copied from exp_final_phase.py."""
    I = -np.conj(c["S"]) * PH[lab][None, :]
    out = np.zeros((len(lab), 3)); own = np.diag(Zc)
    for ph in range(3):
        w = 1 + (lab == ph)
        W = (I * w) @ Zc.T
        Iown = -np.conj(c["S"]) * PH[ph]
        W += own * (2 * Iown - w * I)
        pred = c["Vs"][:, [ph]] - (W * np.conj(PH[ph])).real
        r = c["Vc"] - pred
        out[:, ph] = np.sqrt(((r - r.mean(0)) ** 2).mean(0))
    return out


def refine_uc3(c, Zc, lab, free, margin=0.05, rounds=6):
    lab = lab.copy()
    for _ in range(rounds):
        R = physics_resid_uc3(c, Zc, lab)
        cur = R[np.arange(len(lab)), lab]
        move = free & (cur > (1 + margin) * R.min(1))
        if not move.any():
            break
        lab[move] = R.argmin(1)[move]
    return lab


def load_all():
    """All graphs of the selected use cases; meta[k] = (task, case, fold, extra)."""
    G, meta = {}, {}
    if "uc1" in TASKS:
        import exp_final_lv_ext as F
        from exp_final_lv_ext import L, LF, METERS
        C = pickle.load(open(f"{SB_WORK}/lv_ctx_{METERS}_tdm{L.SUFM}.pkl", "rb"))
        X, _ = LF.add_features(METERS); X = X.reset_index(drop=True)
        for cs, g in X.groupby("case", sort=False):
            G[("uc1", cs)] = graph_uc1(C[cs], g)
            meta[("uc1", cs)] = dict(fold=LV_FEEDERS.index(g.feeder.iloc[0]), feeder=g.feeder.iloc[0], edges=list(g.edge))
        del C
    for task in ("uc2", "uc3", "uc4", "fw1"):
        if task in TASKS and not os.path.exists(CACHE[task]):
            sys.exit(f"missing {CACHE[task]} - see the head of this file for the step that writes it")
    if "uc2" in TASKS:
        D = pickle.load(open(CACHE["uc2"], "rb"))
        for cs, g in D["X"].groupby("case", sort=False):
            truth, doc, Pc, head, K = D["cases"][cs]; V, Vs = D["VV"][cs]
            G[("uc2", cs)] = graph_uc2(g, D["Cs"][cs], V, Vs, Pc, head, K)
            meta[("uc2", cs)] = dict(fold=LV_FEEDERS.index(cs.split("#")[0]), feeder=cs.split("#")[0], K=K)
    if "uc3" in TASKS:
        D = pickle.load(open(CACHE["uc3"], "rb"))
        for cs, entry in D.items():
            G[("uc3", cs)] = graph_uc3(entry)
            meta[("uc3", cs)] = dict(fold=LV_FEEDERS.index(cs.split("#")[0]), feeder=cs.split("#")[0])
    if "uc4" in TASKS:
        D = pickle.load(open(CACHE["uc4"], "rb"))
        for cs, entry in D.items():
            G[("uc4", cs)] = graph_uc4(entry)
            meta[("uc4", cs)] = dict(fold=int(entry["cfg"].split("#")[1]) % 4, feeder=entry["net"], cand=entry["cand"])
    if "fw1" in TASKS:
        D = pickle.load(open(CACHE["fw1"], "rb"))
        for cs, entry in D.items():
            G[("fw1", cs)] = graph_fw1(entry)
            meta[("fw1", cs)] = dict(fold=int(entry["fold"]), feeder="far_west", n=int(entry["n"]))
    return G, meta


def probs():
    path = f"{MT_DIR}/probs.pkl"
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    os.makedirs(MT_DIR, exist_ok=True)
    G, meta = load_all()
    log = open(f"{MT_DIR}/train_log.txt", "a"); t0 = time.time()
    counts = {t: sum(1 for k in G if k[0] == t) for t in TASKS}
    log.write(f"start TASKS={TASKS} graphs={counts} EPOCHS={EPOCHS} SEEDS={SEEDS} BATCH={BATCH} THREADS={THREADS}\n"); log.flush()
    P = {}
    for r in range(6):
        te = [k for k in G if meta[k]["fold"] == r]
        if not te:
            continue
        v = (r + 1) % 6 if EARLY else None                    # validation fold, never the test fold
        tr = [G[k] for k in G if meta[k]["fold"] not in (r, v)]
        va = [G[k] for k in G if meta[k]["fold"] == v] if EARLY else None
        acc = {k: np.zeros(len(G[k]["y"])) for k in te}
        for s in range(SEEDS):
            out, last, ep = train_predict(tr, [G[k] for k in te], s, val_graphs=va)
            for k, q in zip(te, out):
                acc[k] += q / SEEDS
            log.write(f"{time.time() - t0:7.0f} s  round {r}  seed {s}  test graphs {len(te)}  last loss {last:.3f}  kept epoch {ep}\n"); log.flush()
        P.update(acc)
    out = dict(P=P, meta=meta, tk={k: G[k]["tk"] for k in G})
    pickle.dump(out, open(path, "wb"))
    return out


def run_feeder(i):
    """Train (first call) and decode UC1-3 of LV feeder i."""
    code = LV_FEEDERS[i]
    R = probs(); P, meta, TK = R["P"], R["meta"], R["tk"]
    if "uc1" in TASKS:
        import exp_final_lv_ext as F
        from exp_final_lv_ext import L, METERS
        C = pickle.load(open(f"{SB_WORK}/lv_ctx_{METERS}_tdm{L.SUFM}.pkl", "rb"))
        rows, DEC = [], {}
        for (task, cs), m in meta.items():
            if task == "uc1" and m["feeder"] == code:
                c = C[cs]; edges = m["edges"]; p = P[(task, cs)]
                Gd = L.decode(c["nodes"], c["fixed"], edges, p)
                Gr = F.refine(Gd, set(edges), c, p=dict(zip(edges, p)))
                rows.append(dict(case=cs, uc1_steps_1_3=F.share(Gd, c["tg"]), uc1=F.share(Gr, c["tg"])))
                te = {frozenset(e) for e in c["tg"].edges()}; de = {frozenset(e) for e in c["doc"].edges()}
                e13 = {frozenset(e) for e in Gd.edges()}; er = {frozenset(e) for e in Gr.edges()}
                DEC[cs] = dict(t=np.array([int(e in te) for e in edges]), d=np.array([int(e in de) for e in edges]),
                               s13=np.array([int(e in e13) for e in edges]), s=np.array([int(e in er) for e in edges]), p=np.asarray(p))
        pd.DataFrame(rows).to_csv(f"{MT_DIR}/res_uc1_{i}.csv", index=False)
        pickle.dump(DEC, open(f"{MT_DIR}/dec_uc1_{i}.pkl", "wb"))
    if "uc2" in TASKS:
        D = pickle.load(open(CACHE["uc2"], "rb")); rows, DEC = [], {}
        for (task, cs), m in meta.items():
            if task == "uc2" and m["feeder"] == code:
                truth, doc, Pc, head, K = D["cases"][cs]
                p = P[(task, cs)][TK[(task, cs)] == 1]
                g = D["X"][D["X"].case == cs].sort_values(["i", "f"])
                M = np.zeros((int(g.i.max()) + 1, K)); M[g.i.values, g.f.values] = p
                dec = M.argmax(1)
                comb = correct_uc2(np.asarray(Pc, float), np.asarray(head, float), dec, K, np.ones(len(dec), bool))
                rows.append(dict(case=cs, uc2_steps_1_3=(dec == truth).mean(), uc2=(comb == truth).mean()))
                DEC[cs] = dict(t=np.asarray(truth), d=np.asarray(doc), s13=dec, s=np.asarray(comb), P=M)
        pd.DataFrame(rows).to_csv(f"{MT_DIR}/res_uc2_{i}.csv", index=False)
        pickle.dump(DEC, open(f"{MT_DIR}/dec_uc2_{i}.pkl", "wb"))
    if "uc3" in TASKS:
        D = pickle.load(open(CACHE["uc3"], "rb")); rows, DEC = [], {}
        for (task, cs), m in meta.items():
            if task == "uc3" and m["feeder"] == code:
                e = D[cs]; g = e["X"].sort_values(["i", "ph"])
                p = P[(task, cs)][TK[(task, cs)] == 2]
                M = np.zeros((int(g.i.max()) + 1, 3)); M[g.i.values, g.ph.values] = p
                dec = M.argmax(1); truth = e["truth"]
                c = {k: (v.astype(complex) if k == "S" else (v.astype(float) if k in ("Vc", "Vs") else v)) for k, v in e["c"].items()}
                comb = refine_uc3(c, e["Zc"].astype(complex), dec, M.max(1) < 0.95)
                rows.append(dict(case=cs, uc3_steps_1_3=(dec == truth).mean(), uc3=(comb == truth).mean()))
                DEC[cs] = dict(t=np.asarray(truth), d=np.asarray(e["doc"]), s13=dec, s=np.asarray(comb), P=M)
        pd.DataFrame(rows).to_csv(f"{MT_DIR}/res_uc3_{i}.csv", index=False)
        pickle.dump(DEC, open(f"{MT_DIR}/dec_uc3_{i}.pkl", "wb"))
    print(code, "done", flush=True)


def run_uc4(net_index):
    """Decode UC4 of one MV network with the original MV pipeline. Must run in the env of mv_doc80 (MVSET=85)."""
    R = pickle.load(open(f"{MT_DIR}/probs.pkl", "rb")); P, meta = R["P"], R["meta"]
    import exp_final_mv as FMV
    import exp_mv as Mv
    infos = {c: Mv.net_info(c) for c in Mv.MV_NETS}
    code = Mv.MV_NETS[net_index]; info = infos[code]
    _, ctx, _ = FMV.data()
    rows, DEC = [], {}
    for (task, cs), m in meta.items():
        if task != "uc4" or m["feeder"] != code:
            continue
        c_ = int(cs.split("#")[1]); cx = ctx[cs]
        nodes, Vn, Pm, Qm = FMV.meas(code, info, c_)
        nodes, Vm, _, Pm, Qm = Mv.augment(info, nodes, Vn.values, None, Pm, Qm)
        cand = m["cand"]; p = P[(task, cs)][: len(cand)]
        dec = Mv.decode(info, nodes, p, cand)
        comb = FMV.gated_exchange(nodes, info, dec, Pm, Qm, Vm, p, cand)
        r = dict(case=cs)
        for name, s in (("uc4_steps_1_3", dec), ("uc4", comb)):
            mt = FMV.metrics(s, cx["truth"], cx["doc"])
            r[name] = mt["acc"]; r[name + "_open_found"] = mt["open_found"]; r[name + "_false_open"] = mt["false_open"]
        rows.append(r)
        t, d = np.asarray(cx["truth"]), np.asarray(cx["doc"])
        DEC[cs] = dict(t=t[cand], d=d[cand], s13=np.asarray(dec)[cand], s=np.asarray(comb)[cand], p=np.asarray(p))
    os.makedirs(MT_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{MT_DIR}/res_uc4_{net_index}.csv", index=False)
    pickle.dump(DEC, open(f"{MT_DIR}/dec_uc4_{net_index}.pkl", "wb"))
    print(code, "uc4 done", flush=True)


def run_fw(part):
    """Decode FW1 (every 8th case, from `part`) with the original Far West pipeline. Env of far_west_doc80."""
    from paths import FW_CODE
    sys.path.insert(0, FW_CODE)
    R = pickle.load(open(f"{MT_DIR}/probs.pkl", "rb")); P, meta = R["P"], R["meta"]
    import exp_final_fw as EF
    import fw_ac as Fa
    import pipeline as PLf
    C = EF.load("uc1")
    rows, DEC = [], {}
    for (task, cs), m in sorted(meta.items(), key=lambda kv: str(kv[0])):
        if task != "fw1" or m["n"] % 8 != part:
            continue
        c = C[m["n"]]; p = P[(task, cs)]
        assert c["X"].case.iloc[0] == cs, (cs, c["X"].case.iloc[0])
        dec = PLf.decode(p)
        sub = slice(None, None, 3)
        comb = Fa.refine(dec, c["S"][sub], c["Vm"][sub], p=p, gate=EF.GATE, top=0)
        t = np.asarray(c["truth"])
        r = dict(case=cs)
        for name, st in (("fw1_steps_1_3", dec), ("fw1", comb)):
            st = np.asarray(st)
            r[name] = (st == t).mean(); r[name + "_out_found"] = int(((st == 0) & (t == 0)).sum())
            r[name + "_out_total"] = int((t == 0).sum()); r[name + "_false_out"] = int(((st == 0) & (t == 1)).sum())
        rows.append(r)
        DEC[cs] = dict(t=t, d=np.asarray(c["doc"]), s13=np.asarray(dec), s=np.asarray(comb), p=np.asarray(p))
    os.makedirs(MT_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{MT_DIR}/res_fw1_{part}.csv", index=False)
    pickle.dump(DEC, open(f"{MT_DIR}/dec_fw1_{part}.pkl", "wb"))
    print("far west part", part, "done", flush=True)


def summary():
    pd.set_option("display.width", 200)

    def pair(M, a, b):
        d = 100 * (M[a] - M[b]); n = int(d.notna().sum())
        return f"{a:>18s} - {b:<18s} {d.mean():+6.2f} ± {1.96 * d.std(ddof=1) / np.sqrt(n):.2f}   better {int((d > 1e-9).sum())}  worse {int((d < -1e-9).sum())}"

    rd = lambda pat: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(pat))]) if glob.glob(pat) else None
    runs = {}
    for d in sorted(glob.glob(f"{SB_WORK}/multitask_*")):
        name = os.path.basename(d)[len("multitask_"):]
        base, suf = name, ""
        for part in ("_es", "_quick"):                     # folder = multitask_<tasks>[_quick][_es]
            if base.endswith(part):
                base, suf = base[: -len(part)], part + suf
        if suf == QS:
            runs[base] = d
    for task in ("uc1", "uc2", "uc3", "uc4", "fw1"):
        mine = {}
        for t, d in runs.items():
            x = rd(f"{d}/res_{task}_*.csv")
            if x is not None:
                mine[t] = x[["case", f"{task}_steps_1_3", task]].rename(columns={task: f"{task}_{t}", f"{task}_steps_1_3": f"{task}_steps_1_3_{t}"})
        if not mine:
            continue
        if task == "uc1":
            import exp_final_lv_ext as F
            base = rd(f"{F.OUT}/res_*.csv")[["case", "combined"]]
        elif task == "uc2":
            base = pd.read_csv(f"{SB_WORK}/final_feeder_ext{SUFM}.csv")[["case", "combined"]]
        elif task == "uc3":
            base = pd.read_csv(f"{SB_WORK}/final_phase_ext{SUFM}.csv")[["case", "combined"]]
        elif task == "fw1":
            import json
            rows = []
            for f in sorted(glob.glob(f"{FW_DIR}/final_fw{SUFM}/uc1_*.json")):
                r = json.load(open(f)); rows.append(dict(case=r["case"], combined=float(np.mean(np.array(r["combined"]) == np.array(r["truth"])))))
            base = pd.DataFrame(rows) if rows else None
            if base is None:
                print("FW1 baseline missing"); continue
        else:
            b = rd(f"{MV_WORK}/final_mv85{SUFM}/res_*.csv")
            base = b[b.method == "combined"][["case", "acc"]].rename(columns={"acc": "combined"}) if b is not None else None
            if base is None:
                print("UC4 baseline missing"); continue
        M = base
        for x in mine.values():
            M = M.merge(x, on="case")
        print(f"\n===== {task.upper()}  ({len(M)} cases, percent correct; UC4: share of ring lines in the right state) =====")
        print((100 * M.drop(columns="case").mean()).round(2).to_string())
        print("paired differences (95% CI treats cases as independent):")
        for t in mine:
            print(pair(M, f"{task}_{t}", "combined"))
        if task in mine:
            for t in mine:
                if t != task:
                    print(pair(M, f"{task}_{t}", f"{task}_{task}"), "   <- multi-task vs single-task, same code")


if __name__ == "__main__":
    if _ARGS[0] == "summary":
        summary()
    elif _ARGS[0] == "uc4dec":
        run_uc4(int(_ARGS[1]))
    elif _ARGS[0] == "fwdec":
        run_fw(int(_ARGS[1]))
    else:
        run_feeder(int(_ARGS[0]))
