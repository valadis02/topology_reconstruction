"""Extra classifiers for the combination (Liu's own random forest never changes).

xgb_tuned : XGBoost, hyper-parameters tuned with Optuna (TPE, NTRIALS trials) by grouped inner CV on the
            training fold only (nested CV), objective = inner log loss.
xgb_tp    : XGBoost aimed at true positives (finding the open / out-of-service branches, label 0):
            class weight scale_pos_weight is tuned too (<1 up-weights the open class) and the objective is
            the inner average precision of the open class.
gnn       : line-graph neural network (rows sharing a bus / customer / feeder exchange messages) with bus-level
            inputs; the experiment scripts set META (graph and bus inputs) as well as GROUPS.
tabfm     : Google TabFM v1.0.0 zero-shot, bfloat16 on CPU, TABFM_NEST ensemble members (default 4),
            at most TABFM_MAXN context rows (stratified subsample).
The experiment scripts set GROUPS (a Series indexed like their feature table) before fitting."""
import os

import numpy as np

GROUPS = None
NTRIALS = int(os.environ.get("NTRIALS", "30"))
SEED = 42


def _inner(X, y):
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    g = None if GROUPS is None else GROUPS.loc[X.index].values
    if g is not None and len(np.unique(g)) >= 3:
        return list(GroupKFold(min(4, len(np.unique(g)))).split(X, y, g))
    return list(StratifiedKFold(4, shuffle=True, random_state=SEED).split(X, y))


class TunedXGB:
    def __init__(self, tp=False):
        self.tp = tp

    @staticmethod
    def _make(prm):
        import xgboost as xgb
        return xgb.XGBClassifier(**prm, tree_method="hist", random_state=SEED, n_jobs=1, eval_metric="logloss")

    def _space(self, t):
        prm = dict(n_estimators=t.suggest_int("n_estimators", 100, 800, step=50),
                   learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                   max_depth=t.suggest_int("max_depth", 2, 10),
                   min_child_weight=t.suggest_float("min_child_weight", 1, 20, log=True),
                   subsample=t.suggest_float("subsample", 0.5, 1.0),
                   colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                   reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10, log=True))
        if self.tp:
            prm["scale_pos_weight"] = t.suggest_float("scale_pos_weight", 0.02, 1.0, log=True)
        return prm

    def fit(self, X, y):
        import optuna
        from sklearn.metrics import average_precision_score, log_loss
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        Xv = np.asarray(X, float); y = np.asarray(y).astype(int); inner = _inner(X, y)

        def obj(t):
            prm = self._space(t); sc = []
            for tr, te in inner:
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                    continue
                p = self._make(prm).fit(Xv[tr], y[tr]).predict_proba(Xv[te])[:, 1]
                sc.append(-average_precision_score(y[te] == 0, 1 - p) if self.tp else log_loss(y[te], p, labels=[0, 1]))
            return float(np.mean(sc)) if sc else 0.0

        st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st.optimize(obj, n_trials=NTRIALS)
        self.best_params_ = st.best_params
        self.m = self._make(st.best_params).fit(Xv, y); self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, float))


class TabFMZeroShot:
    def __init__(self):
        self.n = int(os.environ.get("TABFM_NEST", "4"))

    def fit(self, X, y):
        import torch
        import tabfm_lowmem
        from tabfm import TabFMClassifier
        # run_all.py sets OMP_NUM_THREADS=1 for its parallel steps; TabFM is trained in a single step, so let
        # torch use every core unless TABFM_THREADS says otherwise
        torch.set_num_threads(int(os.environ.get("TABFM_THREADS", "0")) or os.cpu_count() or 1)
        X = np.asarray(X, float); y = np.asarray(y).astype(int)
        maxn = int(os.environ.get("TABFM_MAXN", "10000"))
        if len(y) > maxn:
            rng = np.random.default_rng(SEED); keep = []
            for c in np.unique(y):
                ix = np.where(y == c)[0]
                keep.append(rng.choice(ix, max(1, round(maxn * len(ix) / len(y))), replace=False))
            keep = np.sort(np.concatenate(keep)); X, y = X[keep], y[keep]
        print(f"  [tabfm] context {len(y)} rows x {X.shape[1]} features, {self.n} ensemble members, "
              f"{torch.get_num_threads()} threads", flush=True)
        self.m = TabFMClassifier(model=tabfm_lowmem.load_cached(), n_estimators=self.n, random_state=SEED)
        self.m.fit(X, y); self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        import time
        X = np.asarray(X, float); t0 = time.time()
        print(f"  [tabfm] predicting {len(X)} rows", flush=True)
        out = self.m.predict_proba(X)
        print(f"  [tabfm] predicted {len(X)} rows in {time.time() - t0:.0f} s", flush=True)
        return out


def make(name):
    return {"xgb_tuned": lambda: TunedXGB(False), "xgb_tp": lambda: TunedXGB(True), "tabfm": TabFMZeroShot,
            "gnn": GNNClf}[name]()


NAMES = ("xgb_tuned", "xgb_tp", "tabfm", "gnn")


# ---------------------------------------------------------------- graph neural network (line graph)
META = None    # DataFrame indexed like the experiment's feature table: gid (graph = case), u, v (the two objects a
               # row connects; rows sharing u or v inside a gid are neighbours) and bus-level inputs bf_*


def bus_features(V, P, Q=None, root=None, ends=(), Va=None):
    """Bus-level inputs of a branch (a, b) from the measured series of its two ends, higher-voltage end first:
    mean-voltage rank of each end, their gap, voltage spread, mean P and Q, root flags, rank difference,
    and with Va the mean-angle rank of each end and their gap."""
    V = np.asarray(V, float); P = np.asarray(P, float); n = V.shape[1]
    mv = np.nanmean(V, 0); sv = np.nanstd(V, 0); mp = np.nanmean(P, 0)
    mq = np.zeros(n) if Q is None else np.nanmean(np.asarray(Q, float), 0)
    rk = mv.argsort().argsort() / max(n - 1, 1); s_mv = np.nanstd(mv) + 1e-9
    s_sv = np.nanmean(sv) + 1e-9; s_p = np.nanmean(np.abs(mp)) + 1e-9; s_q = np.nanmean(np.abs(mq)) + 1e-9
    if Va is not None:
        ma = np.nanmean(np.asarray(Va, float), 0); ra = ma.argsort().argsort() / max(n - 1, 1); s_a = np.nanstd(ma) + 1e-9
    out = []
    for a, b in ends:
        if mv[a] < mv[b]:
            a, b = b, a
        r = [rk[a], rk[b], (mv[a] - mv[b]) / s_mv, sv[a] / s_sv, sv[b] / s_sv, mp[a] / s_p, mp[b] / s_p,
             float(a == root), float(b == root), mq[a] / s_q, mq[b] / s_q, rk[a] - rk[b]]
        if Va is not None:
            r += [ra[a], ra[b], (ma[a] - ma[b]) / s_a]
        out.append(r)
    return np.nan_to_num(np.array(out, float))


class GNNClf:
    """Line-graph GNN: every row is a node; rows of the same graph that share an object (u or v) exchange
    messages (sum + mean aggregation, residual layers). Inputs = the experiment's features + META's bf_*.
    Ensemble of GNN_SEEDS seeds, GNN_EPOCHS epochs, GNN_H hidden units, GNN_L layers,
    dropout GNN_DROP (0.1), weight decay GNN_WD (1e-3); GNN_NOBF=1 leaves out the bus-level inputs."""

    def __init__(self):
        self.h = int(os.environ.get("GNN_H", "96")); self.L = int(os.environ.get("GNN_L", "4"))
        self.seeds = int(os.environ.get("GNN_SEEDS", "4")); self.epochs = int(os.environ.get("GNN_EPOCHS", "250"))
        self.drop = float(os.environ.get("GNN_DROP", "0.1")); self.wd = float(os.environ.get("GNN_WD", "1e-3"))
        self.nobf = os.environ.get("GNN_NOBF") == "1"

    def _data(self, X):
        bf = [] if self.nobf else [c for c in META.columns if c.startswith("bf_")]
        M = META.loc[X.index]
        A = np.nan_to_num(np.c_[np.asarray(X, float), M[bf].values.astype(float)])
        return A, M

    @staticmethod
    def _graphs(M):
        import torch
        out = []
        pos = np.arange(len(M))
        for _, ix in M.groupby("gid", sort=False).indices.items():
            ix = pos[ix]; keys = {}
            for j, (a, b) in enumerate(zip(M.u.values[ix], M.v.values[ix])):
                keys.setdefault(a, []).append(j); keys.setdefault(b, []).append(j)
            B = np.zeros((len(ix), len(keys)), np.float32)
            for col, js in enumerate(keys.values()):
                B[js, col] = 1
            A = (B @ B.T > 0).astype(np.float32); np.fill_diagonal(A, 0)
            deg = A.sum(1, keepdims=True)
            out.append((ix, torch.tensor(A / max(deg.mean(), 1)), torch.tensor(A / np.maximum(deg, 1))))
        return out

    def _net(self, d):
        import torch.nn as nn
        h, L, pd_ = self.h, self.L, self.drop

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.inp = nn.Linear(d, h)
                s.s = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
                s.ns = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
                s.nm = nn.ModuleList([nn.Linear(h, h) for _ in range(L)])
                s.drop = nn.Dropout(pd_)
                s.out = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

            def forward(s, x, As, Am):
                import torch
                z = torch.relu(s.inp(x))
                for a, b, c in zip(s.s, s.ns, s.nm):
                    z = z + s.drop(torch.relu(a(z) + b(As @ z) + c(Am @ z)))
                return s.out(z).squeeze(-1)
        return Net()

    def fit(self, X, y):
        import torch
        import time
        torch.set_num_threads(int(os.environ.get("GNN_THREADS", "1")))
        A, M = self._data(X); y = np.asarray(y, float); t0 = time.time()
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-9
        Z = torch.tensor((A - self.mu) / self.sd, dtype=torch.float32); Y = torch.tensor(y, dtype=torch.float32)
        G = self._graphs(M); self.models = []
        for seed in range(self.seeds):
            torch.manual_seed(seed)
            m = self._net(Z.shape[1]); opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=self.wd)
            for ep in range(self.epochs):
                m.train()
                for k in np.random.default_rng(1000 * seed + ep).permutation(len(G)):
                    ix, As, Am = G[k]
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(m(Z[ix], As, Am), Y[ix])
                    opt.zero_grad(); loss.backward(); opt.step()
            m.eval(); self.models.append(m)
            print(f"  [gnn] seed {seed + 1}/{self.seeds}: {len(y)} rows, {len(G)} graphs, {time.time() - t0:.0f} s", flush=True)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        import torch
        A, M = self._data(X)
        Z = torch.tensor((A - self.mu) / self.sd, dtype=torch.float32)
        p = np.zeros(len(A))
        with torch.no_grad():
            for ix, As, Am in self._graphs(M):
                for m in self.models:
                    p[ix] += torch.sigmoid(m(Z[ix], As, Am)).numpy() / len(self.models)
        return np.c_[1 - p, p]


