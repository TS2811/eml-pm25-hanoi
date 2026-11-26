"""Benchmark models. Every model is fitted on the training block only; hyperparameters and early
stopping use the validation block; the test block is touched once for the final forecast.

Each fit function returns {"val": ..., "test": ..., "info": {...}} with predictions in standardised
target units (the caller inverts the scaling).
"""
import copy
import time

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

from . import eml as emlmod

N_JOBS = 4


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------------------------------------------------------------- naive references
def fit_persistence(D, seed):
    return {"val": D["pers_val"], "test": D["pers_test"], "info": {"params": 0}}


def fit_seasonal(D, seed):
    return {"val": D["seas_val"], "test": D["seas_test"], "info": {"params": 0}}


# ---------------------------------------------------------------- linear
def fit_linear(D, seed):
    m = LinearRegression().fit(D["Xtr"], D["ytr"])
    return {"val": m.predict(D["Xva"]), "test": m.predict(D["Xte"]),
            "info": {"params": D["Xtr"].shape[1] + 1, "coef": m.coef_.tolist()}}


def fit_ridge(D, seed):
    best = None
    for a in np.logspace(-3, 4, 15):
        m = Ridge(alpha=a).fit(D["Xtr"], D["ytr"])
        s = _rmse(m.predict(D["Xva"]), D["yva"])
        if best is None or s < best[0]:
            best = (s, a, m)
    _, a, m = best
    return {"val": m.predict(D["Xva"]), "test": m.predict(D["Xte"]),
            "info": {"alpha": float(a), "params": D["Xtr"].shape[1] + 1, "coef": m.coef_.tolist()}}


# ---------------------------------------------------------------- tree ensembles
def fit_rf(D, seed):
    best = None
    for mf in (0.33, 1.0):
        for leaf in (5,):
            m = RandomForestRegressor(n_estimators=300, max_features=mf, min_samples_leaf=leaf,
                                      n_jobs=N_JOBS, random_state=seed).fit(D["Xtr"], D["ytr"])
            s = _rmse(m.predict(D["Xva"]), D["yva"])
            if best is None or s < best[0]:
                best = (s, {"max_features": mf, "min_samples_leaf": leaf}, m)
    _, hp, m = best
    return {"val": m.predict(D["Xva"]), "test": m.predict(D["Xte"]),
            "info": {**hp, "n_estimators": 300, "importance": m.feature_importances_.tolist()}}


def fit_xgb(D, seed):
    best = None
    for depth in (4, 6, 8):
        m = xgb.XGBRegressor(n_estimators=3000, max_depth=depth, learning_rate=0.03, subsample=0.8,
                             colsample_bytree=0.8, early_stopping_rounds=100, eval_metric="rmse",
                             random_state=seed, n_jobs=N_JOBS, verbosity=0)
        m.fit(D["Xtr"], D["ytr"], eval_set=[(D["Xva"], D["yva"])], verbose=False)
        s = _rmse(m.predict(D["Xva"]), D["yva"])
        if best is None or s < best[0]:
            best = (s, depth, m)
    _, depth, m = best
    return {"val": m.predict(D["Xva"]), "test": m.predict(D["Xte"]),
            "info": {"max_depth": depth, "n_trees": int(m.best_iteration) + 1,
                     "importance": m.feature_importances_.tolist()}}


def fit_lgbm(D, seed):
    best = None
    for leaves in (15, 31, 63):
        m = lgb.LGBMRegressor(n_estimators=3000, num_leaves=leaves, learning_rate=0.03, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                              n_jobs=N_JOBS, verbose=-1)
        m.fit(D["Xtr"], D["ytr"], eval_set=[(D["Xva"], D["yva"])],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
        s = _rmse(m.predict(D["Xva"]), D["yva"])
        if best is None or s < best[0]:
            best = (s, leaves, m)
    _, leaves, m = best
    return {"val": m.predict(D["Xva"]), "test": m.predict(D["Xte"]),
            "info": {"num_leaves": leaves, "n_trees": int(m.best_iteration_),
                     "importance": m.feature_importances_.tolist()}}


# ---------------------------------------------------------------- neural networks
def _train_torch(model, Xtr, ytr, Xva, yva, seed, lr=1e-3, batch=512, max_epochs=300, patience=20):
    Xt, yt = torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(ytr, dtype=torch.float32)
    Xv, yv = torch.as_tensor(Xva, dtype=torch.float32), torch.as_tensor(yva, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt, yt), batch_size=batch,
                                         shuffle=True, generator=gen)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best, state, wait, ep = float("inf"), copy.deepcopy(model.state_dict()), 0, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            F.mse_loss(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = F.mse_loss(model(Xv), yv).item()
        if v < best - 1e-6:
            best, state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    return {"epochs": ep, "val_mse": best}


def _predict(model, X):
    with torch.no_grad():
        return model(torch.as_tensor(X, dtype=torch.float32)).numpy().astype(np.float64)


def _n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


class MLP(nn.Module):
    def __init__(self, d, hidden=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp(D, seed):
    torch.manual_seed(seed)
    m = MLP(D["Xtr"].shape[1])
    info = _train_torch(m, D["Xtr"], D["ytr"], D["Xva"], D["yva"], seed)
    return {"val": _predict(m, D["Xva"]), "test": _predict(m, D["Xte"]),
            "info": {**info, "params": _n_params(m)}}


class LSTMNet(nn.Module):
    def __init__(self, n_vars, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_vars, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def fit_lstm(D, seed):
    torch.manual_seed(seed)
    m = LSTMNet(D["Str"].shape[2])
    info = _train_torch(m, D["Str"], D["ytr"], D["Sva"], D["yva"], seed, batch=512,
                        max_epochs=150, patience=15)
    return {"val": _predict(m, D["Sva"]), "test": _predict(m, D["Ste"]),
            "info": {**info, "params": _n_params(m), "seq_len": int(D["Str"].shape[1])}}


# ---------------------------------------------------------------- EML trees
def _eml_entry(m, D, info):
    return {"val": emlmod.predict(m, D["Xva"]), "test": emlmod.predict(m, D["Xte"]),
            "info": {**info, "params": _n_params(m)}}


def _positive_inputs(D):
    """Map every input affinely to [1, 2] using the training range, so ln() never sees a value <= 0
    at the leaves (the audit's remedy for the real-domain clamp)."""
    mn, mx = D["Xtr"].min(0), D["Xtr"].max(0)
    span = np.where(mx > mn, mx - mn, 1.0)
    f = lambda X: np.clip(1.0 + (X - mn) / span, 1.0, 2.0).astype(np.float32)  # noqa: E731
    return {**D, "Xtr": f(D["Xtr"]), "Xva": f(D["Xva"]), "Xte": f(D["Xte"])}


def make_eml(depth, hybrid, snap=False, positive=False):
    def fit(D, seed):
        if positive:
            D = _positive_inputs(D)
        m, info = emlmod.train_eml(D["Xtr"], D["ytr"], D["Xva"], D["yva"], seed=seed, depth=depth,
                                   hybrid=hybrid)
        info["weights"] = m.weights().detach().numpy().round(5).tolist()
        out = {"soft": _eml_entry(m, D, info)}
        if hybrid:
            with torch.no_grad():
                Xte = torch.as_tensor(D["Xte"], dtype=torch.float32)
                a = torch.sigmoid(m.blend)
                tree = (a * (m.scale * m.tree_output(Xte) + m.bias)).numpy()
                lin = ((1 - a) * m.linear(Xte).squeeze(-1)).numpy()
            out["soft"]["info"]["test_branch_std"] = {"eml": float(tree.std()), "linear": float(lin.std())}
            out["soft"]["info"]["test_branch_corr"] = float(np.corrcoef(tree, lin)[0, 1])
        if snap:
            s, sinfo = emlmod.harden_and_snap(m, D["Xtr"], D["ytr"], D["Xva"], D["yva"], seed=seed)
            sinfo["expression"] = s.expression(D["feature_names"])
            sinfo["scale"], sinfo["bias"] = float(s.scale.detach()), float(s.bias.detach())
            out["snapped"] = _eml_entry(s, D, sinfo)
        return out
    return fit


class LinearOnly(nn.Module):
    """Control: the linear branch of EML-hybrid alone, trained with the EML training loop."""

    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)


class HybridMLP(nn.Module):
    """Control: EML-hybrid with the EML tree replaced by a one-hidden-layer tanh MLP of similar size."""

    def __init__(self, d, hidden=14):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.linear = nn.Linear(d, 1)
        self.blend = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        a = torch.sigmoid(self.blend)
        return a * self.mlp(x).squeeze(-1) + (1 - a) * self.linear(x).squeeze(-1)


def make_control(factory):
    def fit(D, seed):
        m, info = emlmod.train_eml(D["Xtr"], D["ytr"], D["Xva"], D["yva"], seed=seed, make_model=factory)
        info.pop("val_curve", None)
        return {"val": emlmod.predict(m, D["Xva"]), "test": emlmod.predict(m, D["Xte"]),
                "info": {**info, "params": _n_params(m)}}
    return fit


REGISTRY = {
    "Persistence": fit_persistence,
    "Seasonal naive": fit_seasonal,
    "Linear": fit_linear,
    "Ridge": fit_ridge,
    "Random Forest": fit_rf,
    "XGBoost": fit_xgb,
    "LightGBM": fit_lgbm,
    "MLP": fit_mlp,
    "LSTM": fit_lstm,
    # EML entries return {"soft": ..., "snapped": ...}
    "EML-hybrid": make_eml(3, True),
    "EML-pure": make_eml(3, False, snap=True),
    "EML-pos": make_eml(3, False, snap=True, positive=True),
    # controls for the EML-hybrid attribution question
    "Linear (Adam)": make_control(LinearOnly),
    "MLP-hybrid": make_control(HybridMLP),
}
STOCHASTIC = {"Random Forest", "XGBoost", "LightGBM", "MLP", "LSTM", "EML-hybrid", "EML-pure", "EML-pos",
              "Linear (Adam)", "MLP-hybrid"}


def time_call(fn, *args):
    t0 = time.time()
    out = fn(*args)
    return out, time.time() - t0
