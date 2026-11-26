"""Forecast evaluation: point metrics, Diebold-Mariano test (HLN-corrected), block bootstrap, Holm."""
import numpy as np
from scipy import stats


def point_metrics(y, p, y_ref=None):
    """RMSE, MAE, R2, MAPE (denominator floored at 1 ug/m3) and MSE skill vs a reference forecast."""
    e = y - p
    mse = float(np.mean(e ** 2))
    out = {
        "RMSE": mse ** 0.5,
        "MAE": float(np.mean(np.abs(e))),
        "R2": 1.0 - mse / float(np.var(y)),
        "MAPE": float(np.mean(np.abs(e) / np.maximum(np.abs(y), 1.0)) * 100),
        "Bias": float(np.mean(p - y)),
    }
    if y_ref is not None:
        out["Skill"] = 1.0 - mse / float(np.mean((y - y_ref) ** 2))
    return out


def nw_bandwidth(n, horizon=1):
    """Newey-West (1994) rule of thumb, never below the h-1 lags implied by h-step forecasts."""
    return max(horizon - 1, int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0))))


def dm_test(e1, e2, horizon=1, power=2, lags=None):
    """Diebold-Mariano test of equal accuracy with the Harvey-Leybourne-Newbold correction.

    d_t = |e1_t|^p - |e2_t|^p. Positive statistic => model 1 has larger loss than model 2.
    Long-run variance: Bartlett-kernel (Newey-West) HAC estimator. Two-sided p-value from t(n-1).
    """
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    L = nw_bandwidth(n, horizon) if lags is None else lags
    dc = d - d.mean()
    lrv = np.dot(dc, dc) / n
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * np.dot(dc[k:], dc[:-k]) / n
    if not np.isfinite(lrv) or lrv <= 0:
        return {"stat": 0.0, "p": 1.0, "lags": L, "mean_diff": float(d.mean())}
    dm = d.mean() / np.sqrt(lrv / n)
    h = horizon
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(dm * hln)
    p = float(2 * stats.t.sf(abs(stat), df=n - 1))
    return {"stat": stat, "p": p, "lags": L, "mean_diff": float(d.mean())}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def block_bootstrap_indices(n, block=48, reps=2000, seed=0):
    """Circular moving-block bootstrap index sets, shape (reps, n)."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(reps, -1)[:, :n]


def rmse_ci(y, p, idx, level=0.95):
    """Percentile bootstrap CI for RMSE using precomputed block-bootstrap indices."""
    se = (y - p) ** 2
    boots = np.sqrt(se[idx].mean(axis=1))
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
