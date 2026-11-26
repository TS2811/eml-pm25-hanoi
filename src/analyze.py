"""Aggregate stored forecasts into tables, statistical tests, figures and a numbers file for the paper.

python -m src.analyze      (reads outputs/*/preds.npz + meta.json, writes outputs/analysis/)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data, stats  # noqa: E402

OUT = data.ROOT / "outputs"
AN = OUT / "analysis"
FIG = data.ROOT / "paper" / "figures"

ORDER = ["Persistence", "Seasonal naive", "Linear", "Ridge", "Random Forest", "XGBoost", "LightGBM",
         "MLP", "LSTM", "Linear (Adam)", "MLP-hybrid", "EML-hybrid", "EML-pure", "EML-pos",
         "EML-pure (snapped)", "EML-pos (snapped)"]
SHORT = {"Persistence": "Persist.", "Seasonal naive": "Seas. naive", "Random Forest": "RF",
         "LightGBM": "LGBM", "XGBoost": "XGB", "EML-hybrid": "EML-hyb", "EML-pure": "EML-pure",
         "EML-pure (snapped)": "EML-snap", "EML-pos": "EML-pos", "EML-pos (snapped)": "EML-pos-snap", "Linear (Adam)": "Lin-Adam", "MLP-hybrid": "MLP-hyb"}
COLORS = {"Persistence": "#7f7f7f", "Seasonal naive": "#bdbdbd", "Linear": "#9ecae1", "Ridge": "#4292c6",
          "Random Forest": "#74c476", "XGBoost": "#238b45", "LightGBM": "#00441b", "MLP": "#fd8d3c",
          "LSTM": "#a63603", "EML-hybrid": "#cb181d", "EML-pure": "#7a0177", "EML-pure (snapped)": "#dd3497",
          "EML-pos": "#e7298a", "EML-pos (snapped)": "#fa9fb5", "Linear (Adam)": "#6baed6", "MLP-hybrid": "#fdae6b"}
HORIZONS = (1, 6, 24)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
                     "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})


def _read(d):
    z = np.load(d / "preds.npz")
    return {k: z[k] for k in z.files}, json.loads((d / "meta.json").read_text())


def load(tag, merge=True):
    """Forecasts of one block. Reruns stored as '<tag>_emlfix' (straight-through snapping, EML-pos) and
    '<tag>_ctrl' (control models added after review) override or add their entries."""
    d = OUT / tag
    if not (d / "preds.npz").exists():
        return None
    P, meta = _read(d)
    for suffix in (("_emlfix", "_ctrl") if merge else ()):
        fix = OUT / f"{tag}{suffix}"
        if not (fix / "preds.npz").exists():
            continue
        P2, meta2 = _read(fix)
        for k, v in P2.items():
            if k.endswith("|y") or k.endswith("|time"):
                assert np.array_equal(P[k], v), f"{tag}: rerun uses different rows ({k})"
                continue
            P[k] = v
        for b, bl in meta2["blocks"].items():
            meta["blocks"][b]["models"].update(bl["models"])
    return P, meta


def runs_of(P, block="main"):
    """{model: {seed: test predictions}} for one block."""
    out = {}
    for k, v in P.items():
        parts = k.split("|")
        if len(parts) == 3 and parts[0] == block and parts[1] not in ("y", "time"):
            out.setdefault(parts[1], {})[int(parts[2])] = v
    return out


def ordered(names):
    return [n for n in ORDER if n in names] + sorted(n for n in names if n not in ORDER)


def summarise_block(P, meta, block="main", boot_idx=None, pers=None):
    y = P[f"{block}|y"]
    R = runs_of(P, block)
    pers = R["Persistence"][0] if "Persistence" in R else pers
    rows = []
    for name in ordered(R):
        ms = [stats.point_metrics(y, p, pers) for p in R[name].values()]
        row = {"model": name, "n_seeds": len(ms)}
        for k in ms[0]:
            vals = np.array([m[k] for m in ms])
            row[k] = float(vals.mean())
            row[k + "_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        if boot_idx is not None:
            p0 = R[name][min(R[name])]
            row["RMSE_seed0"] = float(np.sqrt(np.mean((y - p0) ** 2)))
            row["RMSE_lo"], row["RMSE_hi"] = stats.rmse_ci(y, p0, boot_idx)
        mm = meta["blocks"][block]["models"].get(name, {})
        secs = [v.get("seconds_total", np.nan) for v in mm.values()]
        row["seconds"] = float(np.nanmean(secs)) if secs else np.nan
        params = [v.get("params") for v in mm.values() if v.get("params") is not None]
        row["params"] = params[0] if params else None
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def dm_matrix(P, horizon, block="main", seed=0, power=2):
    y = P[f"{block}|y"]
    R = runs_of(P, block)
    names = ordered(R)
    E = {n: y - R[n].get(seed, R[n][min(R[n])]) for n in names}
    pairs, res = [], []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs.append((a, b))
            res.append(stats.dm_test(E[a], E[b], horizon, power=power))
    adj = stats.holm([r["p"] for r in res])
    S = pd.DataFrame(0.0, index=names, columns=names)
    Padj = pd.DataFrame(1.0, index=names, columns=names)
    for (a, b), r, pa in zip(pairs, res, adj):
        S.loc[a, b], S.loc[b, a] = r["stat"], -r["stat"]
        Padj.loc[a, b] = Padj.loc[b, a] = pa
    raw = {f"{a} vs {b}": {**r, "p_holm": float(pa)} for (a, b), r, pa in zip(pairs, res, adj)}
    return S, Padj, raw


def dm_by_seed(P, horizon, a, b, block="main"):
    """DM statistics of model a vs b for every seed both share (robustness of conclusions)."""
    y = P[f"{block}|y"]
    R = runs_of(P, block)
    if a not in R or b not in R:
        return []
    out = []
    for s in sorted(R[a]):
        pb = R[b].get(s, R[b][min(R[b])])
        out.append({"seed": s, **stats.dm_test(y - R[a][s], y - pb, horizon)})
    return out


def regime_table(P, block="main"):
    y = P[f"{block}|y"]
    R = runs_of(P, block)
    q90 = float(np.quantile(y, 0.9))
    pers = R["Persistence"][0]
    jump = np.abs(y - pers)
    masks = {"all": np.ones_like(y, bool), "y<P90": y < q90, "y>=P90": y >= q90,
             "|change|>=20": jump >= 20}
    rows = []
    for name in ordered(R):
        p = R[name][min(R[name])]
        rows.append({"model": name, **{k: float(np.sqrt(np.mean((y[m] - p[m]) ** 2))) for k, m in masks.items()}})
    return pd.DataFrame(rows).set_index("model"), {"P90": q90, **{k: int(m.sum()) for k, m in masks.items()}}


def pretty(expr):
    """Snapped eml(...) string -> simplified sympy form over standardised inputs z_name."""
    import sympy as sp
    names = sorted(set(data.feature_names("all")), key=len, reverse=True)
    env = {"eml": lambda a, b: sp.exp(a) - sp.log(b)}
    import re
    pattern = re.compile(r"(?<![\w])(" + "|".join(re.escape(n) for n in names) + r")(?![\w])")
    src = pattern.sub(lambda m: "z_" + m.group(1).replace(" ", "_"), expr)
    for n in names:
        key = f"z_{n.replace(' ', '_')}"
        env[key] = sp.Symbol(key, real=True)
    try:
        return str(sp.simplify(eval(src, {"__builtins__": {}}, env)))
    except Exception as exc:  # keep the raw form if sympy cannot parse it
        return f"(unsimplified) {expr} [{exc}]"


def eml_details(meta, block="main"):
    M = meta["blocks"][block]["models"]
    out = {}
    for name in ("EML-hybrid", "EML-pure", "EML-pure (snapped)", "EML-pos", "EML-pos (snapped)"):
        if name in M:
            out[name] = {s: {k: v for k, v in info.items() if k not in ("weights", "val_curve")}
                         for s, info in M[name].items()}
            for info in out[name].values():
                if "expression" in info:
                    info["simplified"] = pretty(info["expression"])
    return out


def subset_table(P, horizon, hourly, block="main"):
    """RMSE / MAE on evaluation subsets that remove two data artefacts (see data.origin_is_knot and
    data.spike_flags): origins on the provider's 3-hourly grid, and target hours flagged as spikes."""
    y = P[f"{block}|y"]
    t = pd.to_datetime(P[f"{block}|time"], unit="s")
    knot = np.asarray(data.origin_is_knot(t, horizon))
    spikes = data.spike_flags(hourly["PM25"]).reindex(t).fillna(False).to_numpy(bool)
    masks = {"all": np.ones_like(y, bool), "knot_origin": knot, "no_spike": ~spikes, "knot_no_spike": knot & ~spikes}
    R = runs_of(P, block)
    pers = R["Persistence"][0]
    rows = []
    for name in ordered(R):
        p = R[name][min(R[name])]
        row = {"model": name}
        for k, m in masks.items():
            row[f"RMSE_{k}"] = float(np.sqrt(np.mean((y[m] - p[m]) ** 2)))
            row[f"MAE_{k}"] = float(np.mean(np.abs(y[m] - p[m])))
            row[f"Skill_{k}"] = 1 - float(np.mean((y[m] - p[m]) ** 2) / np.mean((y[m] - pers[m]) ** 2))
        rows.append(row)
    return pd.DataFrame(rows).set_index("model"), {k: int(m.sum()) for k, m in masks.items()}


def monthly_rmse(P, block="main"):
    y = P[f"{block}|y"]
    t = pd.to_datetime(P[f"{block}|time"], unit="s")
    out = {}
    for n, runs in runs_of(P, block).items():
        e = pd.Series(y - runs[min(runs)], index=t)
        out[n] = e.groupby(e.index.strftime("%Y-%m")).apply(lambda v: float(np.sqrt(np.mean(v ** 2)))).to_dict()
    return out


def grid_dm(P, horizon, hourly=None, block="main", seed=0):
    """Each model vs persistence on origins of the 3-hourly UTC grid (squared and absolute loss), Holm over
    the family of these comparisons."""
    y = P[f"{block}|y"]
    t = pd.to_datetime(P[f"{block}|time"], unit="s")
    m = np.asarray(data.origin_is_knot(t, horizon))
    R = runs_of(P, block)
    pers = R["Persistence"][0][m]
    names = [n for n in ordered(R) if n not in ("Persistence", "Seasonal naive")]
    out = {}
    for power, key in ((2, "sq"), (1, "abs")):
        # consecutive grid rows are 3 h apart, so h-step errors overlap for about h/3 rows
        res = [stats.dm_test(y[m] - R[n].get(seed, R[n][min(R[n])])[m], y[m] - pers, max(1, horizon // 3), power=power)
               for n in names]
        adj = stats.holm([r["p"] for r in res])
        out[key] = {n: {**r, "p_holm": float(a)} for n, r, a in zip(names, res, adj)}
    # skill on grid minus skill on non-grid origins, with a circular block bootstrap over the full series
    idx = stats.block_bootstrap_indices(len(y), block=48, reps=1000, seed=7 + horizon)
    eff = {}
    for n in names:
        p = R[n].get(seed, R[n][min(R[n])])
        se_m, se_p = (y - p) ** 2, (y - R["Persistence"][0]) ** 2

        def diff(ix):
            g = m[ix]
            return (1 - se_m[ix][g].mean() / se_p[ix][g].mean()) - (1 - se_m[ix][~g].mean() / se_p[ix][~g].mean())
        boots = np.array([diff(ix) for ix in idx])
        eff[n] = {"diff": float(diff(np.arange(len(y)))), "lo": float(np.quantile(boots, 0.025)),
                  "hi": float(np.quantile(boots, 0.975))}
    out["effect"] = eff
    return out, int(m.sum())


def vs_ridge(P, horizon, models=("EML-hybrid", "EML-pure", "EML-pos", "Linear (Adam)", "MLP-hybrid"),
             block="main", seed=0, reps=2000):
    """Confirmatory family: each EML variant and control against ridge (DM, Holm within the family) and a
    paired circular block bootstrap (48 h) of the RMSE difference."""
    y = P[f"{block}|y"]
    R = runs_of(P, block)
    ridge = R["Ridge"][0]
    idx = stats.block_bootstrap_indices(len(y), block=48, reps=reps, seed=100 + horizon)
    names = [n for n in models if n in R]
    res, out = [], {}
    for n in names:
        p = R[n].get(seed, R[n][min(R[n])])
        res.append(stats.dm_test(y - p, y - ridge, horizon))
        se_m, se_r = (y - p) ** 2, (y - ridge) ** 2
        diff = np.sqrt(se_m[idx].mean(1)) - np.sqrt(se_r[idx].mean(1))
        point = float(np.sqrt(se_m.mean()) - np.sqrt(se_r.mean()))
        out[n] = {"rmse_diff": point, "ci_lo": float(np.quantile(diff, 0.025)), "ci_hi": float(np.quantile(diff, 0.975)),
                  "lower_every_seed": bool(all(np.mean((y - q) ** 2) < np.mean(se_r) for q in R[n].values()))}
    adj = stats.holm([r["p"] for r in res])
    for n, r, a in zip(names, res, adj):
        out[n].update({"dm": r["stat"], "p": r["p"], "p_holm": float(a), "seeds": []})
    for s_ in sorted(R["EML-hybrid"]):                     # the same family recomputed for every seed
        rs = [stats.dm_test(y - R[n].get(s_, R[n][min(R[n])]), y - ridge, horizon) for n in names]
        for n, r, a in zip(names, rs, stats.holm([r["p"] for r in rs])):
            out[n]["seeds"].append({"seed": s_, "dm": r["stat"], "p_holm": float(a)})
    return out


def seed_holm(P, horizon, pairs, block="main"):
    """Holm-adjusted p of selected pairs when the full pairwise family is recomputed for every seed."""
    R = runs_of(P, block)
    seeds = sorted(set().union(*[set(v) for v in R.values()]))
    out = {f"{a} vs {b}": [] for a, b in pairs}
    for s_ in seeds:
        _, _, raw = dm_matrix(P, horizon, block, seed=s_)
        for a, b in pairs:
            k1, k2 = f"{a} vs {b}", f"{b} vs {a}"
            r = raw.get(k1) or raw.get(k2)
            sign = 1 if k1 in raw else -1
            out[k1].append({"seed": s_, "stat": sign * r["stat"], "p": r["p"], "p_holm": r["p_holm"]})
    return out


def eval_expression(expr, Z, names):
    """Evaluate a snapped eml(...) string on standardised inputs with the clamps of src/eml.py.
    Returns (tree output, mask of rows where any clamp is active)."""
    from .eml import A_MAX, B_MIN, B_MAX, OUT_MAX
    import re
    tokens = re.findall(r"eml\(|\)|,|[^,()]+", expr.replace(", ", ","))  # names may contain spaces
    pos = 0
    hit = np.zeros(len(Z), bool)

    def term():
        nonlocal pos, hit
        tok = tokens[pos].strip()
        pos += 1
        if tok == "eml(":
            a = term()
            assert tokens[pos] == ","
            pos += 1
            b = term()
            assert tokens[pos] == ")"
            pos += 1
            hit |= (a > A_MAX) | (a < -A_MAX) | (b < B_MIN) | (b > B_MAX)
            return np.exp(np.clip(a, -A_MAX, A_MAX)) - np.log(np.clip(b, B_MIN, B_MAX))
        if tok == "1":
            return np.ones(len(Z))
        return Z[:, names.index(tok)].astype(np.float64)

    out = term()
    eval_expression.last_output_clip = np.abs(out) > OUT_MAX
    return np.clip(out, -OUT_MAX, OUT_MAX), hit


def formula_analysis(P, meta, horizon, model="EML-pure (snapped)", tag=None):
    """Re-evaluate the validation-selected snapped formula, check it reproduces the stored forecasts and
    describe where the clamps act; for h=1 also return its response to origin PM2.5 in dry hours."""
    from . import run as runmod
    E = meta["blocks"]["main"]["models"][model]
    seed = min(E, key=lambda k: E[k]["val_mse_snapped"])
    info = E[seed]
    hourly = data.load_hourly()
    ds = data.make_dataset(hourly, horizon, "forecast")
    D = runmod._scale({**ds, "part_tr": ds["part"] == "train", "part_va": ds["part"] == "val",
                       "part_te": ds["part"] == "test"})
    names = D["feature_names"]
    T, hit = eval_expression(info["expression"], D["Xte"], names)
    pred = (info["scale"] * T + info["bias"]) * D["y_sd"] + D["y_mu"]
    stored = P[f"main|{model}|{seed}"]
    clip_ = eval_expression.last_output_clip
    out = {"seed": seed, "max_abs_diff_to_stored": float(np.max(np.abs(pred - stored))),
           "clamp_share_test": float((hit | clip_).mean()), "eq3_share_test": float(hit.mean()),
           "output_clip_share_test": float(clip_.mean())}
    Ttr, hit_tr = eval_expression(info["expression"], D["Xtr"], names)
    out["clamp_share_train"] = float(hit_tr.mean())
    if horizon == 1 and "pm25_o0" in info["expression"]:
        # response to origin PM2.5 with every other input at its training median (dry hour if precip)
        tr = ds["X"][ds["part"] == "train"]
        mu, sd = tr.mean(0), tr.std(0)
        lo_, hi_ = ((tr - mu) / sd).min(0), ((tr - mu) / sd).max(0)
        grid = np.arange(5, 301, 1.0)
        X = np.tile(np.median(tr, 0), (len(grid), 1))
        X[:, names.index("Precipitation")] = 0.0
        X[:, names.index("pm25_o0")] = grid
        Zg = np.clip((X - mu) / sd, lo_, hi_)
        Tg, hitg = eval_expression(info["expression"], Zg, names)
        hitg = hitg | eval_expression.last_output_clip
        fg = (info["scale"] * Tg + info["bias"]) * D["y_sd"] + D["y_mu"]
        out["profile"] = {"pm25": grid.tolist(), "forecast": fg.tolist(), "clamped": hitg.tolist()}
    return out


def fig_formula(profile, expr):
    g, f_ = np.array(profile["pm25"]), np.array(profile["forecast"])
    c = np.array(profile["clamped"], bool)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(g, g, color="#7f7f7f", ls=":", lw=1, label="persistence (forecast = origin value)")
    ax.plot(g[~c], f_[~c], ".", ms=2.5, color=COLORS["EML-pure (snapped)"], label="snapped formula, no clamp")
    ax.plot(g[c], f_[c], ".", ms=2.5, color="#49006a", label="snapped formula, clamp active")
    ax.set_xlabel("PM$_{2.5}$ at the origin (µg m$^{-3}$)")
    ax.set_ylabel("1-h forecast (µg m$^{-3}$)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.set_title("Dry hour, other inputs at training medians", loc="left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig10_formula.png")
    plt.close(fig)


def interp_share(raw, test_start):
    """Share of non-grid test hours lying exactly (to 0.02) on the straight line between the neighbouring 00/03/...
    UTC grid values, per variable; flat segments are excluded."""
    out = {}
    t = raw.index
    utc_mod = (t.hour - 7) % 3
    for col in ["PM25", "PM10", "Temperature", "Relative Humidity", "Wind Speed", "Pressure", "Clouds"]:
        v = raw[col]
        ok = []
        for k in (1, 2):
            prev, nxt = v.shift(k), v.shift(-(3 - k))
            lin = prev + (nxt - prev) * k / 3
            sel = (utc_mod == k) & (t >= test_start) & prev.notna() & nxt.notna() & ((nxt - prev).abs() > 0.5)
            ok.append(((v - lin).abs() <= 0.02)[sel])
        out[col] = float(pd.concat(ok).mean())
    return out


def annealing_only_collapse():
    """How often the first runs (annealing without the straight-through phase) snapped EML-pure to eml(1, 1)."""
    res = {}
    for d in sorted(OUT.iterdir()):
        if not (d / "meta.json").exists() or d.name.endswith(("_emlfix", "_ctrl")) or d.name.startswith("smoke"):
            continue
        meta = json.loads((d / "meta.json").read_text())
        n = c = 0
        for bl in meta["blocks"].values():
            for name, mm in bl["models"].items():
                if name.startswith("EML-pure") and name.endswith("(snapped)"):
                    for info in mm.values():
                        if "val_mse_straight_through" in info:
                            continue
                        n += 1
                        c += info.get("expression") == "eml(1, 1)"
        if n:
            res[d.name] = [c, n]
    return res


# ------------------------------------------------------------------------------- figures
def fig_qc(raw, bounds):
    m = raw[["CO", "SO2", "NO2", "O3", "PM10"]].resample("MS").median()
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    for c, col in zip(m.columns, ["#cb181d", "#6a51a3", "#2171b5", "#238b45", "#737373"]):
        ax.plot(m.index, m[c], marker="o", ms=2.5, lw=1, label=c, color=col)
    ax.set_yscale("log")
    ax.set_ylabel("monthly median (µg m$^{-3}$)")
    for (a, b), c in (((m.index.min(), bounds[0]), "#deebf7"), ((bounds[0], bounds[1]), "#fee6ce"),
                      ((bounds[1], m.index.max() + pd.offsets.MonthEnd(1)), "#fcbba1")):
        ax.axvspan(a, b, color=c, alpha=0.6, lw=0, zorder=0)
    ax.legend(ncol=5, frameon=False, loc="upper left", fontsize=7)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout()
    fig.savefig(FIG / "fig8_qc.png")
    plt.close(fig)


def fig_noclip(monthly_clip, monthly_noclip, names=("Ridge", "LightGBM", "EML-hybrid", "EML-pure")):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, M, title in ((axes[0], monthly_clip, "(a) inputs clipped to training range"),
                         (axes[1], monthly_noclip, "(b) no clipping")):
        for n in names:
            if n in M:
                months = sorted(M[n])
                ax.plot(range(len(months)), [M[n][k] for k in months], marker="o", ms=3, lw=1,
                        color=COLORS.get(n), label=n)
                ax.set_xticks(range(len(months)), [k[2:] for k in months], rotation=45, fontsize=6.5)
        ax.set_title(title, loc="left")
        ax.set_yscale("log")
    axes[0].set_ylabel("monthly test RMSE (µg m$^{-3}$)")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig9_noclip.png")
    plt.close(fig)

def fig_data(hourly, bounds):
    pm = hourly["PM25"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [2.6, 1.2, 1.2]})
    ax = axes[0]
    ax.plot(pm.index, pm.values, lw=0.25, color="#9e9e9e", label="hourly")
    ax.plot(pm.resample("D").mean(), lw=0.7, color="#08306b", label="daily mean")
    t0, t1, t2, t3 = pm.index.min(), bounds[0], bounds[1], pm.index.max()
    for (a, b), c, lab in (((t0, t1), "#deebf7", "train"), ((t1, t2), "#fee6ce", "validation"),
                           ((t2, t3), "#fcbba1", "test")):
        ax.axvspan(a, b, color=c, alpha=0.6, lw=0, zorder=0)
        ax.text(a + (b - a) / 2, 440, lab, ha="center", fontsize=7)
    ax.set_ylabel("PM$_{2.5}$ (µg m$^{-3}$)")
    ax.set_ylim(0, 470)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("(a) Hourly series and chronological split", loc="left")
    ax.legend(loc="upper right", frameon=False, bbox_to_anchor=(1, 0.93))
    month = pm.groupby(pm.index.month)
    axes[1].boxplot([g.dropna().values for _, g in month], showfliers=False, widths=0.6,
                    medianprops={"color": "#cb181d"})
    axes[1].set_xticks(range(1, 13), list("JFMAMJJASOND"))
    axes[1].set_title("(b) Monthly distribution", loc="left")
    hr = pm.groupby(pm.index.hour)
    axes[2].fill_between(range(24), hr.quantile(0.25), hr.quantile(0.75), color="#c6dbef")
    axes[2].plot(range(24), hr.mean(), color="#08306b")
    axes[2].set_xticks([0, 6, 12, 18, 23])
    axes[2].set_xlabel("hour of day (local)")
    axes[2].set_title("(c) Diurnal cycle", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_data.png")
    plt.close(fig)


def fig_rmse(tables):
    names = [n for n in ORDER if all(n in t.index for t in tables.values())]
    fig, axes = plt.subplots(1, len(tables), figsize=(7.2, 2.9), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (h, T) in zip(axes, tables.items()):
        for i, n in enumerate(names):
            r = T.loc[n]
            # seed-0 forecast with its block-bootstrap interval (the interval refers to that forecast)
            ax.errorbar(r["RMSE_seed0"], i, xerr=[[r["RMSE_seed0"] - r["RMSE_lo"]], [r["RMSE_hi"] - r["RMSE_seed0"]]],
                        fmt="o", ms=3.5, color=COLORS.get(n, "k"), elinewidth=1, capsize=2)
        ax.axvline(T.loc["Persistence", "RMSE"], color="#7f7f7f", ls=":", lw=0.8)
        ax.set_title(f"h = {h} h", loc="left")
        ax.set_xlabel("test RMSE (µg m$^{-3}$)")
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "fig3_rmse.png")
    plt.close(fig)


def fig_dm(S, Padj):
    names = list(S.index)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    lim = float(np.nanmax(np.abs(S.values))) or 1
    im = ax.imshow(S.values, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                mark = "**" if Padj.iloc[i, j] < 0.01 else ("*" if Padj.iloc[i, j] < 0.05 else "")
                ax.text(j, i, f"{S.iloc[i, j]:.1f}{mark}", ha="center", va="center", fontsize=5.6,
                        color="white" if abs(S.iloc[i, j]) > 0.6 * lim else "black")
    short = [SHORT.get(n, n) for n in names]
    ax.set_xticks(range(len(names)), short, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), short)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("DM statistic (row loss − column loss)")
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_dm.png")
    plt.close(fig)


def fig_timeseries(P, show=("Persistence", "Ridge", "LightGBM", "EML-hybrid", "EML-pure (snapped)")):
    y = P["main|y"]
    t = pd.to_datetime(P["main|time"], unit="s")
    R = runs_of(P)
    s = pd.Series(y, index=t)
    peak = s.rolling(24 * 7).mean().idxmax()          # week with the highest mean concentration
    w1 = (t > peak - pd.Timedelta(days=7)) & (t <= peak)
    calm = s.rolling(24 * 7).mean().idxmin()
    w2 = (t > calm - pd.Timedelta(days=7)) & (t <= calm)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.3))
    for ax, w, title in ((axes[0], w1, "(a) Most polluted test week"), (axes[1], w2, "(b) Cleanest test week")):
        ax.plot(t[w], y[w], color="black", lw=1.4, label="observed")
        for n in show:
            if n in R:
                ax.plot(t[w], R[n][min(R[n])][w], lw=0.9, color=COLORS.get(n), label=n, alpha=0.9)
        ax.set_title(title, loc="left")
        ax.set_ylabel("PM$_{2.5}$ (µg m$^{-3}$)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, frameon=False, loc="lower center", fontsize=6.8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "fig5_timeseries.png")
    plt.close(fig)


def fig_eml(meta, names):
    M = meta["blocks"]["main"]["models"]
    if "EML-pure" not in M:
        return
    W = np.array(M["EML-pure"]["0"]["weights"])        # (nodes, 2, d+2)
    n_nodes = W.shape[0]
    rows = W.reshape(n_nodes * 2, -1)
    labels = [f"n{i}.{'a' if s == 0 else 'b'}" for i in range(n_nodes) for s in (0, 1)]
    cols = ["1"] + names + ["child"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [3.2, 1.3]})
    im = axes[0].imshow(rows, aspect="auto", cmap="magma_r", vmin=0, vmax=max(0.3, rows.max()))
    axes[0].set_xticks(range(len(cols)), cols, rotation=90, fontsize=6)
    axes[0].set_yticks(range(len(labels)), labels, fontsize=6)
    axes[0].set_title("(a) Softmax input weights, EML-pure (seed 0)", loc="left")
    fig.colorbar(im, ax=axes[0], shrink=0.8, label="weight")
    for name, c in (("EML-pure", COLORS["EML-pure"]), ("EML-hybrid", COLORS["EML-hybrid"])):
        for s, info in M.get(name, {}).items():
            curve = info.get("val_curve")
            if curve:
                axes[1].plot(np.arange(1, len(curve) + 1), curve, color=c, lw=0.8, alpha=0.7,
                             label=name if s == "0" else None)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation MSE (standardised)")
    axes[1].set_title("(b) Training curves", loc="left")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_eml.png")
    plt.close(fig)


def fig_cv(cvT):
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    folds = [c for c in cvT.columns if c.startswith("fold")]
    for n in cvT.index:
        ax.plot(range(1, len(folds) + 1), cvT.loc[n, folds].values, marker="o", ms=3, lw=1,
                color=COLORS.get(n, "k"), label=n)
    ax.set_xticks(range(1, len(folds) + 1))
    ax.set_xlabel("expanding-window fold")
    ax.set_ylabel("RMSE (µg m$^{-3}$)")
    ax.legend(ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig7_cv.png")
    plt.close(fig)


def main():
    AN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    hourly = data.load_hourly()
    bounds = data.split_bounds(hourly)
    numbers = {"split_bounds": [str(b) for b in bounds]}
    fig_data(hourly, bounds)

    tables, regime = {}, {}
    for h in HORIZONS:
        got = load(f"forecast_h{h}")
        if not got:
            continue
        P, meta = got
        y = P["main|y"]
        idx = stats.block_bootstrap_indices(len(y), block=48, reps=2000, seed=h)
        T = summarise_block(P, meta, boot_idx=idx)
        tables[h] = T
        T.to_csv(AN / f"metrics_forecast_h{h}.csv")
        S, Padj, raw = dm_matrix(P, h)
        S.to_csv(AN / f"dm_stat_h{h}.csv")
        Padj.to_csv(AN / f"dm_padj_h{h}.csv")
        sub, sub_n = subset_table(P, h, hourly)
        sub.to_csv(AN / f"subsets_h{h}.csv")
        rg, rg_n = regime_table(P)
        rg.to_csv(AN / f"regime_h{h}.csv")
        regime[h] = rg
        numbers[f"h{h}"] = {
            "block": meta["blocks"]["main"] | {"models": None},
            "metrics": T.reset_index().to_dict(orient="records"),
            "dm": raw,
            "dm_seed_robustness": {f"{a} vs {b}": dm_by_seed(P, h, a, b)
                                   for a, b in (("EML-hybrid", "Ridge"), ("EML-hybrid", "Linear"),
                                                ("EML-pure", "Ridge"), ("EML-hybrid", "LightGBM"),
                                                ("EML-hybrid", "XGBoost"), ("EML-pure", "Persistence"))},
            "regime": rg.reset_index().to_dict(orient="records"),
            "subsets": sub.reset_index().to_dict(orient="records"),
            "subsets_n": sub_n,
            "dm_abs": dm_matrix(P, h, power=1)[2],
            "monthly_rmse": monthly_rmse(P),
            "seed_rmse": {n: {str(sd): float(np.sqrt(np.mean((y - p) ** 2))) for sd, p in runs.items()}
                          for n, runs in runs_of(P).items()},
            "grid": dict(zip(("dm", "n"), grid_dm(P, h))),
            "vs_ridge": vs_ridge(P, h),
            "seed_holm": seed_holm(P, h, [("EML-hybrid", "Ridge"), ("EML-hybrid", "Linear"), ("Linear", "Ridge"),
                                         ("EML-pos", "Ridge"), ("EML-pure", "Persistence"),
                                         ("Random Forest", "MLP"), ("Ridge", "Persistence")]),
            "formula": formula_analysis(P, meta, h),
            "regime_n": rg_n,
            "eml": eml_details(meta),
            "hyper": {n: {s: {k: v for k, v in info.items()
                              if k not in ("weights", "val_curve", "coef", "importance")}
                          for s, info in m.items()}
                      for n, m in meta["blocks"]["main"]["models"].items()},
            "importance": {n: m["0"].get("importance") for n, m in meta["blocks"]["main"]["models"].items()
                           if "0" in m and m["0"].get("importance")},
        }
        numbers[f"h{h}"]["epochs_to_min"] = {
            n: [int(np.argmin(i["val_curve"])) + 1 for i in meta["blocks"]["main"]["models"][n].values() if i.get("val_curve")]
            for n in ("EML-pure", "EML-hybrid", "EML-pos") if n in meta["blocks"]["main"]["models"]}
        if h == 1:
            fa = numbers[f"h{h}"]["formula"]
            if "profile" in fa:
                fig_formula(fa["profile"], "")
            fig_dm(S, Padj)
            fig_timeseries(P)
            fig_eml(meta, meta.get("features", data.FEATURES))
    if tables:
        fig_rmse(tables)

    got = load("nowcast_h1")
    if got:
        P, meta = got
        T = summarise_block(P, meta)
        T.to_csv(AN / "metrics_nowcast_h1.csv")
        numbers["nowcast_h1"] = {"metrics": T.reset_index().to_dict(orient="records"),
                                 "dm": dm_matrix(P, 1)[2]}

    for tag in ("forecast_h1_allcov", "forecast_h1_allcov_noclip"):
        got = load(tag)
        if got:
            P, meta = got
            T = summarise_block(P, meta)
            T.to_csv(AN / f"metrics_{tag}.csv")
            y_ = P["main|y"]
            numbers[tag] = {"metrics": T.reset_index().to_dict(orient="records"), "monthly_rmse": monthly_rmse(P),
                            "eml": eml_details(meta), "dm": dm_matrix(P, 1)[2],
                            "seed_rmse": {n: {str(sd): float(np.sqrt(np.mean((y_ - p_) ** 2))) for sd, p_ in r_.items()}
                                          for n, r_ in runs_of(P).items()}}
    if "forecast_h1_allcov" in numbers and "forecast_h1_allcov_noclip" in numbers:
        fig_noclip(numbers["forecast_h1_allcov"]["monthly_rmse"], numbers["forecast_h1_allcov_noclip"]["monthly_rmse"])

    got = load("forecast_h1_cv")
    if got:
        P, meta = got
        rows = {}
        for block in meta["blocks"]:
            y = P[f"{block}|y"]
            for n, runs in runs_of(P, block).items():
                rows.setdefault(n, {})[block] = float(np.sqrt(np.mean((y - runs[min(runs)]) ** 2)))
        cvT = pd.DataFrame(rows).T.loc[ordered(rows)]
        cvT.index.name = "model"
        folds = list(cvT.columns)
        cvT["mean"], cvT["sd"] = cvT[folds].mean(1), cvT[folds].std(1, ddof=1)
        cvT["mean_rank"] = cvT[folds].rank(axis=0).mean(1)
        cvT.to_csv(AN / "cv_h1.csv")
        numbers["cv_h1"] = {"table": cvT.reset_index().to_dict(orient="records"),
                            "folds": {b: {k: v for k, v in m.items() if k != "models"}
                                      for b, m in meta["blocks"].items()}}
        fig_cv(cvT[folds])

    got = load("forecast_h1_depth")
    if got and load("forecast_h1"):
        P, meta = got
        P1 = load("forecast_h1")[0]
        assert np.array_equal(P1["main|y"], P["main|y"]), "depth block must share the h=1 test rows"
        T = summarise_block(P, meta, pers=P1["main|Persistence|0"])
        T.to_csv(AN / "eml_depth_h1.csv")
        numbers["eml_depth_h1"] = {"metrics": T.reset_index().to_dict(orient="records"),
                                   "eml": {n: {s: {k: v for k, v in i.items() if k not in ("weights", "val_curve")}
                                               for s, i in m.items()}
                                           for n, m in meta["blocks"]["main"]["models"].items()}}

    raw = data.read_raw()
    _, qc_report = data.quality_control(raw)
    fig_qc(raw, bounds)
    stats_desc = raw[["PM25"] + data.RAW_COVARIATES].describe().T
    numbers["annealing_only_collapse"] = annealing_only_collapse()
    clean = data.quality_control(raw)[0]
    derived = (raw["PM10"] - raw["PM25"] / 0.8).abs() <= 0.06
    equal = raw["PM10"] == raw["PM25"]
    blocks = {"train": raw.index < bounds[0], "val": (raw.index >= bounds[0]) & (raw.index < bounds[1]),
              "test": raw.index >= bounds[1]}
    ds1 = data.make_dataset(hourly, 1, "forecast")
    tr1 = ds1["part"] == "train"
    lo1, hi1 = ds1["X"][tr1].min(0), ds1["X"][tr1].max(0)
    te1 = ds1["part"] == "test"
    out_rows = ((ds1["X"][te1] < lo1) | (ds1["X"][te1] > hi1)).any(1)
    S1 = ds1["seq"]
    slo, shi = S1[tr1].reshape(-1, S1.shape[2]).min(0), S1[tr1].reshape(-1, S1.shape[2]).max(0)
    out_seq = ((S1[te1] < slo) | (S1[te1] > shi)).any(axis=(1, 2))
    dsa = data.make_dataset(hourly, 1, "forecast", "all")
    so2 = dsa["feature_names"].index("SO2")
    so2_out = dsa["X"][dsa["part"] == "test"][:, so2] > dsa["X"][dsa["part"] == "train"][:, so2].max()
    intshare = (raw["PM25"].dropna() % 1 == 0).groupby(raw["PM25"].dropna().index.to_period("M")).mean()
    yt = pd.Series(ds1["y"], index=ds1["times"])
    pm10_t = clean["PM10"].reindex(ds1["times"])
    pm25_t = clean["PM25"].reindex(ds1["times"])
    revealing = ((pm10_t - pm25_t).abs() < 1e-9) | ((pm10_t - pm25_t / 0.8).abs() <= 0.06)
    numbers["data_extra"] = {
        "pm10_derived_by_year": {str(y_): float(g.mean()) for y_, g in derived.groupby(raw.index.year)},
        "pm10_equal_by_year": {str(y_): float(g.mean()) for y_, g in equal.groupby(raw.index.year)},
        "pm10_derived_by_block": {k: float(derived[m].mean()) for k, m in blocks.items()},
        "pm10_equal_by_block": {k: float(equal[m].mean()) for k, m in blocks.items()},
        "corr_pm25_pm10_qc": float(clean[["PM25", "PM10"]].corr().iloc[0, 1]),
        "co_placeholder_by_block": {k: float((raw["CO"][m] == data.CO_PLACEHOLDER).mean()) for k, m in blocks.items()},
        "co_placeholder_by_month_2025": {str(k): float(v) for k, v in (raw["CO"] == data.CO_PLACEHOLDER)
                                         .groupby(raw.index.to_period("M")).mean().items() if str(k).startswith("2025")},
        "test_rows_outside_train_range": float(out_rows.mean()),
        "test_sequences_outside_train_range": float(out_seq.mean()),
        "so2_test_hours_above_train_max": int(so2_out.sum()),
        "so2_train_max": float(dsa["X"][dsa["part"] == "train"][:, so2].max()),
        "so2_test_max": float(dsa["X"][dsa["part"] == "test"][:, so2].max()),
        "pm25_integer_share_by_month": {str(k): float(v) for k, v in intshare.items()},
        "nowcast_revealing_share_test": float(revealing[ds1["part"] == "test"].mean()),
        "nowcast_revealing_n_test": int(revealing[ds1["part"] == "test"].sum()),
        "pm10_filled_by_block": {k: float((derived | equal)[m].mean()) for k, m in blocks.items()},
        "interp_share_test": interp_share(raw, bounds[1]),
        "frac_nonpositive_std_train": float((((ds1["X"][tr1] - ds1["X"][tr1].mean(0)) / ds1["X"][tr1].std(0)) <= 0).mean()),
        "monthly_mean_pm25": {str(k): float(v) for k, v in clean["PM25"].groupby(clean.index.to_period("M")).mean().items()},
        "fold_pm25": {},
    }
    got = load("nowcast_h1")
    if got:
        Pn = got[0]
        tn = pd.to_datetime(Pn["main|time"], unit="s")
        rv = revealing.reindex(tn).fillna(False).to_numpy(bool)
        yn = Pn["main|y"]
        numbers["data_extra"]["nowcast_by_revealing"] = {
            n: {"revealing": float(np.sqrt(np.mean((yn[rv] - r[min(r)][rv]) ** 2))),
                "other": float(np.sqrt(np.mean((yn[~rv] - r[min(r)][~rv]) ** 2)))}
            for n, r in runs_of(Pn).items() if n in ("Persistence", "Ridge", "Random Forest", "XGBoost", "LightGBM",
                                                      "LSTM", "EML-hybrid")}
    numbers["data"] = {
        "first": str(hourly.index.min()), "last": str(hourly.index.max()), "hours": int(len(hourly)),
        "missing_pm25_hours": int(hourly["PM25"].isna().sum()),
        "describe": stats_desc.round(2).reset_index().to_dict(orient="records"),
        "pm25_lag1_autocorr": float(hourly["PM25"].autocorr(1)),
        "pm25_lag24_autocorr": float(hourly["PM25"].autocorr(24)),
        "corr_pm25_pm10": float(raw[["PM25", "PM10"]].corr().iloc[0, 1]),
        "qc": qc_report,
        "co_placeholder_by_year": {str(y): float((g["CO"] == data.CO_PLACEHOLDER).mean())
                                   for y, g in raw.groupby(raw.index.year)},
        "pm10_eq_pm25_by_year": {str(y): float((g["PM10"] == g["PM25"]).mean())
                                 for y, g in raw.groupby(raw.index.year)},
        "monthly_median": raw[["CO", "SO2", "NO2", "O3", "PM10", "PM25"]].resample("MS").median()
                          .round(1).reset_index().astype({"time": str}).to_dict(orient="records"),
    }
    (AN / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
    print("analysis written to", AN)


if __name__ == "__main__":
    main()
