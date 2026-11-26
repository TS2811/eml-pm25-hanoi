"""Data loading, quality control and leakage-free feature construction for hourly PM2.5 forecasting.

Forecast setting: a forecast for target hour t is issued at origin o = t - h and may only use
observations up to and including hour o (plus calendar features of t, which are known in advance).
Nowcast setting (reproduces the earlier draft, h = 1 only): the covariates are taken at the target
hour t itself, i.e. they are contemporaneous with the target.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
YEARS = (2022, 2023, 2024, 2025)

MET = ["Temperature", "Relative Humidity", "Wind Speed", "Pressure", "Clouds", "Precipitation"]
GAS = ["CO", "NO2", "O3", "SO2"]
RAW_COVARIATES = MET + GAS + ["PM10"]
# Main analysis uses meteorology + PM10; the gaseous co-pollutants have provider-side level shifts and
# placeholder values (see quality_control) and are only used in a sensitivity run ("all").
COVARIATE_SETS = {"met_pm10": MET + ["PM10"], "all": MET + GAS + ["PM10"]}
DEFAULT_COVARIATES = "met_pm10"
PM_LAGS = (0, 1, 2, 5, 11, 23)          # hours before the forecast origin
PM_STATS = ["pm25_mean6", "pm25_mean24", "pm25_std6"]
CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
SEQ_LEN = 24
FFILL_LIMIT = 3                           # causal gap filling for covariates (hours)
SPLIT_FRACTIONS = (0.70, 0.85)            # chronological train / validation / test

# quality-control thresholds
CO_PLACEHOLDER = 10.0                     # constant floor value reported for months at a time
PM10_CAP = 1103.0                         # saturated value (coincides with AQI = 500)
FLATLINE_POLLUTANT_H = 6                  # identical consecutive values -> stale record
FLATLINE_MET_H = 24
FLATLINE_MET_VARS = ["Temperature", "Relative Humidity", "Pressure"]


def feature_names(covariates=DEFAULT_COVARIATES):
    return COVARIATE_SETS[covariates] + [f"pm25_o{k}" for k in PM_LAGS] + PM_STATS + CAL


FEATURES = feature_names()


def _runs_at_least(s, n):
    """Boolean mask of values belonging to runs of >= n identical consecutive non-missing values."""
    v = s.to_numpy()
    same = np.r_[False, (v[1:] == v[:-1]) & ~np.isnan(v[1:]) & ~np.isnan(v[:-1])]
    run_id = np.cumsum(~same)
    sizes = pd.Series(run_id).map(pd.Series(run_id).value_counts()).to_numpy()
    return pd.Series((sizes >= n) & ~np.isnan(v), index=s.index)


def read_raw(data_dir=ROOT):
    """Concatenate yearly CSVs onto a complete hourly grid (missing hours become NaN rows)."""
    frames = [pd.read_csv(Path(data_dir) / f"{y}.csv") for y in YEARS]
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["Local Time"])
    num = ["PM25", "AQI", "UV Index"] + RAW_COVARIATES
    # five timestamps appear twice at month boundaries of the export; average them
    hourly = df.groupby("time")[num].mean().sort_index()
    grid = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    hourly = hourly.reindex(grid)
    hourly.index.name = "time"
    return hourly


def quality_control(hourly):
    """Set implausible or stale values to missing. Returns (clean copy, {rule: n values removed})."""
    h = hourly.copy()
    report = {}

    def drop(col, mask, rule):
        mask = mask & h[col].notna()
        report[f"{rule}:{col}"] = int(mask.sum())
        h.loc[mask, col] = np.nan

    drop("CO", h["CO"] == CO_PLACEHOLDER, "placeholder")
    drop("PM10", h["PM10"] >= PM10_CAP, "cap")
    for col in GAS + ["PM10", "PM25"]:
        drop(col, _runs_at_least(h[col], FLATLINE_POLLUTANT_H), "flatline6h")
    for col in FLATLINE_MET_VARS:
        drop(col, _runs_at_least(h[col], FLATLINE_MET_H), "flatline24h")
    return h, report


def load_hourly(data_dir=ROOT, qc=True):
    hourly = read_raw(data_dir)
    if qc:
        hourly, _ = quality_control(hourly)
    # covariates: causal forward fill of short gaps only (never uses future values)
    hourly[MET + ["PM10"]] = hourly[MET + ["PM10"]].ffill(limit=FFILL_LIMIT)
    # gases are only used in the sensitivity run; their long QC gaps are carried forward
    hourly[GAS] = hourly[GAS].ffill()
    return hourly


def calendar(index):
    idx = pd.DatetimeIndex(index)
    out = pd.DataFrame(index=idx)
    for name, val, period in (("hour", idx.hour, 24), ("dow", idx.dayofweek, 7), ("month", idx.month - 1, 12)):
        out[f"{name}_sin"] = np.sin(2 * np.pi * val / period)
        out[f"{name}_cos"] = np.cos(2 * np.pi * val / period)
    return out


def build_features(hourly, horizon=1, setting="forecast", covariates=DEFAULT_COVARIATES):
    """Return X (features indexed by target time t) and y = PM2.5(t), before NaN filtering."""
    if setting not in ("forecast", "nowcast"):
        raise ValueError(setting)
    if setting == "nowcast" and horizon != 1:
        raise ValueError("nowcast setting is defined for horizon 1 only")
    h = horizon
    pm = hourly["PM25"]
    X = pd.DataFrame(index=hourly.index)
    cov_shift = 0 if setting == "nowcast" else h
    for c in COVARIATE_SETS[covariates]:
        X[c] = hourly[c].shift(cov_shift)
    for k in PM_LAGS:
        X[f"pm25_o{k}"] = pm.shift(h + k)
    past = pm.shift(h)                    # PM2.5 at the forecast origin o = t - h
    X["pm25_mean6"] = past.rolling(6).mean()
    X["pm25_mean24"] = past.rolling(24).mean()
    X["pm25_std6"] = past.rolling(6).std()
    X[CAL] = calendar(hourly.index)
    return X[feature_names(covariates)], pm.rename("PM25")


def sequence_tensor(hourly, horizon=1, covariates=DEFAULT_COVARIATES):
    """(T, SEQ_LEN, n_vars) array; slot [t] holds hours o-23..o with o = t - h."""
    cols = ["PM25"] + COVARIATE_SETS[covariates]
    V = pd.concat([hourly[cols], calendar(hourly.index)], axis=1).to_numpy(np.float64)
    T, F = V.shape
    out = np.full((T, SEQ_LEN, F), np.nan)
    for j in range(SEQ_LEN):              # j = 0 is the oldest hour, SEQ_LEN-1 is the origin
        shift = horizon + (SEQ_LEN - 1 - j)
        out[shift:, j, :] = V[:T - shift]
    return out


def _usable(X, y, seq):
    return X.notna().all(axis=1).to_numpy() & y.notna().to_numpy() & ~np.isnan(seq).any(axis=(1, 2))


def split_bounds(hourly):
    """Fixed calendar cut points from the 70/15/15 split of the main 1-h forecast sample."""
    X, y = build_features(hourly, 1, "forecast")
    times = X.index[_usable(X, y, sequence_tensor(hourly, 1))]
    return times[int(len(times) * SPLIT_FRACTIONS[0])], times[int(len(times) * SPLIT_FRACTIONS[1])]


def make_dataset(hourly, horizon=1, setting="forecast", covariates=DEFAULT_COVARIATES):
    """Rows usable by every model (tabular and sequence), plus split masks by target time."""
    X, y = build_features(hourly, horizon, setting, covariates)
    seq = sequence_tensor(hourly, horizon, covariates)
    if setting == "nowcast":              # sequence model gets the contemporaneous covariates too
        now = hourly[COVARIATE_SETS[covariates]].to_numpy(np.float64)
        seq = np.concatenate([seq, now[:, None, :].repeat(SEQ_LEN, axis=1)], axis=2)
    ok = _usable(X, y, seq)
    t1, t2 = split_bounds(hourly)
    times = X.index[ok]
    part = np.where(times < t1, "train", np.where(times < t2, "val", "test"))
    return {
        "times": times,
        "X": X.to_numpy(np.float64)[ok],
        "y": y.to_numpy(np.float64)[ok],
        "seq": seq[ok],
        "persistence": X["pm25_o0"].to_numpy(np.float64)[ok],       # PM2.5 at the origin
        # same hour of the previous day (valid for h <= 24); rare gaps fall back to persistence
        "seasonal": y.shift(24).fillna(X["pm25_o0"]).to_numpy(np.float64)[ok],
        "part": part,
        "horizon": horizon,
        "setting": setting,
        "covariates": covariates,
        "feature_names": feature_names(covariates),
    }


def origin_is_knot(times, horizon):
    """True where the forecast origin falls on the provider's 3-hourly UTC grid (00, 03, ... UTC).

    Between those knots part of the series is linearly interpolated, so a value at a non-knot origin
    can embed the next knot, which may lie after the origin. Origins on the grid are free of this.
    Local time is UTC+7 with no daylight saving.
    """
    origin = pd.DatetimeIndex(times) - pd.Timedelta(hours=horizon)
    return ((origin.hour - 7) % 3 == 0)


def spike_flags(series, window=7, k=5.0, min_abs=50.0):
    """Hampel-type flag for isolated spikes (used only to define an evaluation subset)."""
    med = series.rolling(window, center=True, min_periods=3).median()
    mad = (series - med).abs().rolling(window, center=True, min_periods=3).median()
    dev = (series - med).abs()
    return (dev > k * 1.4826 * mad) & (dev > min_abs)
