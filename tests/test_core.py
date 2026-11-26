"""Self-checks for the EML tree, the leakage-free features and the DM test.

Run: python -m pytest tests -q   (or: python tests/test_core.py)
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, stats  # noqa: E402
from src.eml import EMLTree, reference_tree_output  # noqa: E402


def _one_hot_tree(choices, d=1, depth=3):
    """choices[(node, side)] = slot; unspecified sides default to the constant 1 (slot 0)."""
    m = EMLTree(d, depth=depth)
    hard = torch.zeros(m.n_nodes, 2, d + 2)
    hard[:, :, 0] = 1.0
    for (node, side), slot in choices.items():
        hard[node, side] = 0.0
        hard[node, side, slot] = 1.0
    m.hard = hard
    return m


def test_identities_from_paper():
    x = torch.linspace(0.2, 3.5, 50)[:, None]   # exp(x) stays below the output clamp (50)
    # exp(x) = eml(x, 1): root a = x
    m = _one_hot_tree({(0, 0): 1}, depth=1)
    assert torch.allclose(m.tree_output(x), torch.exp(x[:, 0]), rtol=1e-5)
    # ln x = eml(1, eml(eml(1, x), 1)): root b = child 2; node 2 a = child 5; node 5 b = x
    m = _one_hot_tree({(0, 1): 2, (2, 0): 2, (5, 1): 1}, depth=3)
    assert torch.allclose(m.tree_output(x), torch.log(x[:, 0]), atol=1e-5)
    assert m.expression(["x"]) == "eml(1, eml(eml(1, x), 1))"


def test_vectorised_forward_matches_recursion():
    torch.manual_seed(0)
    for depth in (1, 2, 3, 4):
        m = EMLTree(5, depth=depth, init_std=1.0)
        x = torch.randn(64, 5)
        assert torch.allclose(m.tree_output(x), reference_tree_output(m, x), atol=1e-5)


def test_features_use_only_past():
    hourly = data.load_hourly()
    h = 6
    X0, _ = data.build_features(hourly, h, "forecast")
    S0 = data.sequence_tensor(hourly, h)
    t = hourly.index[20000]
    pert = hourly.copy()
    future = pert.index > t - pd.Timedelta(hours=h)        # everything after the forecast origin
    pert.loc[future, ["PM25"] + data.RAW_COVARIATES] += 1000.0
    X1, _ = data.build_features(pert, h, "forecast")
    S1 = data.sequence_tensor(pert, h)
    i = hourly.index.get_loc(t)
    assert np.allclose(X0.iloc[i].to_numpy(), X1.iloc[i].to_numpy(), equal_nan=True)
    assert np.allclose(S0[i], S1[i], equal_nan=True)
    # and the most recent lag really is PM2.5 at the origin
    assert X0["pm25_o0"].iloc[i] == hourly["PM25"].iloc[i - h]


def test_features_use_only_past_with_all_covariates():
    hourly = data.load_hourly()
    h = 1
    X0, _ = data.build_features(hourly, h, "forecast", "all")
    t = hourly.index[25000]
    pert = hourly.copy()
    pert.loc[pert.index > t - pd.Timedelta(hours=h), ["PM25"] + data.RAW_COVARIATES] += 1000.0
    X1, _ = data.build_features(pert, h, "forecast", "all")
    i = hourly.index.get_loc(t)
    assert np.allclose(X0.iloc[i].to_numpy(), X1.iloc[i].to_numpy(), equal_nan=True)


def test_quality_control_rules():
    idx = pd.date_range("2024-01-01", periods=40, freq="h")
    raw = pd.DataFrame(np.random.default_rng(0).uniform(20, 80, size=(40, len(data.RAW_COVARIATES) + 3)),
                       index=idx, columns=["PM25", "AQI", "UV Index"] + data.RAW_COVARIATES)
    raw.loc[idx[3], "CO"] = data.CO_PLACEHOLDER
    raw.loc[idx[5], "PM10"] = data.PM10_CAP
    raw.loc[idx[10:16], "SO2"] = 4.0                 # 6-hour flatline -> removed
    raw.loc[idx[20:25], "NO2"] = 8.0                 # 5-hour run -> kept
    clean, rep = data.quality_control(raw)
    assert np.isnan(clean.loc[idx[3], "CO"]) and np.isnan(clean.loc[idx[5], "PM10"])
    assert clean.loc[idx[10:16], "SO2"].isna().all() and clean.loc[idx[20:25], "NO2"].notna().all()
    assert rep["placeholder:CO"] == 1 and rep["cap:PM10"] == 1 and rep["flatline6h:SO2"] == 6


def test_real_data_qc_removes_known_artifacts():
    clean = data.load_hourly()
    raw = data.read_raw()
    assert (raw["PM10"] == data.PM10_CAP).sum() > 0 and not (clean["PM10"] >= data.PM10_CAP).any()
    assert not (data.quality_control(raw)[0]["CO"] == data.CO_PLACEHOLDER).any()


def test_knot_origins():
    t = pd.DatetimeIndex(["2024-01-01 08:00", "2024-01-01 09:00", "2024-01-01 10:00"])
    # origin = t - 1 h -> 07:00, 08:00, 09:00 local = 00, 01, 02 UTC
    assert list(data.origin_is_knot(t, 1)) == [True, False, False]


def test_nowcast_is_contemporaneous():
    hourly = data.load_hourly()
    X, _ = data.build_features(hourly, 1, "nowcast")
    i = 15000
    assert X["PM10"].iloc[i] == hourly["PM10"].iloc[i]


def test_splits_are_chronological_and_shared():
    hourly = data.load_hourly()
    a = data.make_dataset(hourly, 1, "forecast")
    b = data.make_dataset(hourly, 24, "forecast")
    for ds in (a, b):
        t = ds["times"]
        assert t[ds["part"] == "train"].max() < t[ds["part"] == "val"].min()
        assert t[ds["part"] == "val"].max() < t[ds["part"] == "test"].min()
    assert a["times"][a["part"] == "test"].min() == b["times"][b["part"] == "test"].min()


def test_dm_and_holm():
    rng = np.random.default_rng(1)
    e = rng.normal(size=2000)
    assert stats.dm_test(e, e)["p"] == 1.0
    worse = stats.dm_test(2 * e, e)
    assert worse["stat"] > 0 and worse["p"] < 1e-6
    adj = stats.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(2)
    y, p = rng.normal(size=500), rng.normal(size=500)
    idx = stats.block_bootstrap_indices(500, block=24, reps=500)
    lo, hi = stats.rmse_ci(y, p, idx)
    r = math.sqrt(np.mean((y - p) ** 2))
    assert lo < r < hi


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
