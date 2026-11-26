"""Run one experiment block and store forecasts + metadata.

Examples
  python -m src.run --setting forecast --horizon 1 --seeds 0 1 2 3 4
  python -m src.run --setting forecast --horizon 1 --cv --seeds 0
  python -m src.run --setting forecast --horizon 1 --eml-depths 2 4 --models EML-pure EML-hybrid
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import data, models
from .eml import EMLTree  # noqa: F401  (import check)

OUT = data.ROOT / "outputs"


def _scale(D, clip=True):
    """Standardise features, sequences and target with statistics of the training block only.

    clip=True additionally clips every standardised input to its training-block range, so that no
    model sees covariate values outside the range it was fitted on (the target is never clipped).
    """
    tr = D["part_tr"]
    mu, sd = D["X"][tr].mean(0), D["X"][tr].std(0)
    sd[sd == 0] = 1.0
    ymu, ysd = D["y"][tr].mean(), D["y"][tr].std()
    S = D["seq"]
    smu = S[tr].reshape(-1, S.shape[2]).mean(0)
    ssd = S[tr].reshape(-1, S.shape[2]).std(0)
    ssd[ssd == 0] = 1.0
    Xs, Ss, ys = (D["X"] - mu) / sd, (S - smu) / ssd, (D["y"] - ymu) / ysd
    if clip:
        Xs = np.clip(Xs, Xs[tr].min(0), Xs[tr].max(0))
        flat = Ss[tr].reshape(-1, S.shape[2])
        Ss = np.clip(Ss, flat.min(0), flat.max(0))
    out = {"feature_names": D["feature_names"], "y_mu": ymu, "y_sd": ysd}
    for key, mask in (("tr", D["part_tr"]), ("va", D["part_va"]), ("te", D["part_te"])):
        out[f"X{key}"] = Xs[mask].astype(np.float32)
        out[f"S{key}"] = Ss[mask].astype(np.float32)
        out[f"y{key}"] = ys[mask].astype(np.float32)
    for key, mask in (("val", D["part_va"]), ("test", D["part_te"])):
        out[f"pers_{key}"] = (D["persistence"][mask] - ymu) / ysd
        out[f"seas_{key}"] = (D["seasonal"][mask] - ymu) / ysd
    return out


def _blocks(ds, cv):
    """Yield (name, masks) for the main split or for 5 expanding-window folds."""
    n = len(ds["y"])
    if not cv:
        yield "main", ds["part"] == "train", ds["part"] == "val", ds["part"] == "test"
        return
    edges = np.linspace(0, n, 7).astype(int)          # 6 equal chunks -> 5 folds
    for k in range(1, 6):
        fit_end, test_end = edges[k], edges[k + 1]
        val_start = int(fit_end * 0.85)
        idx = np.arange(n)
        yield f"fold{k}", idx < val_start, (idx >= val_start) & (idx < fit_end), (idx >= fit_end) & (idx < test_end)


def run(setting, horizon, seeds, names, cv, eml_depths, tag, threads, clip=True, covariates=data.DEFAULT_COVARIATES):
    torch.set_num_threads(threads)
    models.N_JOBS = threads
    hourly = data.load_hourly()
    ds = data.make_dataset(hourly, horizon, setting, covariates)
    registry = dict(models.REGISTRY)
    if eml_depths:
        registry = {}
        for d in eml_depths:
            registry[f"EML-hybrid-d{d}"] = models.make_eml(d, True)
            registry[f"EML-pure-d{d}"] = models.make_eml(d, False, snap=True)
        names = [n for n in registry if any(n.startswith(m) for m in names)] if names else list(registry)
    names = names or list(registry)
    out_dir = OUT / (tag or f"{setting}_h{horizon}{'_cv' if cv else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)
    preds, meta = {}, {"setting": setting, "horizon": horizon, "seeds": seeds, "clip": clip,
                       "covariates": covariates, "features": ds["feature_names"], "blocks": {}}
    for block, tr, va, te in _blocks(ds, cv):
        D = _scale({**ds, "part_tr": tr, "part_va": va, "part_te": te}, clip=clip)
        preds[f"{block}|y"] = ds["y"][te]
        preds[f"{block}|time"] = ds["times"][te].astype("datetime64[s]").astype(np.int64)
        meta["blocks"][block] = {"n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
                                 "test_start": str(ds["times"][te][0]), "test_end": str(ds["times"][te][-1]),
                                 "train_start": str(ds["times"][tr][0]), "models": {}}
        for name in names:
            fn = registry[name]
            run_seeds = seeds if (name in models.STOCHASTIC or name.startswith("EML")) else seeds[:1]
            for seed in run_seeds:
                t0 = time.time()
                res = fn(D, seed)
                secs = time.time() - t0
                entries = res if "soft" in res else {"": res}
                for suffix, r in entries.items():
                    label = name if suffix in ("", "soft") else f"{name} (snapped)"
                    key = f"{block}|{label}|{seed}"
                    preds[key] = r["test"] * D["y_sd"] + D["y_mu"]
                    preds[key + "|val"] = r["val"] * D["y_sd"] + D["y_mu"]
                    # log validation (not test) error while fitting
                    rmse = float(np.sqrt(np.mean((preds[key + "|val"] - ds["y"][va]) ** 2)))
                    info = {k: v for k, v in r["info"].items()}
                    info["seconds_total"] = secs
                    meta["blocks"][block]["models"].setdefault(label, {})[str(seed)] = info
                    print(f"[{setting} h={horizon} {block}] {label:28s} seed={seed} val RMSE={rmse:7.3f} ({secs:6.1f}s)",
                          flush=True)
        np.savez_compressed(out_dir / "preds.npz", **preds)
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    print(f"saved -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="forecast", choices=["forecast", "nowcast"])
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--eml-depths", type=int, nargs="*", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--covariates", default=data.DEFAULT_COVARIATES, choices=list(data.COVARIATE_SETS))
    ap.add_argument("--no-clip", action="store_true", help="do not clip inputs to the training range")
    a = ap.parse_args()
    run(a.setting, a.horizon, a.seeds, a.models, a.cv, a.eml_depths, a.tag, a.threads, clip=not a.no_clip, covariates=a.covariates)


if __name__ == "__main__":
    main()
