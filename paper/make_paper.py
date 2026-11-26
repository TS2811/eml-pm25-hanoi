"""Render the manuscript from outputs/analysis/numbers.json and print it to PDF with headless Chrome/Edge.

python paper/make_paper.py        (English: paper.html / paper.pdf)
python paper/make_paper.py th     (Thai: paper_th.html / paper_th.pdf, from template_th.html.j2 and sections_th/)
All result numbers in the text come from numbers.json, so the paper cannot drift from the results (a few
data-description values quoted from the raw files are written directly in the templates).
"""
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from src.data import FEATURES  # noqa: E402
from refs import REFS  # noqa: E402

BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "google-chrome", "chromium", "msedge"]


def by_model(records):
    return {r["model"]: r for r in records}


def f(x, d=2):
    return f"{x:.{d}f}".replace("-", "−")  # typographic minus


def pm(row, key, d=2):
    sd = row.get(key + "_sd", 0.0)
    return (f"{row[key]:.{d}f}" + (f" ± {sd:.{d}f}" if row.get("n_seeds", 1) > 1 else "")).replace("-", "−")


def pval(p):
    return "&lt; 0.001" if p < 0.001 else f"{p:.3f}"


def main(lang="en"):
    N = json.loads((ROOT / "outputs" / "analysis" / "numbers.json").read_text())
    env = Environment(loader=FileSystemLoader(HERE), undefined=StrictUndefined, autoescape=False)
    env.filters.update(f=f, pm=pm, pval=pval, extract=lambda key, container: container[key])
    order = []

    def cite(*keys):
        nums = []
        for k in keys:
            if k not in REFS:
                raise KeyError(f"unknown reference {k}")
            if k not in order:
                order.append(k)
            nums.append(order.index(k) + 1)
        return "[" + ",".join(f'<a href="#ref-{n}">{n}</a>' for n in nums) + "]"

    def bibliography():
        return "\n".join(f'<li id="ref-{i}" value="{i}">{REFS[k]}</li>' for i, k in enumerate(order, 1))

    ctx = {"N": N, "FEATURES": FEATURES, "cite": cite, "bibliography": bibliography,
           "build_date": datetime.date.today().strftime("%d %B %Y")}
    for h in (1, 6, 24):
        if f"h{h}" in N:
            ctx[f"M{h}"] = by_model(N[f"h{h}"]["metrics"])
            ctx[f"G{h}"] = by_model(N[f"h{h}"]["regime"])
    ctx["MODELS"] = ["Persistence", "Seasonal naive", "Linear", "Ridge", "Random Forest", "XGBoost", "LightGBM",
                     "MLP", "LSTM", "Linear (Adam)", "MLP-hybrid", "EML-hybrid", "EML-pure", "EML-pos",
                     "EML-pure (snapped)", "EML-pos (snapped)"]
    for tag, key in (("forecast_h1_allcov", "ALL"), ("forecast_h1_allcov_noclip", "NOCLIP")):
        if tag in N:
            ctx[key] = by_model(N[tag]["metrics"])
    if "nowcast_h1" in N:
        ctx["NOW"] = by_model(N["nowcast_h1"]["metrics"])
    if "cv_h1" in N:
        ctx["CV"] = by_model(N["cv_h1"]["table"])
    if "eml_depth_h1" in N:
        ctx["DEP"] = by_model(N["eml_depth_h1"]["metrics"])
    def dm(h, a, b, kind="dm", block=None):
        """DM result of model a vs model b (positive stat: a has the larger loss)."""
        table = (N[block] if block else N[f"h{h}"])[kind]
        if f"{a} vs {b}" in table:
            r = dict(table[f"{a} vs {b}"])
        else:
            r = dict(table[f"{b} vs {a}"])
            r["stat"] = -r["stat"]
        return r

    def snap_best(h, model="EML-pure (snapped)"):
        """Snapped formula of the seed with the lowest validation MSE (selection never uses the test set)."""
        E = N[f"h{h}"]["eml"][model]
        seed = min(E, key=lambda k: E[k]["val_mse_snapped"])
        return {"seed": seed, **E[seed], "rmse": N[f"h{h}"]["seed_rmse"][model][seed]}

    def mean_of(h, model, key, sub=None):
        vals = [v[key] if sub is None else v[key][sub] for v in N[f"h{h}"]["eml"][model].values()]
        return sum(vals) / len(vals)

    def sub_row(h, model):
        return {r["model"]: r for r in N[f"h{h}"]["subsets"]}[model]

    figs = []

    def fig(key):
        """Figure number by order of first mention."""
        if key not in figs:
            figs.append(key)
        return figs.index(key) + 1

    def profile():
        """Key points of the 1-h snapped formula's response to origin PM2.5 (dry hour, other inputs at medians)."""
        p = N["h1"]["formula"]["profile"]
        g, f_, c = p["pm25"], p["forecast"], p["clamped"]
        at = lambda v: f_[min(range(len(g)), key=lambda i: abs(g[i] - v))]  # noqa: E731
        first_clamp = next(g[i] for i in range(len(g)) if c[i])
        top = max(f_)
        plateau = next(g[i] for i in range(len(g)) if f_[i] >= top - 0.05)
        return {"f10": at(10), "f80": at(80), "before": at(first_clamp - 1), "first_clamp": first_clamp,
                "after": at(first_clamp), "plateau": plateau, "top": top}

    def hp(h, model, key):
        return [v[key] for v in N[f"h{h}"]["hyper"][model].values()]

    def seeds_sig(h, pair, alpha=0.05):
        """Seeds for which the first model of the pair is significantly better (negative DM) after Holm."""
        rows = N[f"h{h}"]["seed_holm"][pair]
        return [r["seed"] for r in rows if r["p_holm"] < alpha and r["stat"] < 0]

    def ridge_seeds(h, model):
        """Number of seeds for which the model is significantly better than ridge in the post hoc family."""
        return sum(1 for r in N[f"h{h}"]["vs_ridge"][model]["seeds"] if r["p_holm"] < 0.05 and r["dm"] < 0)

    def grid_detect(detectable=True):
        E = N["h1"]["grid"]["dm"]["effect"]
        return [m for m in SOFT + ["EML-pure"] if (E[m]["hi"] < 0) == detectable]

    def ep_range(h, model):
        v = N[f"h{h}"]["epochs_to_min"][model]
        return min(v), max(v)

    def total_collapse():
        v = N["annealing_only_collapse"].values()
        return sum(a for a, _ in v), sum(b for _, b in v)

    def grid_sig(h, alpha=0.05, adjusted=False):
        key = "p_holm" if adjusted else "p"
        return [m for m, r in N[f"h{h}"]["grid"]["dm"]["sq"].items() if r[key] < alpha and r["stat"] < 0]

    SOFT = ["Linear", "Ridge", "Random Forest", "XGBoost", "LightGBM", "MLP", "LSTM", "Linear (Adam)", "MLP-hybrid",
            "EML-hybrid", "EML-pos"]

    def better_than(h, ref="Persistence", kind="dm", worse=False):
        """Models whose loss differs significantly (Holm, full pairwise family) from ref, in the given direction."""
        out = []
        for m in [r["model"] for r in N[f"h{h}"]["metrics"]]:
            if m in (ref, "Seasonal naive"):
                continue
            r = dm(h, ref, m, kind)
            if r["p_holm"] < 0.05 and ((r["stat"] < 0) if worse else (r["stat"] > 0)):
                out.append(m)
        return out

    def bad_vs_soft(h):
        """Smallest |DM| and largest Holm p between the poor EML models and every soft learned model."""
        bad = ["EML-pure", "EML-pure (snapped)", "EML-pos (snapped)"]
        rs = [dm(h, a, b) for a in bad for b in SOFT]
        return {"min_abs": min(abs(r["stat"]) for r in rs), "max_p": max(r["p_holm"] for r in rs),
                "all_worse": all(r["stat"] > 0 for r in rs)}

    def grid_all(h):
        """True if every soft learned model beats persistence on grid origins under both losses (Holm)."""
        G = N[f"h{h}"]["grid"]["dm"]
        return all(G[k][m]["stat"] < 0 and G[k][m]["p_holm"] < 0.05 for k in ("sq", "abs") for m in SOFT + ["EML-pure"])

    def soft_pairs_sig(h, kind="dm"):
        """Significant (Holm) pairs among the soft learned models."""
        out = []
        for i, a in enumerate(SOFT):
            for b in SOFT[i + 1:]:
                r = dm(h, a, b, kind)
                if r["p_holm"] < 0.05:
                    out.append(f"{a} vs {b}" if r["stat"] > 0 else f"{b} vs {a}")
        return out

    def human(names):
        names = [str(n) for n in names]
        return "none" if not names else names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    def human_th(names):
        names = [str(n) for n in names]
        return "ไม่มี" if not names else names[0] if len(names) == 1 else ", ".join(names[:-1]) + " และ " + names[-1]

    env.filters["human"] = human
    env.filters["human_th"] = human_th
    env.filters["pct"] = lambda x, d=0: f"{100 * x:.{d}f}%"
    d_ = len(FEATURES)
    eff = 3 * 2 * (d_ + 2) + 4 * 2 * (d_ + 1) + 2
    ctx["EFF_PARAMS"] = {"EML-pure": eff, "EML-pos": eff, "EML-hybrid": eff + d_ + 2,
                         "EML-pure (snapped)": 2, "EML-pos (snapped)": 2}
    ctx.update(ridge_seeds=ridge_seeds, grid_detect=grid_detect, ep_range=ep_range)
    ctx.update(dm=dm, snap_best=snap_best, mean_of=mean_of, sub_row=sub_row, fig=fig, profile=profile, hp=hp,
               seeds_sig=seeds_sig, total_collapse=total_collapse, grid_sig=grid_sig, better_than=better_than,
               bad_vs_soft=bad_vs_soft, grid_all=grid_all, SOFT=SOFT,
               soft_pairs_sig=soft_pairs_sig)
    suffix = "" if lang == "en" else f"_{lang}"
    html = env.get_template(f"template{suffix}.html.j2").render(**ctx)
    out = HERE / f"paper{suffix}.html"
    out.write_text(html, encoding="utf-8")
    exe = next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if exe is None:
        print("no Chrome/Edge found; open paper.html and print to PDF manually")
        return
    pdf = HERE / f"paper{suffix}.pdf"
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("wrote", pdf)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "en")
