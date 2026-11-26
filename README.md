# EML trees for hourly PM2.5 forecasting in Hanoi

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24562772.svg)](https://doi.org/10.5281/zenodo.24562772)

Code, data and manuscript for the preprint *Do exp-minus-log (EML) trees help forecast hourly PM2.5? A leakage-aware
benchmark in Hanoi* (Thanawat Srisopa). English: `paper/paper.pdf`; Thai: `paper/paper_th.pdf`.

The preprint is published on Zenodo: https://zenodo.org/records/24562772 (DOI
[10.5281/zenodo.24562772](https://doi.org/10.5281/zenodo.24562772)).

## How to cite

Srisopa, T. (2026). *Do exp-minus-log (EML) trees help forecast hourly PM2.5? A leakage-aware benchmark in Hanoi*
(Version v1) [Preprint]. Zenodo. https://doi.org/10.5281/zenodo.24562772

```bibtex
@misc{srisopa2026eml,
  author    = {Srisopa, Thanawat},
  title     = {Do exp-minus-log ({EML}) trees help forecast hourly {PM2.5}? A leakage-aware benchmark in Hanoi},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1},
  doi       = {10.5281/zenodo.24562772},
  url       = {https://doi.org/10.5281/zenodo.24562772},
  note      = {Preprint}
}
```

The study tests the single binary operator `eml(x, y) = exp(x) - ln(y)` (Odrzywolek 2026, arXiv:2603.21852) as a
trainable symbolic regression model for 1-, 6- and 24-hour-ahead PM2.5 forecasts. It compares EML trees with
persistence, linear models, tree ensembles, an MLP and an LSTM, under a strict forecast-origin information set.

## Layout

| Path | Content |
|---|---|
| `2022.csv` … `2025.csv` | Hourly records for Hanoi from the Kaggle dataset *AQI in Hanoi 2022-2025* by D. D. Phung (MIT licence, see below) |
| `src/data.py` | Loading, quality control, leakage-free features, chronological split |
| `src/eml.py` | Vectorised EML tree, training, hardening and snapping to a closed form |
| `src/models.py` | All benchmark models (fit on training block, tuned on validation block) |
| `src/stats.py` | Metrics, Diebold–Mariano test with HLN correction, Holm adjustment, block bootstrap |
| `src/run.py` | Runs one experiment block and stores every forecast (`outputs/<tag>/preds.npz`, `meta.json`) |
| `src/analyze.py` | Builds all tables, statistical tests, figures and `outputs/analysis/numbers.json` |
| `tests/test_core.py` | Self-checks: EML identities, vectorised vs. recursive tree, no use of post-origin data, QC rules, statistics |
| `scripts/run_all.sh` | Reruns every experiment block used in the paper |
| `scripts/run_emlfix.sh`, `scripts/run_controls.sh` | Reruns added later: straight-through snapping and EML-pos; control models (merged by `src/analyze.py`) |
| `paper/` | Manuscript template (`template.html.j2`, `sections/`), figures, and `make_paper.py` (HTML → PDF) |
| `eml_pm25.py`, `benchmark.py`, `make_notebook.py`, `EML.md` | The author's first implementation and report, kept for reference. Their results are superseded: they used covariates of the target hour (including PM10), see the paper. |

## Reproduce

```bash
pip install -r requirements.txt
python tests/test_core.py          # self-checks (about 1 minute)
bash scripts/run_all.sh            # all experiments, CPU only (2-3 hours on 16 logical cores)
bash scripts/run_emlfix.sh         # EML-pure snapping with straight-through phase, EML-pos (about 30 min)
bash scripts/run_controls.sh       # control models Linear (Adam) and MLP-hybrid (about 15 min)
python -m src.analyze              # tables, tests, figures, numbers.json
python paper/make_paper.py         # paper/paper.html and paper/paper.pdf (needs Chrome or Edge)
python paper/make_paper.py th      # Thai edition: paper/paper_th.html and paper/paper_th.pdf
```

All result numbers in the manuscript are read from `outputs/analysis/numbers.json`, so the text cannot drift from the
results.

## Licence

The code is released under the MIT licence (see `LICENSE`).

## Data licence

The CSV files are redistributed from https://www.kaggle.com/datasets/phungdinhdat/aqi-in-hanoi-2022-2025
(Version 1, released 31 July 2025, downloaded 8 May 2026), which is published under the MIT licence. The dataset card does not state
how the values were produced; the quality-control section of the paper documents the artefacts we found.

## Use of AI

The author conceived the study and designed and wrote the first implementation (`eml_pm25.py`, `benchmark.py`,
`make_notebook.py`): the trainable EML tree, its clamps and hybrid blend, the predictors, the chronological split, the
comparison models, cross-validation and the use of the Diebold–Mariano test, on which the paper builds. Claude
(Anthropic, Claude Opus 5.5 via Claude Code) audited it and found the information leakage and other errors, proposed
most of the methodological changes, wrote the revised code in `src/`, `tests/`, `scripts/` and `paper/`, ran the
experiments and drafted the manuscript, as stated in the paper's declaration.
