# KL-SF: Expressivity of Lightweight Decompose-and-Share Forecasters

Code for "Expressivity of Lightweight Decompose-and-Share Time-Series Forecasters: From Error
Analysis to Kronecker Lifting". Every linear model in the paper is a matrix
`A = S (I_M kron W) E` on the mean-removed window. KL-SF keeps one shared predictor `W` and
learns a phase coupling `G`: `A = P_out^T (sum_l G_l kron W_l) P_in`.

## Setup

```bash
pip install "numpy<2" pandas scipy scikit-learn tqdm matplotlib PyWavelets
pip install torch pytorch_wavelets==1.3.0 einops
python download_data.py          # 7 CSV files -> ./dataset
```

`original/` holds the files needed from the official repositories (see Third-party code).

## Two protocols

| | Least-squares fitting | End-to-end training |
|---|---|---|
| Script | `exp_real.py` | `e2e_train.py` |
| Fitting | ridge in closed form (baselines), ALS (KL-SF) | Adam, released training loop |
| Settings | same ridge grid for all models, chosen on validation | lr, batch, kappa, dropout, RevIN of the released scripts; 30 epochs, patience 5 |
| Seeds | fixed (deterministic) | 2023-2027 |
| Datasets | 7 (28 settings) | 6 in the paper, without Traffic (24 settings) |

## Models

Two tracks: **A** = pure DSF models (baseline extras switched off), **B** = full components.

| Cell | Track A | Track B |
|---|---|---|
| S (SparseTSF budget) | `KL-SF-B` vs `SparseTSF core` | `KL-SF-B +ST` vs `SparseTSF` |
| W (SWIFT budget) | `KL-SF-K8` vs `SWIFT core` | `KL-SF-K8 +SW` vs `SWIFT-Linear` |
| light (smaller) | `KL-SF-K2` vs both cores | `KL-SF-K2 +SW` vs `SparseTSF`, `SWIFT-Linear` |

- `KL-SF-B`: broadcast coupling `G = cI + 1v^T`, 1 term. `KL-SF-K2`: 2 terms, full `G`.
  `KL-SF-K8`: 8 terms at `w = 4`, full `G`, rank-`q` predictors.
- `+ST`: SparseTSF conv. `+SW`: SWIFT bias, RevIN, dropout, lr and batch.
- Ablation (track A, `K = 1`): `KL-SF-banded`, `KL-SF-R1`, `KL-SF-full`; least-squares fitting
  also has `Per-phase` (no sharing) and `Dense reference`.
- Nonlinear reference: `SWIFT-MLP`. Lists are in `e2e_config.py`.

## Run everything

```bash
python run_all.py                     # tests, synthetic, least-squares fitting, end-to-end, tables
python run_all.py --skip-e2e          # least-squares fitting only
python run_all.py --skip-exact        # end-to-end only
python run_all.py --datasets ETTh1 --seeds 2023
```

`run_all.py` does not run the reference forecasters, latency or screening (commands below).
Its end-to-end step also covers Traffic, which the paper omits.

## Experiments by paper section

| Paper | Command | Output |
|---|---|---|
| E1: persistence, synthetic S1-S3 (Table synthetic) | `python exp_synth.py --out results/synth` | `results/synth/*.csv` |
| E1: equivalences (Cor. matched, Cor. swift) | `python exp_real.py --data ./dataset --out results/<ds> --datasets <ds>` | `equiv.csv` |
| E2: leakage and dispersion (Fig. diag, Tables diagH, diagmodels) | `exp_real.py` as above; all horizons: add `--diag-only --diag-all-horizons`, then `python diag_summary.py <out>/diag_models.csv` | `diag_models.csv`, `diag_by_H.csv` |
| E3: track A, least squares (Tables accA, cells, perH, params) | `exp_real.py`, then `python make_tables.py --res results/all` | `acc.csv`, LaTeX |
| E3: track A, end-to-end (Tables e2eA, e2ecmp) | `python e2e_train.py --data ./dataset --out results_e2e --datasets ETTh1 ETTh2 ETTm1 ETTm2 Weather Electricity`, then `python e2e_tables.py --res results_e2e` | `e2e.csv`, `e2e_tracks.csv` |
| E4: track B (Tables e2eB, valtest) | same `e2e_train.py` run (track B models are in the default list) | `e2e.csv` (val and test MSE) |
| Ablation (Tables abl, ablcmp) | same `exp_real.py` and `e2e_train.py` runs | `make_tables.py`, `e2e_tables.py` |
| E5: DLinear, FITS, CycleNet, PatchTST (Tables sota, sotacmp, sotaH, Fig. sota) | `python sota_train.py --data ./dataset --out results_sota`, then `python sota_tables.py` and `python plot_sota.py` | `sota.csv`, LaTeX, `fig_sota.pdf` |
| Cost: latency, MACs, time per epoch (Fig. latency, Tables latency, cost) | `python latency.py --threads 1`, then `python sota_tables.py --latency results_latency/latency.csv`, `python plot_latency.py`; MACs and time per epoch are in `e2e.csv` | `latency.csv`, `fig_latency.pdf` |
| Selection of KL-SF variants (validation only) | `python screen_klsf.py --data ./dataset` | `results_screen/` |

Useful options: `exp_real.py --jobs 6 --device cuda` (faster), `--models "KL-SF-K8"` (update only
these rows), `--horizons 96 --stride 4` (quick check). `e2e_train.py` and `sota_train.py` skip
finished runs, so an interrupted run is resumed by repeating the command.

## Tests

```bash
python tests.py                          # theory: Thm leak, Thm kron, Cor. matched / swift, ALS
python tests_data.py --data ./dataset    # windows, moments, splits
python tests_e2e.py --data ./dataset     # KL-SF modules = their matrices, builders, training
python tests_klsf.py                     # tracks, budgets, '+SW' extras
python verify_original.py --data ./dataset   # matrices and data = original modules
```

## Files

| File | Content |
|---|---|
| `config.py`, `data.py`, `download_data.py` | settings, data pipeline, data download |
| `operators.py`, `models.py`, `models_ext.py` | DSF matrices, diagnostics, least-squares fitting (ALS) |
| `exp_synth.py`, `exp_real.py`, `exp_ext.py` | synthetic, real benchmarks, exploratory variants |
| `e2e_config.py`, `e2e_klsf.py`, `e2e_models.py`, `e2e_train.py` | end-to-end settings, KL-SF modules, builders, training |
| `sota_config.py`, `sota_models.py`, `sota_train.py` | reference forecasters |
| `latency.py`, `screen_klsf.py` | CPU latency, selection of variants |
| `make_tables.py`, `e2e_tables.py`, `sota_tables.py`, `diag_summary.py` | tables |
| `plot_diag.py`, `plot_sota.py`, `plot_latency.py`, `plot_history.py` | figures |
| `run_all.py`, `progress.py` | full pipeline, progress bars and logs |
| `tests*.py`, `verify_original.py` | checks |

## Third-party code

`original/` keeps only the files used by this code, unchanged, with the LICENSE of each repository.
Model files are imported directly; `run*.py` and `.sh` files are read only for their settings.

| Folder | Repository | Commit |
|---|---|---|
| `SparseTSF` | https://github.com/lss-1138/SparseTSF | 956823c |
| `SWIFT` | https://github.com/LancelotXWX/SWIFT | f1f4be7 |
| `LTSF-Linear` (DLinear) | https://github.com/cure-lab/LTSF-Linear | 0c11366 |
| `FITS` | https://github.com/VEWOXIC/FITS | d040bb0 |
| `CycleNet` | https://github.com/ACAT-SCUT/CycleNet | d807e51 |
| `PatchTST` | https://github.com/yuqinie98/PatchTST | 204c21e |

SWIFT has no license. Its files are included only to reproduce the experiments; all rights remain
with its authors.

## Hardware

End-to-end runs: one RTX 3060 Ti. Latency: one thread of an Intel Core i7-12700F.
