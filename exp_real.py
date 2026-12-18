"""Least-squares fitting on the 7 benchmarks: accuracy, equivalences, diagnostics.

    python exp_real.py --data ./dataset --out ./results
    python exp_real.py --data ./dataset --datasets ETTh1 --horizons 96 --stride 4     # quick check
    OMP_NUM_THREADS=1 python exp_real.py --data ./dataset --jobs 6 --device cuda      # faster
    python exp_real.py --data ./dataset --models "KL-SF-R1"      # update only these rows

Writes acc.csv (val / test MSE), history.csv (per iteration), equiv.csv (Cor. matched / swift),
diag_models.csv (leakage, dispersion, Kronecker errors) and log.txt.
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd

import config
import data
import e2e_config as ec
import models as md
import models_ext as mx
import operators as op
from progress import Log, bar

JOBS = 1          # ridge strengths fitted in parallel (--jobs)
log = print
_FIT = None


# ================================================================ models
EXTRA = False      # --extra: also fit the extra / legacy variants


def model_zoo(name, L, H, w):
    """Models fitted by least squares. Period models use the released SparseTSF period
    (w_released); the daily period w is used for the diagnostics."""
    cfg = config.DATASETS[name]
    wm = cfg["w_released"]
    assert wm == ec.KLSF_W[name]
    kappa = config.SWIFT_KAPPA[name].get(H, config.SWIFT_KAPPA[name][96])
    zoo = {
        # references
        "SparseTSF core":          lambda m, a, cb: md.klsf(m, L, H, wm, a, mode="core", callback=cb),
        "SparseTSF":               lambda m, a, cb: md.sparsetsf(m, L, H, wm, a, callback=cb),
        "SWIFT core":              lambda m, a, cb: md.swift(m, L, H, 0, a, callback=cb),
        "SWIFT-Linear":            lambda m, a, cb: md.swift(m, L, H, kappa, a, callback=cb),
        "Per-phase (no sharing)":  lambda m, a, cb: md.per_phase(m, L, H, wm, a),
        "Dense reference":         lambda m, a, cb: md.dense(m, a, -(-H // w) * w, H),
        # KL-SF main variants (K axis)
        "KL-SF-B":                 lambda m, a, cb: mx.broadcast(m, L, H, wm, a, callback=cb),
        "KL-SF-B +ST":             lambda m, a, cb: mx.broadcast(m, L, H, wm, a, conv=True, callback=cb),
        "KL-SF-K2":                lambda m, a, cb: mx.kterm(m, L, H, wm, a, 2, callback=cb),
        "KL-SF-K8":                lambda m, a, cb: mx.kterm_lowrank(m, L, H, 4, a, 8, callback=cb),
        # ablation (G axis, K = 1)
        "KL-SF-banded":            lambda m, a, cb: md.klsf(m, L, H, wm, a, mode="banded", callback=cb),
        "KL-SF-R1":                lambda m, a, cb: md.klsf(m, L, H, wm, a, mode="lowrank", k=1, callback=cb),
        "KL-SF-full":              lambda m, a, cb: md.klsf(m, L, H, wm, a, mode="full", callback=cb),
    }
    if wm != w:                     # SparseTSF at the daily period (theory: few points per phase)
        zoo["SparseTSF (w=%d)" % w] = lambda m, a, cb: md.sparsetsf(m, L, H, w, a, callback=cb)
    if EXTRA:
        zoo["KL-SF-R2"] = lambda m, a, cb: md.klsf(m, L, H, wm, a, mode="lowrank", k=config.LOWRANK_K, callback=cb)
        zoo["KL-SF-K4w4"] = lambda m, a, cb: mx.kterm(m, L, H, 4, a, 4, callback=cb)
        if cfg["kron"]:
            zoo["KL-SF-Kron"] = lambda m, a, cb: md.klsf(m, L, H, w, a, mode="kron", kron=cfg["kron"], callback=cb)
    return zoo


def _fit_one(job):
    """Fit one (model, alpha); records train/val MSE after every ALS sweep."""
    fit, mom_tr, mom_va, H, label, show = _FIT
    a = job
    trace = []
    pb = bar(total=200, desc=f"{label} alpha={a:.0e}", unit="sweep", leave=False) if show else None

    def cb(sweep, A, obj):
        tr = data.mse_from_moments(A, mom_tr, H)
        va = data.mse_from_moments(A, mom_va, H)
        trace.append(dict(sweep=sweep, train_mse=tr, val_mse=va, objective=obj))
        if pb is not None:
            pb.update(1)
            pb.set_postfix_str(f"train={tr:.4f} val={va:.4f}")

    t = time.time()
    res = fit(mom_tr, a, cb)
    if pb is not None:
        pb.close()
    res.update(alpha=a, sec=time.time() - t, trace=trace,
               train_mse=data.mse_from_moments(res["A"], mom_tr, H),
               val_mse=data.mse_from_moments(res["A"], mom_va, H))
    return res


def select(fit, mom_tr, mom_va, H, label):
    """Fit every ridge strength; keep the best validation MSE (in parallel with --jobs)."""
    global _FIT
    _FIT = (fit, mom_tr, mom_va, H, label, JOBS == 1)
    alphas = config.ALPHAS
    if JOBS > 1:
        with mp.get_context("fork").Pool(min(JOBS, len(alphas))) as pool:
            fits = list(bar(pool.imap(_fit_one, alphas), total=len(alphas), desc=label, unit="alpha", leave=False))
    else:
        fits = [_fit_one(a) for a in alphas]
    for r in fits:
        note = "  (max iterations reached, not converged to tol)" if len(r["trace"]) >= 200 else ""
        log(f"      alpha={r['alpha']:.0e}  iters={max(len(r['trace']), 1):3d}  "
            f"train MSE={r['train_mse']:.4f}  val MSE={r['val_mse']:.4f}  ({r['sec']:.1f}s){note}")
    return min(fits, key=lambda r: r["val_mse"]), fits


# ================================================================ reporting
def describe_dataset(name, splits, data_dir):
    cfg = config.DATASETS[name]
    C = splits["train"].shape[0]
    T = len(pd.read_csv(os.path.join(data_dir, cfg["file"]), usecols=[0]))
    b1, b2 = data.borders(cfg["split"], T, config.L)
    log("=" * 96)
    log(f"Dataset {name}: file {cfg['file']}, {T} time steps, {C} channels, daily period w = {cfg['w']}, "
        f"split '{cfg['split']}'")
    for i, k in enumerate(["train", "val", "test"]):
        log(f"   {k:5s}: rows [{b1[i]:6d}, {b2[i]:6d})  ->  {splits[k].shape[1]:6d} steps"
            + (f" (starts L = {config.L} steps before the border, as in the original loader)" if i else ""))
    log(f"   scaling: StandardScaler fitted on the train rows; window-mean removal; channel independence")


def describe_setting(name, H, mom_tr, mom_va, mom_te, C):
    w = config.DATASETS[name]["w"]
    L = config.L
    Lp, Hx = (L // w) * w, -(-H // w) * w
    log("-" * 96)
    log(f"{name}  look-back L = {L}  horizon H = {H}  period w = {w}  "
        f"(period models use the last L' = {Lp} steps, n = {Lp // w}; predict Hx = {Hx} steps, r = {Hx // w}, "
        f"then crop to H)")
    for k, m in [("train", mom_tr), ("val", mom_va), ("test", mom_te)]:
        log(f"   {k:5s}: {m['N'] // C:6d} windows x {C} channels = {m['N']:9d} samples"
            + ("  (target length Hx for training)" if k == "train" and Hx != H else ""))


def run_setting(name, splits, H, stride, with_mae=True, only=None):
    L, w = config.L, config.DATASETS[name]["w"]
    C = splits["train"].shape[0]
    Hx = -(-H // w) * w
    t = time.time()
    mom_tr = data.moments(splits["train"], L, Ht=Hx, H_eval=H, stride=stride, desc=f"moments train H={H}")
    mom_va = data.moments(splits["val"], L, Ht=H, desc=f"moments val   H={H}")
    mom_te = data.moments(splits["test"], L, Ht=H, desc=f"moments test  H={H}")
    describe_setting(name, H, mom_tr, mom_va, mom_te, C)
    log(f"   window moments computed in {time.time() - t:.1f}s on {config.DEVICE}")
    rows, hist, fitted = [], [], {}
    zoo = model_zoo(name, L, H, w)
    if only:
        zoo = {m: f for m, f in zoo.items() if m in only}
    for mname, fit in zoo.items():
        log(f"   [{mname}]")
        res, fits = select(fit, mom_tr, mom_va, H, f"{name} H={H} {mname}")
        res["test_mse"] = data.mse_from_moments(res["A"], mom_te, H)
        res["test_mae"] = data.mae(res["A"], splits["test"], L, H) if with_mae else np.nan
        fitted[mname] = res
        log(f"      -> chosen alpha={res['alpha']:.0e}: params={res['params']}  "
            f"val MSE={res['val_mse']:.4f}  test MSE={res['test_mse']:.4f}  test MAE={res['test_mae']:.4f}")
        rows.append(dict(dataset=name, H=H, w=w, w_model=config.DATASETS[name]["w_released"], model=mname, params=res["params"], alpha=res["alpha"],
                         sweeps=max(len(res["trace"]), 1), train_mse=res["train_mse"], val_mse=res["val_mse"],
                         test_mse=res["test_mse"], test_mae=res["test_mae"], sec=round(sum(f["sec"] for f in fits), 1)))
        for f in fits:
            hist += [dict(dataset=name, H=H, model=mname, alpha=f["alpha"], **h) for h in f["trace"]]

    tab = pd.DataFrame(rows)[["model", "params", "alpha", "sweeps", "val_mse", "test_mse", "test_mae"]]
    tab["<=1e3"] = np.where(tab.params <= 1000, "yes", "")
    tab["alpha"] = tab.alpha.map(lambda v: f"{v:.0e}")
    log(f"   Results {name} H={H} (sorted by test MSE):")
    log("\n".join("      " + l for l in tab.sort_values("test_mse").to_string(index=False, float_format="%.4f").split("\n")))

    if "SparseTSF core" not in fitted:                    # --models without the core: no equivalences
        return rows, hist, None, fitted
    # Corollaries matched / swift at the ridge strength chosen for the SparseTSF core
    a0 = fitted["SparseTSF core"]["alpha"]
    core = md.klsf(mom_tr, L, H, w, a0, mode="core")["A"]
    t_ = lambda A: data.mse_from_moments(A, mom_te, H)
    equiv = dict(dataset=name, H=H,
                 dct=abs(t_(md.matched(mom_tr, L, H, w, a0, op.dct_matrix(w))["A"]) - t_(core)),
                 klt=abs(t_(md.matched(mom_tr, L, H, w, a0, md.klt_matrix(mom_tr, L, w))["A"]) - t_(core)),
                 swift=abs(t_(md.swift(mom_tr, L, H, 0, a0)["A"]) - t_(md.klsf(mom_tr, L, H, 2, a0, mode="core")["A"])))
    log(f"   Equivalences (|test MSE difference|): DCT {equiv['dct']:.1e}  KLT {equiv['klt']:.1e}  "
        f"SWIFT core vs SparseTSF core w=2 {equiv['swift']:.1e}")
    return rows, hist, equiv, fitted


def diagnostics(name, fitted, w, H=None):
    """Thm leak / Thm kron on every fitted matrix. Period-based models use the last
    floor(L/w) w steps; 'outside' is the energy on the older steps (ETTm only)."""
    L = config.L
    Lp = (L // w) * w
    out = []
    for mname, res in fitted.items():
        A = res["A"]
        if A.shape[0] % w:
            continue
        energy = (A ** 2).sum()
        Ac = A[:, L - Lp:]
        leak, disp, _ = op.leakage_dispersion(Ac, w)
        out.append(dict(dataset=name, H=H if H is not None else A.shape[0], Hd=A.shape[0], model=mname, w=w,
                        leakage=leak / energy, dispersion=disp / energy,
                        FP_error=(leak + disp) / energy,
                        kron_K1=op.kron_error(Ac, w, 1) / energy, kron_K2=op.kron_error(Ac, w, 2) / energy,
                        outside=((A[:, :L - Lp]) ** 2).sum() / energy))
    d = pd.DataFrame(out)
    log(f"   Diagnostics {name} H={H} (fractions of ||A||_F^2):")
    log("\n".join("      " + l for l in d.drop(columns=["dataset", "w", "H", "Hd"]).to_string(index=False, float_format="%.3f").split("\n")))
    return out


# ================================================================ output
def save(rows, path, keys):
    """Write rows; rows already in the file with the same keys are replaced, the others kept
    (so a run with --models only updates those models)."""
    new = pd.DataFrame(rows)
    if os.path.exists(path) and len(new):
        old = pd.read_csv(path)
        if set(keys) <= set(old.columns):
            k_new = set(map(tuple, new[keys].astype(str).values))
            old = old[[tuple(v) not in k_new for v in old[keys].astype(str).values]]
            new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


# ================================================================ main
def main():
    global JOBS, log, EXTRA
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="*", default=list(config.DATASETS))
    ap.add_argument("--horizons", nargs="*", type=int, default=config.HORIZONS)
    ap.add_argument("--stride", type=int, default=1, help="training-window stride (1 = all windows)")
    ap.add_argument("--no-mae", action="store_true")
    ap.add_argument("--extra", action="store_true", help="also fit KL-SF-R2, KL-SF-K4w4, KL-SF-Kron")
    ap.add_argument("--models", nargs="*", default=None,
                    help="fit only these models (names as in acc.csv); results are merged into the existing files")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (window moments and MAE with PyTorch)")
    ap.add_argument("--jobs", type=int, default=1, help="ridge strengths fitted in parallel (<= 6)")
    ap.add_argument("--rows", type=int, default=config.ROWS,
                    help="samples per block when summing the window moments; lower it if RAM/GPU memory "
                         "is short (memory and speed only, the results do not change)")
    ap.add_argument("--diag-all-horizons", action="store_true",
                    help="diagnostics at every horizon of --horizons (rounded up to whole daily cycles), "
                         "not only at the shortest one; rows of diag_models.csv carry H and Hd")
    ap.add_argument("--diag-only", action="store_true",
                    help="only the diagnostics: fit at the diagnostic horizons, do not write acc/history/equiv")
    a = ap.parse_args()
    config.DEVICE, JOBS, config.ROWS, EXTRA = a.device, a.jobs, a.rows, a.extra
    os.makedirs(a.out, exist_ok=True)
    log = Log(f"{a.out}/log.txt")
    log(f"Run {time.strftime('%Y-%m-%d %H:%M')}  datasets={a.datasets}  horizons={a.horizons}  L={config.L}  "
        f"train stride={a.stride}  ridge grid={config.ALPHAS}  device={a.device}  jobs={a.jobs}  rows={a.rows}"
        + (f"  models={a.models}" if a.models else ""))
    acc, hist, eq, diag = [], [], [], []
    for name in a.datasets:
        splits = data.load(name, a.data)
        describe_dataset(name, splits, a.data)
        w = config.DATASETS[name]["w"]
        # diagnostic horizons: whole numbers of daily cycles; by default only the shortest one >= 96
        dh = sorted({-(-H // w) * w for H in a.horizons}) if a.diag_all_horizons else [-(-96 // w) * w]
        Hsrc = {-(-H // w) * w: H for H in sorted(a.horizons, reverse=True)}   # Hd -> forecasting H
        fitted_d = {}
        if not a.diag_only:
            for H in a.horizons:
                rows, h, equiv, fitted = run_setting(name, splits, H, a.stride, not a.no_mae, a.models)
                acc += rows; hist += h
                if equiv is not None:
                    eq.append(equiv)
                if H in dh:
                    fitted_d[H] = fitted
                save(rows, f"{a.out}/acc.csv", ["dataset", "H", "model"])
                save(h, f"{a.out}/history.csv", ["dataset", "H", "model"])
                if equiv is not None:
                    save([equiv], f"{a.out}/equiv.csv", ["dataset", "H"])
        for Hd in dh:
            if Hd not in fitted_d:
                log(f"   {name}: fit at H={Hd} for the diagnostics")
                _, _, _, fitted_d[Hd] = run_setting(name, splits, Hd, a.stride, with_mae=False, only=a.models)
            d = diagnostics(name, fitted_d[Hd], w, H=Hsrc.get(Hd, Hd))
            diag += d
            save(d, f"{a.out}/diag_models.csv", ["dataset", "H", "model"])
            fitted_d[Hd] = None                         # free memory
    log("done")


if __name__ == "__main__":
    main()
