"""Exploratory variants of models_ext.py (least-squares fitting, ETT datasets).

    python exp_ext.py --data ./dataset --out results_ext --jobs 2
"""
import argparse
import os

import numpy as np
import pandas as pd

import config
import data
import exp_real as er
import models as md
import models_ext as mx


def zoo(name, L, H, w):
    z = {
        "SparseTSF core": lambda m, a, cb: md.klsf(m, L, H, w, a, mode="core", callback=cb),
        "KL-SF broadcast": lambda m, a, cb: mx.broadcast(m, L, H, w, a, callback=cb),
        "KL-SF broadcast +ST": lambda m, a, cb: mx.broadcast(m, L, H, w, a, conv=True, callback=cb),
        "KL-SF w=4 K=4 (SWIFT budget)": lambda m, a, cb: mx.kterm(m, L, H, 4, a, 4, callback=cb),
        "Two-scale (SWIFT core + KL-SF full)": lambda m, a, cb: mx.twoscale(m, L, H, w, a, callback=cb),
    }
    if w == 24:
        z["KL-SF K=2"] = lambda m, a, cb: mx.kterm(m, L, H, w, a, 2, callback=cb)
        z["KL-SF K=4"] = lambda m, a, cb: mx.kterm(m, L, H, w, a, 4, callback=cb)
    else:
        z["KL-SF broadcast (w=4)"] = lambda m, a, cb: mx.broadcast(m, L, H, 4, a, callback=cb)
        z["KL-SF broadcast +ST (w=4)"] = lambda m, a, cb: mx.broadcast(m, L, H, 4, a, conv=True, callback=cb)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./dataset")
    ap.add_argument("--out", default="results_ext")
    ap.add_argument("--datasets", nargs="*", default=["ETTh1", "ETTh2", "ETTm1", "ETTm2"])
    ap.add_argument("--horizons", nargs="*", type=int, default=[96, 192, 336, 720])
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    er.JOBS = a.jobs
    L = config.L
    rows = []
    path = f"{a.out}/acc_ext.csv"
    done = set()
    if os.path.exists(path):
        old = pd.read_csv(path)
        rows = old.to_dict("records")
        done = set(zip(old.dataset, old.H, old.model))
    for name in a.datasets:
        w = config.DATASETS[name]["w"]
        sp_ = data.load(name, a.data)
        for H in a.horizons:
            Hx = -(-H // w) * w
            mom_tr = data.moments(sp_["train"], L, Ht=Hx, H_eval=H)
            mom_va = data.moments(sp_["val"], L, Ht=H)
            mom_te = data.moments(sp_["test"], L, Ht=H)
            for mname, fit in zoo(name, L, H, w).items():
                if (name, H, mname) in done:
                    continue
                res, fits = er.select(fit, mom_tr, mom_va, H, f"{name} H={H} {mname}")
                te = data.mse_from_moments(res["A"], mom_te, H)
                rows.append(dict(dataset=name, H=H, model=mname, params=res["params"], alpha=res["alpha"],
                                 sweeps=len(res["trace"]), train_mse=res["train_mse"], val_mse=res["val_mse"],
                                 test_mse=te, test_mae=data.mae(res["A"], sp_["test"], L, H)))
                print(f"{name} H={H} {mname:38s} params={res['params']:7d} val={res['val_mse']:.4f} test={te:.4f}",
                      flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()
