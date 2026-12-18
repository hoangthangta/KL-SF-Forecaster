"""Checks of the data pipeline on a real file (needs ./dataset/ETTh1.csv).
Run: python tests_data.py --data ./dataset"""
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import config, data

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="dataset"); a = ap.parse_args()
ok = lambda name, err, tol=1e-9: print(f"{'PASS' if err < tol else 'FAIL'}  {name:58s} {err:.2e}")
L, H = config.L, 96

# original Dataset_ETT_hour.__read_data__ / __getitem__, written out independently
df = pd.read_csv(f"{a.data}/ETTh1.csv")
b1 = [0, 12 * 30 * 24 - L, 12 * 30 * 24 + 4 * 30 * 24 - L]
b2 = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
vals = df[df.columns[1:]].values
sc = StandardScaler().fit(vals[b1[0]:b2[0]])
full = sc.transform(vals)
splits = data.load("ETTh1", a.data)
for k, name in enumerate(["train", "val", "test"]):
    dx = full[b1[k]:b2[k]]
    n_orig = len(dx) - L - H + 1
    X = np.stack([dx[s:s + L] for s in range(n_orig)])            # (N, L, C)
    Y = np.stack([dx[s + L:s + L + H] for s in range(n_orig)])
    X = X.transpose(0, 2, 1).reshape(-1, L); Y = Y.transpose(0, 2, 1).reshape(-1, H)
    mu = X.mean(1, keepdims=True); X, Y = X - mu, Y - mu
    m = data.moments(splits[name], L, H)
    err = max(np.abs(m["Sxx"] - X.T @ X).max() / np.abs(X.T @ X).max(),
              np.abs(m["Sxy"] - X.T @ Y).max() / np.abs(X.T @ Y).max(), abs(m["N"] - len(X)))
    ok(f"ETTh1 {name:5s}: windows {len(X)} and moments = original __getitem__", err)
    A = np.random.default_rng(0).standard_normal((H, L)) * 0.01
    ok(f"ETTh1 {name:5s}: MSE and MAE from data.py = direct", abs(data.mse_from_moments(A, m, H) - ((Y - X @ A.T) ** 2).mean())
       + abs(data.mae(A, splits[name], L, H) - np.abs(Y - X @ A.T).mean()))

# L-BFGS reaches a penalized objective <= ALS (SparseTSF, SWIFT-Linear; ETTh1, H = 96)
import models as md
mtr = data.moments(splits["train"], L, H)
for name, fit in [("SparseTSF", lambda s, al: md.sparsetsf(mtr, L, H, 24, al, solver=s)),
                  ("SWIFT-Linear", lambda s, al: md.swift(mtr, L, H, 13, al, solver=s))]:
    for al in [1e-6, 1e-1]:
        fa, fl = fit("als", al), fit("lbfgs", al)
        ok(f"{name} alpha={al:.0e}: objective L-BFGS <= ALS (relative excess)",
           max(fl["objective"][-1] - fa["objective"][-1], 0) / fa["objective"][-1], 1e-9)

# Dataset_Custom (Weather, Electricity, Traffic): borders and column order, if the files exist
import os
for name in ["Weather", "Electricity", "Traffic"]:
    f = f"{a.data}/{config.DATASETS[name]['file']}"
    if not os.path.exists(f):
        print(f"skip  {name}: {f} not found"); continue
    df = pd.read_csv(f)
    cols = list(df.columns); cols.remove("OT"); cols.remove("date")
    vals = df[cols + ["OT"]].values
    n = len(df); ntr, nte = int(n * 0.7), int(n * 0.2); nva = n - ntr - nte
    b1 = [0, ntr - L, n - nte - L]; b2 = [ntr, ntr + nva, n]
    full = StandardScaler().fit(vals[b1[0]:b2[0]]).transform(vals)
    sp = data.load(name, a.data)
    err = max(np.abs(sp[k].T - full[b1[i]:b2[i]]).max() for i, k in enumerate(["train", "val", "test"]))
    ok(f"{name}: Dataset_Custom borders, column order and scaling", err)

# GPU moments = CPU moments (only if PyTorch with CUDA is available)
try:
    import torch
    if torch.cuda.is_available():
        mc = data.moments(splits["test"], L, H, device="cpu")
        mg = data.moments(splits["test"], L, H, device="cuda")
        ok("moments on cuda = moments on cpu (relative)", np.abs(mc["Sxx"] - mg["Sxx"]).max() / np.abs(mc["Sxx"]).max())
        A = np.random.default_rng(0).standard_normal((H, L)) * 0.01
        ok("MAE on cuda = MAE on cpu", abs(data.mae(A, splits["test"], L, H, device="cpu") - data.mae(A, splits["test"], L, H, device="cuda")))
    else:
        print("skip  CUDA not available")
except ImportError:
    print("skip  PyTorch not installed")
