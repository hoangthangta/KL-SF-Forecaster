"""Data pipeline of the SparseTSF / SWIFT data_loader.py: features='M', scaler fitted on train,
original split borders, channel independence, window-mean removal.

Linear models need only the window moments Sxx, Sxy, syy, so their MSE is computed from them.
"""
import os
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler

import config


def borders(split, n_rows, L):
    if split == "ett_h":
        m = 30 * 24
        b1 = [0, 12 * m - L, 12 * m + 4 * m - L]
        b2 = [12 * m, 12 * m + 4 * m, 12 * m + 8 * m]
    elif split == "ett_m":
        m = 30 * 24 * 4
        b1 = [0, 12 * m - L, 12 * m + 4 * m - L]
        b2 = [12 * m, 12 * m + 4 * m, 12 * m + 8 * m]
    elif split == "custom":
        num_train = int(n_rows * 0.7)
        num_test = int(n_rows * 0.2)
        num_vali = n_rows - num_train - num_test
        b1 = [0, num_train - L, n_rows - num_test - L]
        b2 = [num_train, num_train + num_vali, n_rows]
    else:
        raise ValueError(split)
    return b1, b2


def load(name, data_dir, L=config.L):
    cfg = config.DATASETS[name]
    df = pd.read_csv(os.path.join(data_dir, cfg["file"]))
    if cfg["split"] == "custom":                      # Dataset_Custom column order
        cols = list(df.columns)
        cols.remove(config.TARGET)
        cols.remove("date")
        df = df[["date"] + cols + [config.TARGET]]
    values = df[df.columns[1:]].values.astype(np.float64)
    b1, b2 = borders(cfg["split"], len(df), L)
    scaler = StandardScaler().fit(values[b1[0]:b2[0]])
    data = scaler.transform(values)
    return {k: data[b1[i]:b2[i]].T.copy() for i, k in enumerate(["train", "val", "test"])}


def _torch(device):
    if device == "cpu":
        return None
    import torch
    return torch


def moments(series, L, Ht, H_eval=None, stride=1, rows=None, device=None, desc=None):
    """Second moments of the centred windows of one split.
    series: (C, T). Ht: target length (>= H_eval); windows whose target passes the split end are dropped.
    Returns dict(Sxx, Sxy, syy, N). device: 'cpu' (NumPy) or 'cuda' (PyTorch, float64).
    """
    device = device or config.DEVICE
    th = _torch(device)
    H_eval = Ht if H_eval is None else H_eval
    C, T = series.shape
    n_win = T - L - H_eval + 1
    starts = np.arange(0, n_win, stride)
    starts = starts[starts + L + Ht <= T]
    view = sliding_window_view(series, L + Ht, axis=1)            # (C, T-L-Ht+1, L+Ht)
    chunk = max(1, (rows or config.ROWS) // C)                     # about `rows` samples per block
    if th is None:
        Sxx = np.zeros((L, L)); Sxy = np.zeros((L, Ht)); syy = np.zeros(Ht)
    else:
        Sxx = th.zeros((L, L), dtype=th.float64, device=device)
        Sxy = th.zeros((L, Ht), dtype=th.float64, device=device)
        syy = th.zeros(Ht, dtype=th.float64, device=device)
    N = 0
    blocks = range(0, len(starts), chunk)
    if desc:
        from progress import bar
        blocks = bar(blocks, desc=desc, unit="block", leave=False)
    for k in blocks:
        w = view[:, starts[k:k + chunk], :].reshape(-1, L + Ht)
        if th is not None:
            w = th.from_numpy(np.ascontiguousarray(w)).to(device)
        mu = w[:, :L].sum(1)[:, None] / L                         # NumPy and PyTorch alike
        X, Y = w[:, :L] - mu, w[:, L:] - mu
        Sxx += X.T @ X; Sxy += X.T @ Y; syy += (Y * Y).sum(0); N += len(X)
    if th is not None:
        Sxx, Sxy, syy = (t.cpu().numpy() for t in (Sxx, Sxy, syy))
    return dict(Sxx=Sxx, Sxy=Sxy, syy=syy, N=N)


def mse_from_moments(A, m, H):
    """Exact MSE of the forecaster y_hat = A x (rows cropped to H) on a split."""
    A = A[:H]
    Sxx, Sxy, syy = m["Sxx"], m["Sxy"][:, :H], m["syy"][:H]
    sse = np.einsum("hl,lk,hk->", A, Sxx, A) - 2 * np.einsum("hl,lh->", A, Sxy) + syy.sum()
    return sse / (m["N"] * H)


def mae(A, series, L, H, rows=None, device=None):
    """MAE on the original window set (needs a prediction pass)."""
    device = device or config.DEVICE
    th = _torch(device)
    A = A[:H]
    if th is not None:
        A = th.from_numpy(np.ascontiguousarray(A)).to(device)
    C, T = series.shape
    view = sliding_window_view(series, L + H, axis=1)
    chunk = max(1, (rows or config.ROWS) // C)
    tot, cnt = 0.0, 0
    for k in range(0, view.shape[1], chunk):
        w = view[:, k:k + chunk, :].reshape(-1, L + H)
        if th is not None:
            w = th.from_numpy(np.ascontiguousarray(w)).to(device)
        mu = w[:, :L].sum(1)[:, None] / L
        e = (w[:, L:] - mu) - (w[:, :L] - mu) @ A.T
        tot += float(abs(e).sum()); cnt += e.shape[0] * e.shape[1]
    return tot / cnt
