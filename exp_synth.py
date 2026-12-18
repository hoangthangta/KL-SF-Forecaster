"""Synthetic experiments: persistence (closed form), processes S1-S3 (Table synthetic),
sharing identity (Prop. share).

    python exp_synth.py --out ./results
"""
import argparse
import os

import numpy as np
import pandas as pd

import data
import models as md
import operators as op


def persistence_table(L=336, H=96, periods=(2, 4, 8, 12, 24)):
    rows = []
    for w in periods:
        A = np.zeros((H, L)); A[:, -1] = 1.0                       # x_hat_{L+h} = x_L
        iso = dict(Sxx=np.eye(L), Sxy=A.T.copy(), syy=(A ** 2).sum(1), N=1)
        core = md.klsf(iso, L, H, w, 0.0, mode="core")["A"]
        rows.append(dict(w=w, FP_numerical=((A - core) ** 2).sum() / (A ** 2).sum(),
                         FP_formula=1 - 1 / w ** 2,
                         kron_svd=op.kron_error(A, w, 1) / (A ** 2).sum()))
    return pd.DataFrame(rows)


def make_series(kind, T=20000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    s = np.sin(2 * np.pi * t / 24) + 0.5 * np.sin(4 * np.pi * t / 24 + 0.3)      # two daily harmonics
    u = np.zeros(T); e = 0.3 * rng.standard_normal(T)
    for i in range(1, T):
        u[i] = 0.97 * u[i - 1] + e[i]                                            # AR(1)
    if kind == "S1":
        x = s + u
    elif kind == "S2":                                                           # phase-dependent amplitude/noise
        ph = t % 24
        a = 1 + 0.8 * np.sin(2 * np.pi * ph / 24); b = 0.4 + 1.2 * (ph / 23)
        x = a * s + b * u
    elif kind == "S3":                                                           # + weekly component
        x = s + 0.8 * np.sin(2 * np.pi * t / 168) + u
    return x[None, :]


def sharing_identity(mom, L, H, w):
    """Prop. share on empirical moments of the periodic components."""
    E, S0, n, r = md.period_geometry(L, H, w)
    P = md.Coef(mom, E, S0, w)
    ytt = (S0.T @ np.diag(mom["syy"][:S0.shape[0]]) @ S0).diagonal().reshape(w, r).sum(1)
    Sig = [P.Kzz[i, :, i, :] for i in range(w)]
    C = [P.Kzt[i, :, i, :].T for i in range(w)]                                   # sum T_i Z_i^T
    Ws = [Ci @ np.linalg.inv(Si) for Ci, Si in zip(C, Sig)]
    risk = lambda i, W: ytt[i] - 2 * np.trace(W @ C[i].T) + np.trace(W @ Sig[i] @ W.T)
    Wbar = sum(Wi @ Si for Wi, Si in zip(Ws, Sig)) @ np.linalg.inv(sum(Sig))
    measured = sum(risk(i, Wbar) for i in range(w)) - sum(risk(i, Ws[i]) for i in range(w))
    predicted = sum(np.trace((Wbar - Wi) @ Si @ (Wbar - Wi).T) for Wi, Si in zip(Ws, Sig))
    total = sum(risk(i, Wbar) for i in range(w))
    return measured, predicted, total


def synthetic_table(L=336, H=96, w=24, alpha=1e-6, stride=4):
    rows, share = [], []
    for kind in ["S1", "S2", "S3"]:
        x = make_series(kind)
        cut = int(0.7 * x.shape[1])
        tr, te = x[:, :cut], x[:, cut - L:]
        mtr = data.moments(tr, L, H, stride=stride)
        mte = data.moments(te, L, H, stride=stride)
        var = mtr["syy"].sum() / (mtr["N"] * H)                                    # variance of training targets
        fits = {
            "Dense linear (HL)": md.dense(mtr, alpha, H),
            "Independent per-phase (Mnr)": md.per_phase(mtr, L, H, w, alpha),
            "SparseTSF core (nr)": md.klsf(mtr, L, H, w, alpha, mode="core"),
            "KL-SF, K=1 (nr+M^2)": md.klsf(mtr, L, H, w, alpha, mode="full", K=1),
            "KL-SF, K=2": md.klsf(mtr, L, H, w, alpha, mode="full", K=2),
        }
        for name, f in fits.items():
            rows.append(dict(process=kind, model=name, params=f["params"],
                             nmse=data.mse_from_moments(f["A"], mte, H) / var))
        meas, pred, tot = sharing_identity(mtr, L, H, w)
        share.append(dict(process=kind, measured_excess=meas, predicted_Delta=pred, total_train_sse=tot))
    return pd.DataFrame(rows), pd.DataFrame(share)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = persistence_table(); p.to_csv(f"{a.out}/persistence.csv", index=False); print(p.to_string(index=False))
    s, sh = synthetic_table()
    s.to_csv(f"{a.out}/synthetic.csv", index=False); sh.to_csv(f"{a.out}/sharing.csv", index=False)
    print(s.pivot(index="model", columns="process", values="nmse").round(4).to_string())
    print(sh.to_string(index=False))
