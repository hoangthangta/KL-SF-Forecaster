"""Exploratory KL-SF variants (not in the paper's main runs), fitted from window moments:
broadcast, conv+broadcast, K full terms, SWIFT core + KL-SF, K low-rank terms (KL-SF-K8).
Every block update is an exact ridge solution, so the objective does not increase.
"""
import numpy as np
import scipy.sparse as sp

import operators as op
from models import (Coef, _es, _solve, compose, converged, g_banded, g_full, lam_of, period_geometry,
                    train_loss, xcorr)


def broadcast_basis(w):
    """Basis of the broadcast coupling G = c I + 1 v^T (w + 1 parameters)."""
    return np.stack([np.eye(w)] + [np.outer(np.ones(w), np.eye(w)[d]) for d in range(w)])


# ---------------------------------------------------------------- broadcast, optionally with the conv
def broadcast(mom, L, H, w, alpha, conv=False, sweeps=200, tol=1e-7, callback=None):
    E0, S0, n, r = period_geometry(L, H, w)
    Hx = S0.shape[0]
    Kk, pad = 1 + 2 * (w // 2), w // 2
    Sxx, Sxy = mom["Sxx"], mom["Sxy"][:, :Hx]
    Sp = np.pad(Sxx, pad)
    I_L = sp.identity(L, format="csr")
    Bs = broadcast_basis(w)
    gamma, v = np.zeros(Kk), np.zeros(w + 1)
    G = np.eye(w)
    W = np.zeros((r, n))
    P0 = Coef(mom, E0, S0, w)
    lamW, lamG, lamK = lam_of(alpha, P0.gram0()), None, None
    T_of = lambda g: I_L + op.conv_sparse(g, L, pad)
    hist = []

    def objective(A):
        return train_loss(A, mom) + lamW * (W ** 2).sum() + lamG * (v ** 2).sum() + (lamK or 0) * (gamma ** 2).sum()

    for _ in range(sweeps):
        T = T_of(gamma)
        momT = dict(Sxx=np.asarray(T @ (T @ Sxx).T), Sxy=np.asarray(T @ mom["Sxy"]), syy=mom["syy"], N=mom["N"])
        P = Coef(momT, E0, S0, w) if conv else P0
        W = P.w_step([G], [W], 0, lamW)
        QQ, RQ = P.g_moments([G], [W], 0)
        if lamG is None:
            lamG = lam_of(alpha, g_banded(QQ, RQ, 0.0, Bs)[2])
        G, v, _ = g_banded(QQ, RQ, lamG, Bs)
        Ac = compose(S0, np.kron(G, W), E0)                         # operator on (I + Gamma) x
        if conv:
            Hm = xcorr(Sp, Ac.T @ Ac)
            Rm = np.pad(Sxy - Sxx @ Ac.T, ((pad, pad), (0, 0)))
            b = xcorr(Rm, Ac.T)[:, 0]
            Hm = (Hm + Hm.T) / 2
            if lamK is None:
                lamK = lam_of(alpha, Hm)
            gamma = _solve(Hm, b, lamK)
        A = np.asarray(T_of(gamma).T @ Ac.T).T
        hist.append(objective(A))
        if callback:
            callback(len(hist), A, hist[-1])
        if converged(hist, tol):
            break
    return dict(A=A, params=n * r + w + 1 + (Kk if conv else 0), G=G, W=W, v=v, kernel=gamma,
                sweeps=len(hist), objective=hist)


# ---------------------------------------------------------------- sum of K Kronecker terms
def kterm(mom, L, H, w, alpha, K, sweeps=200, tol=1e-7, seed=0, callback=None):
    """sum_l G_l kron W_l, joint W-step over all W_l and joint G-step over all G_l."""
    E, S0, n, r = period_geometry(L, H, w)
    P = Coef(mom, E, S0, w)
    rng = np.random.default_rng(seed)
    Gs = np.stack([np.eye(w)] + [0.1 * rng.standard_normal((w, w)) for _ in range(K - 1)])  # (K, M, M)
    Ws = np.zeros((K, r, n))
    lamW, lamG = lam_of(alpha, P.gram0()), None
    hist = []
    for _ in range(sweeps):
        GG = _es("lij,qik->lqjk", Gs, Gs)
        Gram = _es("lqjk,jakb->laqb", GG, P.Kzz).reshape(K * n, K * n)
        rhs = _es("lij,jaic->lac", Gs, P.Kzt).reshape(K * n, r)
        Ws = _solve(Gram, rhs, lamW).reshape(K, n, r).transpose(0, 2, 1)
        QQ = _es("lca,jakb,qcb->ljqk", Ws, P.Kzz, Ws).reshape(K * w, K * w)
        RQ = _es("lca,jaic->ilj", Ws, P.Kzt).reshape(w, K * w)
        if lamG is None:
            lamG = lam_of(alpha, QQ)
        Gs = _solve(QQ, RQ.T, lamG).reshape(K, w, w).transpose(0, 2, 1)   # sol[(l,j), i] = G_l[i, j]
        A = P.to_A(list(Gs), list(Ws))
        hist.append(train_loss(A, mom) + lamW * (Ws ** 2).sum() + lamG * (Gs ** 2).sum())
        if callback:
            callback(len(hist), A, hist[-1])
        if converged(hist, tol):
            break
    return dict(A=A, params=K * (n * r + w * w), sweeps=len(hist), objective=hist)


# ---------------------------------------------------------------- SWIFT core + KL-SF full
def twoscale(mom, L, H, w, alpha, sweeps=200, tol=1e-7, callback=None):
    E2, S2, n2, r2 = period_geometry(L, H, 2)
    E, S0, n, r = period_geometry(L, H, w)
    Hx = S0.shape[0]
    Sxx, Sxy = mom["Sxx"], mom["Sxy"][:, :Hx]
    res_mom = lambda Sxy_: dict(Sxx=Sxx, Sxy=Sxy_, syy=mom["syy"], N=mom["N"])
    P2 = Coef(mom, E2, S2, 2)
    Pd = Coef(mom, E, S0, w)
    lam2, lamW, lamG = lam_of(alpha, P2.gram0()), lam_of(alpha, Pd.gram0()), None
    W2, G, W = np.zeros((r2, n2)), np.eye(w), np.zeros((r, n))
    Ad = np.zeros((Hx, L))
    hist = []
    pad_rows = lambda A2: np.vstack([A2, np.zeros((Hx - A2.shape[0], L))])
    for _ in range(sweeps):
        P2 = Coef(res_mom(Sxy - Sxx @ Ad.T), E2, S2, 2)              # residual of the daily block
        W2 = P2.w_step([np.eye(2)], [W2], 0, lam2)
        A2 = pad_rows(P2.to_A([np.eye(2)], [W2]))
        Pd = Coef(res_mom(Sxy - Sxx @ A2.T), E, S0, w)               # residual of the w = 2 block
        W = Pd.w_step([G], [W], 0, lamW)
        QQ, RQ = Pd.g_moments([G], [W], 0)
        if lamG is None:
            lamG = lam_of(alpha, QQ)
        G = g_full(QQ, RQ, lamG)
        W = Pd.w_step([G], [W], 0, lamW)
        Ad = Pd.to_A([G], [W])
        A = A2 + Ad
        hist.append(train_loss(A, mom) + lam2 * (W2 ** 2).sum() + lamW * (W ** 2).sum() + lamG * (G ** 2).sum())
        if callback:
            callback(len(hist), A, hist[-1])
        if converged(hist, tol):
            break
    return dict(A=A, params=n2 * r2 + n * r + w * w, sweeps=len(hist), objective=hist)


# ---------------------------------------------------------------- K terms with low-rank shared predictors
def kterm_lowrank(mom, L, H, w, alpha, K, q=None, budget=None, sweeps=100, tol=1e-6, seed=0, callback=None):
    """sum_l G_l kron (B_l A_l) with rank-q predictors (KL-SF-K8: w = 4, K = 8).
    Each W_l-step is a ridge fit followed by a rank-q projection; each G_l-step is a ridge fit.
    q = None: largest rank within the budget (default: the SWIFT predictor)."""
    E, S0, n, r = period_geometry(L, H, w)
    P = Coef(mom, E, S0, w)
    if q is None:
        budget = budget or (L // 2) * (H // 2)
        q = max(1, int((budget / K - w * w) // (n + r)))
    q = min(q, r, n)
    rng = np.random.default_rng(seed)
    Gs = np.stack([np.eye(w)] + [0.01 * rng.standard_normal((w, w)) for _ in range(K - 1)])
    Ws = np.zeros((K, r, n))
    Kzz, Kzt = P.Kzz, P.Kzt                                           # (w,n,w,n), (w,n,w,r)
    contrib = lambda G, W: _es("jakc,ik->jaic", _es("jakb,cb->jakc", Kzz, W), G)   # E[z_j y_i^(term)]
    C = [contrib(Gs[l], Ws[l]) for l in range(K)]
    Ctot = sum(C)
    lamW, lamG = lam_of(alpha, P.gram0()), None
    hist = []
    for _ in range(sweeps):
        for l in range(K):
            R = Kzt - (Ctot - C[l])                                    # moments of the residual target
            G = Gs[l]
            gram = _es("jk,jakb->ab", G.T @ G, Kzz)                     # Sigma_u
            rhs = _es("ij,jaic->ac", G, R)
            Wf = _solve((gram + gram.T) / 2, rhs, lamW).T              # (r, n) ridge solution
            M = Wf @ gram @ Wf.T
            vals, vecs = np.linalg.eigh((M + M.T) / 2)
            Phi = vecs[:, np.argsort(vals)[::-1][:q]]
            W = Phi @ (Phi.T @ Wf)                                     # rank-q W_l = B_l A_l
            X = _es("jakb,cb->jakc", Kzz, W)
            QQ = _es("ca,jakc->jk", W, X)
            RQ = _es("ca,jaic->ij", W, R)
            if lamG is None:
                lamG = lam_of(alpha, QQ)
            Gs[l] = _solve((QQ + QQ.T) / 2, RQ.T, lamG).T
            Ws[l] = W
            Ctot = Ctot - C[l]
            C[l] = contrib(Gs[l], Ws[l])
            Ctot = Ctot + C[l]
        A = P.to_A(list(Gs), list(Ws))
        hist.append(train_loss(A, mom) + lamW * (Ws ** 2).sum() + lamG * (Gs ** 2).sum())
        if callback:
            callback(len(hist), A, hist[-1])
        if converged(hist, tol):
            break
    return dict(A=A, params=K * (q * (n + r) + w * w), q=q, sweeps=len(hist), objective=hist)
