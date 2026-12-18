"""Least-squares fitting of the DSF forecasters from window moments.

Each model is fitted in coefficient space (Z = E x, T = S0^T y) and returned as the
time-domain matrix A = S0 (sum_q G_q kron W_q) E:
  SparseTSF core / SparseTSF   E = P_in C [(I + Gamma)], G = I
  SWIFT core / SWIFT-Linear    E = [(I + Gamma_b)] E_H, S0 = E_H^T
  DCT / KLT matched            mixing U and its inverse (Cor. matched)
  KL-SF variants               G learned by ALS (Algorithm 1)
  Per-phase, Dense reference   no sharing / no structure
C keeps the last floor(L/w) w steps.
"""
import functools
import numpy as np
import scipy.sparse as sp
from scipy.signal import fftconvolve
import operators as op

_es = functools.partial(np.einsum, optimize=True)


# ================================================================ helpers
def lam_of(alpha, Gram):
    """Ridge strength = alpha * mean diagonal of a reference Gram matrix (frozen in ALS)."""
    return alpha * np.trace(Gram) / len(Gram)


def compose(S0, B, E):
    """S0 @ B @ E with S0, E sparse or dense and B dense (cost ~ nnz, not L^3)."""
    X = S0 @ B
    return np.asarray((E.T @ np.asarray(X).T).T)


def _solve(Gram, rhs, lam):
    return np.linalg.solve(Gram + lam * np.eye(len(Gram)), rhs)


class Coef:
    """Coefficient-space problem for fixed E (Mn x L) and orthogonal S0 (Hx x Mr)."""

    def __init__(self, mom, E, S0, M):
        E, S0 = sp.csr_matrix(E), sp.csr_matrix(S0)                # permutations, Haar, banded conv
        self.E, self.S0, self.M = E, S0, M
        self.n, self.r = E.shape[0] // M, S0.shape[1] // M
        Hx = S0.shape[0]
        ES = np.asarray(E @ mom["Sxx"])                                # E Sxx
        self.Kzz = np.asarray(E @ ES.T).reshape(M, self.n, M, self.n)  # E Sxx E^T
        EY = np.asarray(E @ mom["Sxy"][:, :Hx])
        self.Kzt = np.asarray(S0.T @ EY.T).T.reshape(M, self.n, M, self.r)

    def to_A(self, Gs, Ws):
        B = sum(np.kron(G, W) for G, W in zip(Gs, Ws))
        return compose(self.S0, B, self.E)

    def gram0(self):
        """Gram matrix of the W-step at G = I (the SparseTSF regression)."""
        return _es("jajb->ab", self.Kzz)

    # ---- W-step of Algorithm 1 for term l (lam: absolute ridge strength)
    def w_step(self, Gs, Ws, l, lam):
        G = Gs[l]
        Gram = _es("ij,ik,jakb->ab", G, G, self.Kzz)                  # sum_i u_i u_i^T
        rhs = _es("ij,jaic->ac", G, self.Kzt)                         # sum_i u_i T_i^T
        for q, (Gq, Wq) in enumerate(zip(Gs, Ws)):
            if q != l:
                rhs -= _es("ij,ip,japb,cb->ac", G, Gq, self.Kzz, Wq)
        return _solve(Gram, rhs, lam).T                                      # W in R^{r x n}

    # ---- moments of the G-step: QQ[j,k] = sum Q_j.Q_k,  RQ[i,j] = sum R_i.Q_j
    def g_moments(self, Gs, Ws, l):
        W = Ws[l]
        QQ = _es("ca,jakb,cb->jk", W, self.Kzz, W)
        RQ = _es("ca,jaic->ij", W, self.Kzt)
        for q, (Gq, Wq) in enumerate(zip(Gs, Ws)):
            if q != l:
                C = _es("ca,pakb,cb->pk", Wq, self.Kzz, W)            # sum (W_q Z_p).(W Z_k)
                RQ -= Gq @ C
        return QQ, RQ


def train_loss(A, mom):
    """Training sum of squared errors of A (rows cropped to the available targets)."""
    Hx = min(A.shape[0], mom["Sxy"].shape[1])
    A = A[:Hx]
    return (_es("hl,lk,hk->", A, mom["Sxx"], A) - 2 * _es("hl,lh->", A, mom["Sxy"][:, :Hx])
            + mom["syy"][:Hx].sum())


def converged(hist, tol):
    return len(hist) > 1 and hist[-2] - hist[-1] <= tol * abs(hist[-2])


def xcorr(big, small):
    """Valid 2-D cross-correlation: out[u, v] = sum_{t,t'} small[t,t'] big[t+u, t'+v]."""
    return fftconvolve(big, small[::-1, ::-1], mode="valid")


# ================================================================ G-steps
def g_full(QQ, RQ, lam):
    return _solve(QQ, RQ.T, lam).T


def g_lowrank(QQ, RQ, lam, k):
    M = len(QQ)
    D_hat = _solve(QQ, (RQ - QQ).T, lam).T                                # ridge solution of R - Q ~ D Q
    vals, vecs = np.linalg.eigh(D_hat @ QQ @ D_hat.T)
    Phi = vecs[:, np.argsort(vals)[::-1][:k]]
    return np.eye(M) + Phi @ Phi.T @ D_hat


def shifts(w, b):
    """S[d] (d = 0..2b): ones on the diagonal of offset d - b, i.e. S[d][i, i + d - b] = 1."""
    return np.stack([np.eye(w, k=d - b) for d in range(2 * b + 1)])


def g_banded(QQ, RQ, lam, S):
    """Banded Toeplitz coupling G = I + sum_d g_d S_d (2b+1 parameters); exact ridge solution."""
    SQ = S @ QQ                                                          # S_d QQ
    Hg = _es("dik,eik->de", SQ, S)                                       # tr(S_d QQ S_e^T)
    bg = _es("ij,dij->d", RQ - QQ, S)                                    # tr((RQ - QQ) S_d^T)
    g = _solve((Hg + Hg.T) / 2, bg, lam)
    return np.eye(len(QQ)) + _es("d,dij->ij", g, S), g, (Hg + Hg.T) / 2


def g_kron(QQ, RQ, lam, G1, G2, inner=3):
    M1, M2 = len(G1), len(G2)                                                # phase j = alpha*M2 + beta
    QQ4 = QQ.reshape(M1, M2, M1, M2); RQ4 = RQ.reshape(M1, M2, M1, M2)
    for _ in range(inner):
        QQt = _es("bp,bq,apcq->ac", G2, G2, QQ4)
        RQt = _es("bp,abcp->ac", G2, RQ4)
        G1 = _solve(QQt, RQt.T, lam).T
        QQh = _es("ap,aq,pbqc->bc", G1, G1, QQ4)
        RQh = _es("ap,abpc->bc", G1, RQ4)
        G2 = _solve(QQh, RQh.T, lam).T
    return G1, G2


# ================================================================ geometry
def period_geometry(L, H, w):
    Lp = (L // w) * w
    Hx = -(-H // w) * w
    E = op.perm(Lp, w) @ op.crop(L, Lp)
    S0 = op.perm(Hx, w).T
    return E, S0, Lp // w, Hx // w


# ================================================================ models
def dense(mom, alpha, Hx, H=None):
    """Ridge forecaster L -> Hx (reference target A* of the diagnostics)."""
    Sxx = mom["Sxx"]
    A = _solve(Sxx, mom["Sxy"][:, :Hx], lam_of(alpha, Sxx)).T
    return dict(A=A, params=A.shape[1] * (H or Hx))


def klsf(mom, L, H, w, alpha, mode="full", K=1, k=2, kron=None, band=None, sweeps=200, tol=1e-7, seed=0,
         callback=None):
    """Algorithm 1 (ALS). mode: 'core' (G = I), 'full', 'lowrank', 'kron', 'banded'.
    Objective: SSE + lamW sum ||W||^2 + lamG sum Omega(G_l)."""
    assert mode not in ("kron", "banded") or K == 1
    band = w // 2 if band is None else band
    S = shifts(w, band) if mode == "banded" else None
    gb = np.zeros(2 * band + 1)
    E, S0, n, r = period_geometry(L, H, w)
    P = Coef(mom, E, S0, w)
    lamW, lamG = lam_of(alpha, P.gram0()), None
    rng = np.random.default_rng(seed)
    Gs = [np.eye(w)] + [0.01 * rng.standard_normal((w, w)) for _ in range(K - 1)]
    Ws = [np.zeros((r, n))] + [0.01 * rng.standard_normal((r, n)) for _ in range(K - 1)]
    G1, G2 = (np.eye(kron[0]), np.eye(kron[1])) if mode == "kron" else (None, None)

    def omega(l):
        if mode == "full":
            return (Gs[l] ** 2).sum()
        if mode == "lowrank":
            return ((Gs[l] - np.eye(w)) ** 2).sum()
        if mode == "banded":
            return (gb ** 2).sum()
        return (G1 ** 2).sum() + (G2 ** 2).sum()

    def objective():
        pen = lamW * sum((W ** 2).sum() for W in Ws)
        if mode != "core":
            pen += lamG * sum(omega(l) for l in range(K))
        return train_loss(P.to_A(Gs, Ws), mom) + pen

    hist = []
    for _ in range(1 if mode == "core" else sweeps):
        for l in range(K):
            Ws[l] = P.w_step(Gs, Ws, l, lamW)
            if mode == "core":
                continue
            QQ, RQ = P.g_moments(Gs, Ws, l)
            if lamG is None:                               # frozen from the first G-step
                lamG = lam_of(alpha, g_banded(QQ, RQ, 0.0, S)[2]) if mode == "banded" else lam_of(alpha, QQ)
            if mode == "banded":
                Gs[l], gb, _ = g_banded(QQ, RQ, lamG, S)
            elif mode == "full":
                Gs[l] = g_full(QQ, RQ, lamG)
            elif mode == "lowrank":
                Gs[l] = g_lowrank(QQ, RQ, lamG, k)
            elif mode == "kron":
                G1, G2 = g_kron(QQ, RQ, lamG, G1, G2)
                Gs[l] = np.kron(G1, G2)
        hist.append(objective())
        if callback:
            callback(len(hist), P.to_A(Gs, Ws), hist[-1])
        if converged(hist, tol):
            break
    if mode != "core":                                    # end on an exact W-step
        for l in range(K):
            Ws[l] = P.w_step(Gs, Ws, l, lamW)
        hist.append(objective())
    extra = {"core": 0, "full": w * w, "lowrank": 2 * w * k, "banded": 2 * band + 1,
             "kron": (kron[0] ** 2 + kron[1] ** 2) if kron else 0}[mode]
    return dict(A=P.to_A(Gs, Ws), params=K * (n * r + extra), Gs=Gs, Ws=Ws, G1=G1, G2=G2, g=gb if mode == "banded" else None,
                sweeps=len(hist), objective=hist)


def per_phase(mom, L, H, w, alpha):
    """One private predictor per phase (no dispersion)."""
    E, S0, n, r = period_geometry(L, H, w)
    P = Coef(mom, E, S0, w)
    B = np.zeros((w * r, w * n))
    for i in range(w):
        Gi = P.Kzz[i, :, i, :]
        B[i * r:(i + 1) * r, i * n:(i + 1) * n] = _solve(Gi, P.Kzt[i, :, i, :], lam_of(alpha, Gi)).T
    return dict(A=compose(S0, B, sp.csr_matrix(E)), params=w * n * r)


def matched(mom, L, H, w, alpha, U):
    """Order-zero matched mixing E = (U kron I_n) P_in C, S = P_out^T (U^T kron I_r)."""
    E, S0, n, r = period_geometry(L, H, w)
    E = np.kron(U, np.eye(n)) @ E
    S0 = S0 @ np.kron(U.T, np.eye(r))
    P = Coef(mom, E, S0, w)
    W = P.w_step([np.eye(w)], [np.zeros((r, n))], 0, lam_of(alpha, P.gram0()))
    return dict(A=P.to_A([np.eye(w)], [W]), params=n * r)


def klt_matrix(mom, L, w):
    """KLT across phases: eigenvectors of the phase covariance of the training windows."""
    E, _, n, _ = period_geometry(L, w, w)
    Kzz = (E @ mom["Sxx"] @ E.T).reshape(w, n, w, n)
    C = _es("jaka->jk", Kzz)
    _, V = np.linalg.eigh(C)
    return V[:, ::-1].T


# ---------------------------------------------------------------- kernel models: solvers
def _fit_kernel(theta0, evaluate, assemble, mom, lamW, alpha, solver, sweeps, tol, callback):
    """Minimise SSE + lamW ||W||^2 + lamK ||theta||^2 for a model bilinear in (W, theta).
    evaluate(theta) -> (W, Hm, b): optimal W and the quadratic SSE in theta at that W.
    assemble(W, theta) -> forecasting matrix.
    solver='lbfgs': L-BFGS on min_W F (variable projection); solver='als': alternate both blocks."""
    W0, H0, _ = evaluate(theta0)
    lamK = lam_of(alpha, H0)
    hist = []

    def obj(W, th, A):
        return train_loss(A, mom) + lamW * (W ** 2).sum() + lamK * (th ** 2).sum()

    if solver == "als":
        th = theta0.copy()
        for _ in range(sweeps):
            W, Hm, b = evaluate(th)
            th = _solve(Hm, b, lamK)
            A = assemble(W, th)
            hist.append(obj(W, th, A))
            if callback:
                callback(len(hist), A, hist[-1])
            if converged(hist, tol):
                break
    elif solver == "lbfgs":
        from scipy.optimize import minimize
        cache = {}
        # precondition theta with (Hm0 + lamK I)^{-1/2}: the kernel taps are strongly correlated
        ev, V = np.linalg.eigh(H0 + lamK * np.eye(len(theta0)))
        T = V @ np.diag(1 / np.sqrt(np.maximum(ev, 1e-12 * ev.max()))) @ V.T

        def fg(phi):
            th = T @ phi
            W, Hm, b = evaluate(th)
            A = assemble(W, th)
            f = obj(W, th, A)
            cache["last"] = (phi.copy(), A, f)
            g = 2 * ((Hm + lamK * np.eye(len(th))) @ th - b)
            return f / scale, T.T @ g / scale

        scale = max(obj(W0, theta0, assemble(W0, theta0)), 1e-300)

        def cb(phi):
            p0, A, f = cache["last"]
            if not np.array_equal(p0, phi):                   # last evaluation was a line-search trial
                fg(phi); p0, A, f = cache["last"]
            hist.append(f)
            if callback:
                callback(len(hist), A, f)

        res = minimize(fg, np.linalg.solve(T, theta0), jac=True, method="L-BFGS-B", callback=cb,
                       options=dict(maxiter=sweeps, ftol=tol * 1e-2, gtol=1e-10, maxcor=20))
        th = T @ res.x
    else:
        raise ValueError(solver)
    return th, lamK, hist



# ---------------------------------------------------------------- SparseTSF (with conv)
def sparsetsf(mom, L, H, w, alpha, sweeps=200, tol=1e-7, callback=None, solver="lbfgs"):
    """SparseTSF (linear): y = P_out^T (I kron W) P_in C (I + Gamma) x, kernel starts at 0."""
    E0, S0, n, r = period_geometry(L, H, w)
    Hx = S0.shape[0]
    Kk, pad = 1 + 2 * (w // 2), w // 2
    Sxx, Sxy = mom["Sxx"], mom["Sxy"][:, :Hx]
    Sp = np.pad(Sxx, pad)
    lamW = lam_of(alpha, Coef(mom, E0, S0, w).gram0())
    E0 = sp.csr_matrix(E0)
    I_L = sp.identity(L, format="csr")
    E_of = lambda g: E0 @ (I_L + op.conv_sparse(g, L, pad))
    Ac_of = lambda W: compose(S0, np.kron(np.eye(w), W), E0)          # A = Ac (I + Gamma)

    def evaluate(g):
        W = Coef(mom, E_of(g), S0, w).w_step([np.eye(w)], [np.zeros((r, n))], 0, lamW)
        Ac = Ac_of(W)
        Hm = xcorr(Sp, Ac.T @ Ac)                     # Hm[u,v] = sum F[t,t'] Sxx[t+u-pad, t'+v-pad]
        Rm = np.pad(Sxy - Sxx @ Ac.T, ((pad, pad), (0, 0)))
        b = xcorr(Rm, Ac.T)[:, 0]                     # b[u] = sum Ac^T[t,h] Rm[t+u-pad, h]
        return W, (Hm + Hm.T) / 2, b

    assemble = lambda W, g: np.asarray((I_L + op.conv_sparse(g, L, pad)).T @ Ac_of(W).T).T
    gamma, lamK, hist = _fit_kernel(np.zeros(Kk), evaluate, assemble, mom, lamW, alpha, solver, sweeps, tol,
                                    callback)
    P = Coef(mom, E_of(gamma), S0, w)
    W = P.w_step([np.eye(w)], [np.zeros((r, n))], 0, lamW)
    A = P.to_A([np.eye(w)], [W])
    final = train_loss(A, mom) + lamW * (W ** 2).sum() + lamK * (gamma ** 2).sum()
    return dict(A=A, params=n * r + Kk, W=W, kernel=gamma, sweeps=len(hist), objective=hist + [final])


# ---------------------------------------------------------------- SWIFT-Linear
def swift(mom, L, H, kappa, alpha, sweeps=200, tol=1e-7, callback=None, solver="lbfgs"):
    """SWIFT-Linear without bias: y = E_H^T (I_2 kron W) (I + Gamma_b) E_H x; kappa = 0 gives the core."""
    EH, S0 = sp.csr_matrix(op.haar_analysis(L)), sp.csr_matrix(op.haar_analysis(H).T)
    m, r = L // 2, H // 2
    pad = (kappa - 1) // 2 if kappa else 0
    P0 = Coef(mom, EH, S0, 2)
    K0 = P0.Kzz.reshape(2, m, 2, m); K0t = P0.Kzt
    lamW = lam_of(alpha, P0.gram0())
    I_L = sp.identity(L, format="csr")
    E_of = lambda K: ((I_L + op.band_conv_sparse(K.reshape(2, 2, kappa), m)) if kappa else I_L) @ EH
    W_of = lambda K: Coef(mom, E_of(K), S0, 2).w_step([np.eye(2)], [np.zeros((r, m))], 0, lamW)
    if not kappa:
        W = W_of(None)
        return dict(A=compose(S0, np.kron(np.eye(2), W), EH), params=m * r, W=W, K=np.zeros((2, 2, 1)),
                    sweeps=0, objective=[])
    Kp = np.pad(K0, ((0, 0), (pad, pad), (0, 0), (pad, pad)))
    idx = [(c, cp, u) for c in range(2) for cp in range(2) for u in range(kappa)]

    def evaluate(Kv):
        W = W_of(Kv)
        Om = W.T @ W
        blk = {(cp, dp): xcorr(Kp[cp, :, dp, :], Om) for cp in range(2) for dp in range(2)}
        Hm = np.zeros((len(idx), len(idx))); b = np.zeros(len(idx))
        for a, (c, cp, u) in enumerate(idx):
            X = K0t[cp, :, c, :] - K0[cp, :, c, :] @ W.T      # sum Z0_c' R_c^T, R_c = T_c - W Z0_c
            XW = np.pad(X @ W, ((pad, pad), (0, 0)))
            b[a] = np.trace(XW[u:u + m])                      # sum (W Sh_u Z0_c').R_c
            for bb, (d, dp, v) in enumerate(idx):
                if d == c:                                    # sum Om[t,t'] K0[c',d'][t+u-p, t'+v-p]
                    Hm[a, bb] = blk[(cp, dp)][u, v]
        return W, (Hm + Hm.T) / 2, b

    assemble = lambda W, Kv: compose(S0, np.kron(np.eye(2), W), E_of(Kv))
    Kv, lamK, hist = _fit_kernel(np.zeros(4 * kappa), evaluate, assemble, mom, lamW, alpha, solver, sweeps,
                                 tol, callback)
    W = W_of(Kv)
    A = assemble(W, Kv)
    final = train_loss(A, mom) + lamW * (W ** 2).sum() + lamK * (Kv ** 2).sum()
    return dict(A=A, params=m * r + 4 * kappa, W=W, K=Kv.reshape(2, 2, kappa), sweeps=len(hist),
                objective=hist + [final])
