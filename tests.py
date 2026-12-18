"""Self-checks of the moment-based fitting against the theory (no data needed).
Run: python tests.py"""
import numpy as np
import operators as op, models as md
from data import mse_from_moments

rng = np.random.default_rng(1)
ok = lambda name, err, tol=1e-8: print(f"{'PASS' if err < tol else 'FAIL'}  {name:58s} {err:.2e}")


def iso(Astar):
    """Isotropic moments: loss(A) = ||A - A*||_F^2 (Eq. frorisk with Sigma_X = I)."""
    H, L = Astar.shape
    return dict(Sxx=np.eye(L), Sxy=Astar.T.copy(), syy=(Astar ** 2).sum(1), N=1)


def loss(A, m):
    return mse_from_moments(A, m, A.shape[0]) * A.shape[0]


# 1. moments give the exact MSE
L, H, N = 12, 8, 500
X = rng.standard_normal((N, L)); Y = rng.standard_normal((N, H)); A = rng.standard_normal((H, L))
m = dict(Sxx=X.T @ X, Sxy=X.T @ Y, syy=(Y ** 2).sum(0), N=N)
ok("MSE from moments = direct MSE", abs(mse_from_moments(A, m, H) - ((Y - X @ A.T) ** 2).mean()))

# 2. Theorem leak on the SparseTSF core (isotropic inputs)
L, H, w = 24, 12, 4
As = rng.standard_normal((H, L)); mi = iso(As)
core = md.klsf(mi, L, H, w, 0.0, mode="core")
leak, disp, _ = op.leakage_dispersion(As, w)
ok("Thm leak: min_F_P error = leakage + dispersion", abs(loss(core["A"], mi) - leak - disp))

# 3. Theorem kron: ALS (full G) reaches the SVD optimum sum_{k>=2} sigma_k^2
kl = md.klsf(mi, L, H, w, 0.0, mode="full", sweeps=5000, tol=1e-15)
ok("Thm kron: ALS error = sum_{k>=2} sigma_k^2", abs(loss(kl["A"], mi) - op.kron_error(As, w)), 1e-6)

# 4. persistence: 1 - 1/w^2 in F_P, 0 in F_kron
Ap = np.zeros((H, L)); Ap[:, -1] = 1
mp = iso(Ap)
ok("Persistence: F_P error = 1 - 1/w^2", abs(loss(md.klsf(mp, L, H, w, 0, "core")["A"], mp) / H - (1 - 1 / w ** 2)))
ok("Persistence: F_kron error = 0", loss(md.klsf(mp, L, H, w, 0, "full", sweeps=50)["A"], mp), 1e-10)

# 5. Corollary matched (DCT, random orthogonal) and Corollary swift, on data moments
L, H, w = 24, 8, 4
X = rng.standard_normal((400, L)) @ rng.standard_normal((L, L)); Y = X @ rng.standard_normal((L, H)) + rng.standard_normal((400, H))
m = dict(Sxx=X.T @ X, Sxy=X.T @ Y, syy=(Y ** 2).sum(0), N=400)
c = md.klsf(m, L, H, w, 1e-3, mode="core")["A"]
Q, _ = np.linalg.qr(rng.standard_normal((w, w)))
ok("Cor matched: DCT pair = SparseTSF core (ridge fit)", np.abs(md.matched(m, L, H, w, 1e-3, op.dct_matrix(w))["A"] - c).max())
ok("Cor matched: random orthogonal pair = SparseTSF core", np.abs(md.matched(m, L, H, w, 1e-3, Q)["A"] - c).max())
ok("Cor swift: SWIFT core = SparseTSF core at w=2", np.abs(md.swift(m, L, H, 0, 1e-3)["A"] - md.klsf(m, L, H, 2, 1e-3, "core")["A"]).max())

# 6. at convergence every block is stationary: numerical gradient w.r.t. each parameter = 0
def num_grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        e = np.zeros_like(x); e[idx] = h
        g[idx] = (f(x + e) - f(x - e)) / (2 * h)
    return np.abs(g).max()

E4, S4, n4, r4 = md.period_geometry(L, H, 4)
kf = md.klsf(m, L, H, 4, 0.0, mode="full", sweeps=20000, tol=1e-16)
f0 = loss(kf["A"], m)
ok("KL-SF full: dLoss/dW = 0 at convergence (relative)",
   num_grad(lambda W: loss(S4 @ np.kron(kf["Gs"][0], W) @ E4, m), kf["Ws"][0]) / f0, 1e-6)
ok("KL-SF full: dLoss/dG = 0 at convergence (relative)",
   num_grad(lambda G: loss(S4 @ np.kron(G, kf["Ws"][0]) @ E4, m), kf["Gs"][0]) / f0, 1e-6)
kk = md.klsf(m, L, H, 4, 0.0, mode="kron", kron=(2, 2), sweeps=20000, tol=1e-16)
f0 = loss(kk["A"], m)
ok("KL-SF Kron: dLoss/dG1 = 0 at convergence (relative)",
   num_grad(lambda G1: loss(S4 @ np.kron(np.kron(G1, kk["G2"]), kk["Ws"][0]) @ E4, m), kk["G1"]) / f0, 1e-6)
ok("KL-SF Kron: dLoss/dG2 = 0 at convergence (relative)",
   num_grad(lambda G2: loss(S4 @ np.kron(np.kron(kk["G1"], G2), kk["Ws"][0]) @ E4, m), kk["G2"]) / f0, 1e-6)

kb = md.klsf(m, L, H, 4, 0.0, mode="banded", sweeps=20000, tol=1e-16)
Sb = md.shifts(4, 2)
A_b = lambda g, W: S4 @ np.kron(np.eye(4) + np.einsum("d,dij->ij", g, Sb), W) @ E4
f0 = loss(kb["A"], m)
ok("KL-SF-banded: dLoss/dg = 0 at convergence (relative)", num_grad(lambda g: loss(A_b(g, kb["Ws"][0]), m), kb["g"]) / f0, 1e-6)
ok("KL-SF-banded: G is banded Toeplitz, 2*(w//2)+1 taps",
   np.abs(kb["Gs"][0] - np.eye(4) - np.einsum("d,dij->ij", kb["g"], Sb)).max())

r = md.sparsetsf(m, L, H, w, 0.0, sweeps=20000, tol=1e-16)
A_sp = lambda W, k: S4 @ np.kron(np.eye(w), W) @ E4 @ (np.eye(L) + op.conv_matrix(k, L, w // 2))
f0 = loss(r["A"], m)
ok("SparseTSF: dLoss/dkernel = 0 at convergence (relative)", num_grad(lambda k: loss(A_sp(r["W"], k), m), r["kernel"]) / f0, 1e-6)
ok("SparseTSF: dLoss/dW = 0 at convergence (relative)", num_grad(lambda W: loss(A_sp(W, r["kernel"]), m), r["W"]) / f0, 1e-6)

s = md.swift(m, L, H, 3, 0.0, sweeps=20000, tol=1e-16)
A_sw = lambda W, K: op.haar_analysis(H).T @ np.kron(np.eye(2), W) @ (np.eye(L) + op.band_conv_matrix(K, L // 2)) @ op.haar_analysis(L)
f0 = loss(s["A"], m)
ok("SWIFT-Linear: dLoss/dK = 0 at convergence (relative)", num_grad(lambda K: loss(A_sw(s["W"], K), m), s["K"]) / f0, 1e-6)
ok("SWIFT-Linear: dLoss/dW = 0 at convergence (relative)", num_grad(lambda W: loss(A_sw(W, s["K"]), m), s["W"]) / f0, 1e-6)

# 7. ALS: the penalized objective (fixed ridge strengths) is non-increasing over sweeps
def mono(hist):
    return max(max(np.diff(hist)), 0) / abs(hist[0])
for mode in ["full", "kron", "banded"]:
    f = md.klsf(m, L, H, 4, 1e-2, mode=mode, kron=(2, 2), sweeps=60, tol=0)
    ok(f"ALS KL-SF {mode}: penalized objective non-increasing", mono(f["objective"]), 1e-12)
for solver in ["als", "lbfgs"]:
    f = md.sparsetsf(m, L, H, w, 1e-2, sweeps=60, tol=0, solver=solver)
    ok(f"{solver.upper()} SparseTSF: penalized objective non-increasing", mono(f["objective"]), 1e-12)
    f = md.swift(m, L, H, 3, 1e-2, sweeps=60, tol=0, solver=solver)
    ok(f"{solver.upper()} SWIFT-Linear: penalized objective non-increasing", mono(f["objective"]), 1e-12)
# kernel models are non-convex: L-BFGS and ALS may stop at different stationary points

# 7b. budgets of KL-SF-banded; the core is nested in every KL-SF variant
for w_ in (2, 4, 6, 8):
    Lw, Hw = 24 * w_, 4 * w_
    Xw = rng.standard_normal((300, Lw)); Yw = Xw @ rng.standard_normal((Lw, Hw)) * 0.1 + rng.standard_normal((300, Hw))
    mw = dict(Sxx=Xw.T @ Xw, Sxy=Xw.T @ Yw, syy=(Yw ** 2).sum(0), N=300)
    pb = md.klsf(mw, Lw, Hw, w_, 1e-3, mode="banded", sweeps=3)["params"]
    ps = md.sparsetsf(mw, Lw, Hw, w_, 1e-3, sweeps=3)["params"]
    ok(f"params: KL-SF-banded = SparseTSF at w={w_} ({pb} vs {ps})", abs(pb - ps), 0.5)
c0 = loss(md.klsf(m, L, H, 4, 0.0, mode="core")["A"], m)
for mode, kw in [("banded", {}), ("lowrank", dict(k=1)), ("full", {})]:
    f = md.klsf(m, L, H, 4, 0.0, mode=mode, sweeps=200, **kw)
    ok(f"KL-SF {mode}{kw.get('k', '')}: train SSE <= SparseTSF core", max(loss(f["A"], m) - c0, 0) / c0, 1e-12)

# 8. building blocks follow the PyTorch semantics of the original code
x = rng.standard_normal(L); kern = rng.standard_normal(5)
ok("Conv1d(padding=2) = Toeplitz conv_matrix", np.abs(op.conv_matrix(kern, L, 2) @ x - np.correlate(np.pad(x, 2), kern, "valid")).max())
Kb = rng.standard_normal((2, 2, 3)); yb = rng.standard_normal((2, L // 2))
ref = np.stack([sum(np.correlate(np.pad(yb[cp], 1), Kb[c, cp], "valid") for cp in range(2)) for c in range(2)])
ok("Conv1d(2,2,3,padding=1) = band_conv_matrix", np.abs(op.band_conv_matrix(Kb, L // 2) @ yb.reshape(-1) - ref.reshape(-1)).max())
ok("P_in x = x.reshape(n, w).T (SparseTSF downsampling)", np.abs(op.perm(L, 4) @ x - x.reshape(-1, 4).T.reshape(-1)).max())
Yp = rng.standard_normal((4, H // 4))
ok("P_out^T vec(Y) = Y.T.reshape(-1) (SparseTSF upsampling)", np.abs(op.perm(H, 4).T @ Yp.reshape(-1) - Yp.T.reshape(-1)).max())
try:
    import pywt
    cA, cD = pywt.dwt(x, "haar", mode="zero")
    ok("E_H x = pywt.dwt(x, 'haar') (pytorch_wavelets convention)", np.abs(op.haar_analysis(L) @ x - np.r_[cA, cD]).max())
    yy = rng.standard_normal(H)
    ok("E_H^T y = pywt.idwt (inverse Haar)", np.abs(op.haar_analysis(H).T @ yy - pywt.idwt(yy[:H // 2], yy[H // 2:], "haar", mode="zero")).max())
except ImportError:
    print("skip  pywt not installed (pip install PyWavelets)")
