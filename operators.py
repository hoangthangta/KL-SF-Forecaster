"""Matrices of the DSF operators (P_in, P_out, Conv1d, Haar, DCT) and the diagnostics
(phase-block form, leakage / dispersion, Kronecker error).

Index convention: (P_in X)_{(j-1)n+b} = x_{j+(b-1)w}. Conv1d and Haar follow PyTorch and
pytorch_wavelets; verify_original.py checks them against the original modules.
"""
import numpy as np
import scipy.sparse as sp


# ---------------------------------------------------------------- rearrangements
def perm(T, w):
    """P in {0,1}^{T x T}: stacks the w phases of a length-T vector (Eq. perm)."""
    n = T // w
    assert n * w == T
    P = np.zeros((T, T))
    for j in range(w):
        for b in range(n):
            P[j * n + b, j + b * w] = 1.0
    return P


def crop(L, Lp):
    """C in R^{Lp x L}: keeps the most recent Lp steps of a length-L window."""
    C = np.zeros((Lp, L))
    C[:, L - Lp:] = np.eye(Lp)
    return C


def conv_matrix(kernel, T, pad):
    """Toeplitz matrix of nn.Conv1d(1,1,K,padding=pad,bias=False) on length T."""
    G = np.zeros((T, T))
    for u, k in enumerate(kernel):
        s = u - pad
        idx = np.arange(T)
        ok = (idx + s >= 0) & (idx + s < T)
        G[idx[ok], idx[ok] + s] += k
    return G


def conv_sparse(kernel, T, pad):
    """Sparse (banded) version of conv_matrix."""
    offs = [u - pad for u in range(len(kernel))]
    return sp.diags([np.full(T - abs(s), k) for s, k in zip(offs, kernel)], offs, shape=(T, T), format="csr")


def band_conv_sparse(K, m):
    """Sparse version of band_conv_matrix."""
    pad = (K.shape[2] - 1) // 2
    return sp.bmat([[conv_sparse(K[c, cp], m, pad) for cp in range(2)] for c in range(2)], format="csr")


def band_conv_matrix(K, m):
    """nn.Conv1d(2,2,kappa,padding=(kappa-1)//2,bias=False) on the stacked Haar bands
    [yl; yh] (each length m). K has shape (2, 2, kappa) = (out, in, tap)."""
    kappa = K.shape[2]
    pad = (kappa - 1) // 2
    G = np.zeros((2 * m, 2 * m))
    for c in range(2):
        for cp in range(2):
            G[c * m:(c + 1) * m, cp * m:(cp + 1) * m] = conv_matrix(K[c, cp], m, pad)
    return G


def haar_analysis(T):
    """E_H = (Psi_2 kron I_{T/2}) P^{(2)} in R^{T x T}; rows: [cA; cD]."""
    Psi = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    return np.kron(Psi, np.eye(T // 2)) @ perm(T, 2)


def dct_matrix(M):
    """Orthonormal DCT-II, rows are basis vectors (U U^T = I)."""
    k = np.arange(M)[:, None]; j = np.arange(M)[None, :]
    U = np.cos(np.pi * (j + 0.5) * k / M) * np.sqrt(2.0 / M)
    U[0] /= np.sqrt(2.0)
    return U


# ---------------------------------------------------------------- phase-block form
def phase_blocks(A, w):
    """A in R^{Hx x L'} with w | Hx and w | L'. Returns B[i, j] = A~_{ij} in R^{r x n}."""
    Hx, Lp = A.shape
    At = perm(Hx, w) @ A @ perm(Lp, w).T
    r, n = Hx // w, Lp // w
    return At.reshape(w, r, w, n).transpose(0, 2, 1, 3)


def leakage_dispersion(A, w):
    """Theorem leak: returns (leakage, dispersion, energy) of A."""
    B = phase_blocks(A, w)
    energy = float((A ** 2).sum())
    diag = np.stack([B[i, i] for i in range(w)])
    off = float((B ** 2).sum() - (diag ** 2).sum())
    disp = float(((diag - diag.mean(0)) ** 2).sum())
    return off, disp, energy


def kron_error(A, w, K=1):
    """Theorem kron: min over sums of K Kronecker terms = sum_{k>K} sigma_k^2 of R(A~)."""
    B = phase_blocks(A, w)
    R = B.reshape(w * w, -1)
    s = np.linalg.svd(R, compute_uv=False)
    return float((s[K:] ** 2).sum())
