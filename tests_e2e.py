"""Checks of the end-to-end modules (needs PyTorch and the two repositories).

    python tests_e2e.py --data ./dataset --sparsetsf ./original/SparseTSF --swift ./original/SWIFT
"""
import argparse

import numpy as np
import torch

import data
import e2e_config as ec
import e2e_models as em
import e2e_train as et
import operators as op

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset")
ap.add_argument("--sparsetsf", default="./original/SparseTSF", help="path of the SparseTSF repository")
ap.add_argument("--swift", default="./original/SWIFT", help="path of the SWIFT repository")
a = ap.parse_args()
torch.set_default_dtype(torch.float64)
ok = lambda name, err, tol=1e-10: print(f"{'PASS' if err < tol else 'FAIL'}  {name:62s} {err:.2e}")


@torch.no_grad()
def matrix_of(model, L, H):
    X = torch.eye(L).reshape(L, L, 1)
    return model(X).reshape(L, H).T.numpy()


def raw(A, L):
    return A @ (np.eye(L) - np.ones((L, L)) / L) + np.ones((A.shape[0], L)) / L


# 1. KL-SF module = P_out^T (G kron W) P_in C on the centred window, every coupling
for (L, H, w, kron) in [(720, 96, 24, None), (720, 336, 96, (24, 4)), (720, 192, 144, (24, 6))]:
    for mode in ["core", "full", "lowrank", "banded", "kron"]:
        if mode == "kron" and kron is None:
            continue
        m = em.KLSF(L, H, w, mode, k=2, kron=kron)
        if mode == "banded":
            ok(f"KL-SF-banded w={w}: taps = SparseTSF conv size {1 + 2 * (w // 2)}", abs(m.g.numel() - (1 + 2 * (w // 2))), 0.5)
        with torch.no_grad():
            for p in m.parameters():
                p.normal_()
        G = m.coupling().detach().numpy(); W = m.linear.weight.detach().numpy()
        Lp, Hx = (L // w) * w, -(-H // w) * w
        A = (op.perm(Hx, w).T @ np.kron(G, W) @ op.perm(Lp, w) @ op.crop(L, Lp))[:H]
        ok(f"KL-SF {mode:7s} L={L} H={H} w={w}: module = P_out^T (G kron W) P_in C", np.abs(matrix_of(m, L, H) - raw(A, L)).max())

# 2. KL-SF core with the weights of the original SparseTSF (conv set to 0) = original SparseTSF
from types import SimpleNamespace
S = em.original("SparseTSF", a.sparsetsf)
for L, H, w in [(720, 96, 24), (720, 720, 24), (720, 192, 4)]:
    orig = S.Model(SimpleNamespace(seq_len=L, pred_len=H, enc_in=1, period_len=w, d_model=128, model_type="linear")).double()
    m = em.KLSF(L, H, w, "core").double()
    with torch.no_grad():
        orig.conv1d.weight.zero_()
        orig.linear.weight.normal_()
        m.linear.weight.copy_(orig.linear.weight)
    ok(f"KL-SF core = original SparseTSF without conv, L={L} H={H} w={w}", np.abs(matrix_of(m, L, H) - matrix_of(orig, L, H)).max())

# 3. builders: original modules and hyper-parameters of the scripts
repos = dict(sparsetsf=a.sparsetsf, swift=a.swift)
for name in ec.MODELS:
    mod, hp = em.build(name, "ETTm1", 336, 7, repos)
    if mod is None:
        print(f"skip  {name} (not defined for ETTm1)"); continue
    y = mod.float()(torch.randn(4, ec.SEQ_LEN, 7, dtype=torch.float32))
    ok(f"build {name:15s} ETTm1 H=336: output shape (4, 336, 7)", float(tuple(y.shape) != (4, 336, 7)))

# 3b. budget: KL-SF-B and KL-SF-banded have exactly the trainable parameters of the original SparseTSF
cnt = lambda mod: sum(p.numel() for p in mod.parameters() if p.requires_grad)
for ds, name in [("ETTh1", "KL-SF-B"), ("Electricity", "KL-SF-B"), ("ETTm1", "KL-SF-B"), ("Weather", "KL-SF-B"),
                 ("ETTh1", "KL-SF-banded"), ("Weather", "KL-SF-banded")]:
    for H in (96, 720):
        p_kl, p_st = cnt(em.build(name, ds, H, 7, repos)[0]), cnt(em.build("SparseTSF", ds, H, 7, repos)[0])
        ok(f"params {name} = SparseTSF, {ds} H={H} ({p_kl} vs {p_st})", abs(p_kl - p_st), 0.5)

# 4. windows of the e2e Dataset = data.py windows (and the original loader, via verify_original.py)
torch.set_default_dtype(torch.float32)
sp = data.load("ETTh1", a.data)
ds = et.Windows(sp["test"], 720, 96)
x0, y0 = ds[0]; x1, y1 = ds[len(ds) - 1]
err = max(np.abs(x0.numpy() - sp["test"][:, :720].T).max(), np.abs(y1.numpy() - sp["test"][:, -96:].T).max())
ok(f"Windows ETTh1 test: {len(ds)} windows, first/last = data.py (float32)", err + abs(len(ds) - 2785), 1e-6)

# 5. a few training epochs reduce the loss (KL-SF-B, ETTh1, H=96)
import e2e_config
e2e_config.EPOCHS = 3
row, hist = et.run_one("KL-SF-B", "ETTh1", 96, 2023, sp, repos, "cuda" if torch.cuda.is_available() else "cpu", 0, "/tmp")
ok("3 epochs of KL-SF-B on ETTh1: train loss decreases", float(hist[-1]["train_loss"] >= hist[0]["train_loss"]))
print(f"      test MSE after 3 epochs: {row['test_mse']:.4f}")
