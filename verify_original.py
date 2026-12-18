"""Check that the matrices of this code equal the original SparseTSF and SWIFT-Linear modules
(random weights, SWIFT bias 0) and that data.py equals the original Dataset classes.

    python verify_original.py --data ./dataset
"""
import argparse
import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import torch

import config
import data
import operators as op


def load_module(path, name, root):
    sys.path.insert(0, root)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.path.pop(0)
    for k in [k for k in sys.modules if k.startswith(("layers", "utils", "data_provider"))]:
        del sys.modules[k]                                   # the two repos share package names
    return mod


@torch.no_grad()
def matrix_of(model, L, H):
    """Forecasting matrix of an nn.Module acting on raw (un-normalized) windows."""
    X = torch.eye(L, dtype=torch.float64).reshape(L, L, 1)  # batch of unit vectors, 1 channel
    return model(X).reshape(L, H).T.numpy()


def raw(A, L):
    """y = A (x - mean x) + mean x  ->  matrix on the raw window."""
    H = A.shape[0]
    return A @ (np.eye(L) - np.ones((L, L)) / L) + np.ones((H, L)) / L


def check(name, err):
    print(f"{'PASS' if err < 1e-10 else 'FAIL'}  {name:55s} max|diff| = {err:.2e}")


@torch.no_grad()                                             # weights are set in place below
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparsetsf", default="./original/SparseTSF", help="path of the SparseTSF repository")
    ap.add_argument("--swift", default="./original/SWIFT", help="path of the SWIFT repository")
    ap.add_argument("--data", default=None)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)

    # ------------------------------------------------ SparseTSF (linear)
    S = load_module(f"{a.sparsetsf}/models/SparseTSF.py", "sparsetsf_model", a.sparsetsf)
    for L, H, w in [(720, 96, 24), (720, 720, 24), (720, 96, 4), (672, 192, 96), (720, 720, 144)]:
        cfg = SimpleNamespace(seq_len=L, pred_len=H, enc_in=1, period_len=w, d_model=128, model_type="linear")
        mdl = S.Model(cfg).double().eval()
        for p in mdl.parameters():
            p.normal_()
        W = mdl.linear.weight.numpy()                        # (H/w, L/w) = (r, n)
        k = mdl.conv1d.weight.numpy()[0, 0]
        A = op.perm(H, w).T @ np.kron(np.eye(w), W) @ op.perm(L, w) @ (np.eye(L) + op.conv_matrix(k, L, w // 2))
        check(f"SparseTSF   L={L} H={H} w={w}", np.abs(matrix_of(mdl, L, H) - raw(A, L)).max())

    # ------------------------------------------------ SWIFT-Linear (--no_revin)
    Wm = load_module(f"{a.swift}/models/SWIFT_Linear.py", "swift_model", a.swift)
    for L, H, kappa in [(720, 96, 13), (720, 720, 3), (720, 192, 5), (720, 336, 17), (720, 96, 25)]:
        cfg = SimpleNamespace(seq_len=L, pred_len=H, enc_in=1, conv_kernel=kappa, use_convdropout=False,
                              conv_dropout=0.0, hidden_size=128, not_independent=False, no_revin=True)
        mdl = Wm.Model(cfg).double().eval()
        for p in mdl.parameters():
            p.normal_()
        mdl.yl_upsampler.bias.zero_()
        W = mdl.yl_upsampler.weight.numpy()                  # (H/2, L/2)
        K = mdl.conv.weight.numpy()                          # (2, 2, kappa) = (out, in, tap)
        A = op.haar_analysis(H).T @ np.kron(np.eye(2), W) @ (np.eye(L) + op.band_conv_matrix(K, L // 2)) @ op.haar_analysis(L)
        check(f"SWIFT-Linear L={L} H={H} kappa={kappa}", np.abs(matrix_of(mdl, L, H) - raw(A, L)).max())

    # ------------------------------------------------ data pipeline
    if a.data:
        D = load_module(f"{a.sparsetsf}/data_provider/data_loader.py", "dl", a.sparsetsf)
        cls = {"ett_h": D.Dataset_ETT_hour, "ett_m": D.Dataset_ETT_minute, "custom": D.Dataset_Custom}
        for name, cfg in config.DATASETS.items():
            try:
                splits = data.load(name, a.data)
            except FileNotFoundError:
                print(f"skip {name}: file not found"); continue
            for flag in ["train", "val", "test"]:
                ds = cls[cfg["split"]](a.data, flag=flag, size=[config.L, 0, 96], features="M",
                                        data_path=cfg["file"], target=config.TARGET)
                ser = splits[flag]
                n_ours = ser.shape[1] - config.L - 96 + 1
                x0, y0, *_ = ds[0]; x1, y1, *_ = ds[len(ds) - 1]
                e = max(np.abs(x0 - ser[:, :config.L].T).max(), np.abs(y0 - ser[:, config.L:config.L + 96].T).max(),
                        np.abs(x1 - ser[:, -config.L - 96:-96].T).max(), np.abs(y1 - ser[:, -96:].T).max())
                check(f"data {name:7s} {flag:5s} windows {len(ds)} vs {n_ours}", e + abs(len(ds) - n_ours))


if __name__ == "__main__":
    main()
