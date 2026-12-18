"""DLinear, FITS, CycleNet and PatchTST: original modules with their released settings,
wrapped to map (B, L, C) to (B, H, C).
"""
import importlib.util
import math
import os
import sys
from types import SimpleNamespace

import torch.nn as nn

import sota_config as sc

MODELS = ["DLinear", "FITS", "CycleNet", "PatchTST"]
FILES = {"DLinear": "models/DLinear.py", "FITS": "models/FITS.py",
         "CycleNet": "models/CycleNet.py", "PatchTST": "models/PatchTST.py"}
_SHARED = ("models", "layers", "utils", "data_provider", "exp")
_CACHE, _CFG = {}, {}


def _load(model, root):
    if model not in _CACHE:
        repo = os.path.abspath(os.path.join(root, sc.REPOS[model]["repo"]))
        here = os.path.dirname(os.path.abspath(__file__))
        saved_path = list(sys.path)
        saved_mods = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] in _SHARED}
        # repositories share package names: import with the repository first, then restore
        sys.path[:] = [repo] + [p for p in saved_path if os.path.abspath(p or ".") != here]
        try:
            spec = importlib.util.spec_from_file_location(f"orig_{model.lower()}", os.path.join(repo, FILES[model]))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            sys.path[:] = saved_path
            for k in [k for k in sys.modules if k.split(".")[0] in _SHARED]:
                del sys.modules[k]
            sys.modules.update(saved_mods)
        _CACHE[model] = mod
    return _CACHE[model]


def config(model, dataset, H, root):
    if root not in _CFG:
        _CFG[root] = sc.load(root)
    try:
        return dict(_CFG[root][model][dataset][H])
    except KeyError:
        return None


class Wrapped(nn.Module):
    """forward(x, cyc) -> (B, H, C); full(x) -> FITS backcast+forecast (B, L+H, C)."""

    def __init__(self, kind, net, H):
        super().__init__()
        self.kind, self.net, self.H = kind, net, H

    def forward(self, x, cyc=None):
        if self.kind == "FITS":
            return self.net(x)[0][:, -self.H:, :]
        if self.kind == "CycleNet":
            return self.net(x, cyc)
        return self.net(x)[:, -self.H:, :]

    def full(self, x):
        return self.net(x)[0]


def build(model, dataset, H, C, root, seq_len=None):
    """Returns (wrapped model, hp). hp: seq_len, batch, lr, epochs, patience, lradj, pct_start,
    and model-specific fields (train_mode for FITS, cycle for CycleNet)."""
    cfg = config(model, dataset, H, root)
    if cfg is None:
        return None, None
    cfg.update(enc_in=C, pred_len=H)
    if seq_len:                                       # common look-back instead of the released one
        cfg["seq_len"] = seq_len
    batch = int(cfg["batch_size"])
    if model == "FITS":
        if not cfg.get("cut_freq"):                   # run_longExp_F.py
            cfg["cut_freq"] = int(cfg["seq_len"] // cfg["base_T"] + 1) * cfg["H_order"] + 10
        if not cfg.get("in_batch_augmentation") and not cfg.get("in_dataset_augmentation"):
            batch *= 2                                # run_longExp_F.py doubles the batch without augmentation
        cfg["individual"] = bool(cfg.get("individual"))
    net = _load(model, root).Model(SimpleNamespace(**cfg))
    hp = dict(seq_len=int(cfg["seq_len"]), batch=batch, lr=float(cfg["learning_rate"]),
              epochs=int(cfg["train_epochs"]), patience=int(cfg["patience"]), lradj=str(cfg["lradj"]),
              pct_start=float(cfg.get("pct_start") or 0.3), train_mode=int(cfg.get("train_mode") or 1),
              cycle=int(cfg.get("cycle") or 0), repo=model)
    return Wrapped(model, net, H), hp


def lr_at(model, lradj, lr0, epoch):
    """Learning rate set after `epoch` (1-based) by utils/tools.py of each repository."""
    if lradj == "type1":
        return lr0 * 0.5 ** (epoch - 1)
    if lradj == "type3":
        if model == "FITS":
            return lr0 * 0.95 ** (epoch - 1)
        rate = 0.9 if model == "PatchTST" else 0.8
        return lr0 if epoch < 3 else lr0 * rate ** (epoch - 3)
    if lradj == "constant":
        return lr0
    raise ValueError(f"{model}: lradj={lradj} not implemented")
