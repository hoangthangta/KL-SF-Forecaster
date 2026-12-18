"""Model builders for end-to-end training.

SparseTSF, SWIFT-Linear and SWIFT-MLP are imported from the original repositories.
KL-SF (legacy class) follows SparseTSF.py: centre, split into phases, shared Linear(n -> r),
phase coupling G (starts at I), back to time order. Its matrix is P_out^T (G kron W) P_in C
(checked by tests_e2e.py).
"""
import importlib.util
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn

import config
import e2e_klsf as kx
import e2e_config as ec


# ---------------------------------------------------------------- original modules
def load_module(path, name, root):
    sys.path.insert(0, root)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.path.pop(0)
    for k in [k for k in sys.modules if k.startswith(("layers", "utils", "data_provider"))]:
        del sys.modules[k]                                       # the two repos share package names
    return mod


_CACHE = {}


def original(kind, repo):
    key = (kind, repo)
    if key not in _CACHE:
        if kind == "SparseTSF":
            _CACHE[key] = load_module(f"{repo}/models/SparseTSF.py", "orig_sparsetsf", repo)
        elif kind == "SWIFT-MLP":
            _CACHE[key] = load_module(f"{repo}/models/SWIFT_MLP.py", "orig_swift_mlp", repo)
        elif kind == "RevIN":
            _CACHE[key] = load_module(f"{repo}/layers/RevIN.py", "orig_revin", repo)
        else:
            _CACHE[key] = load_module(f"{repo}/models/SWIFT_Linear.py", "orig_swift", repo)
    return _CACHE[key]


# ---------------------------------------------------------------- KL-SF
class KLSF(nn.Module):
    def __init__(self, seq_len, pred_len, period, mode="full", k=2, kron=None, band=None):
        super().__init__()
        self.L, self.H, self.w, self.mode = seq_len, pred_len, period, mode
        self.Lp = (seq_len // period) * period
        self.n = self.Lp // period
        self.Hx = -(-pred_len // period) * period
        self.r = self.Hx // period
        self.linear = nn.Linear(self.n, self.r, bias=False)          # shared W, as in SparseTSF
        w = period
        if mode == "full":
            self.G = nn.Parameter(torch.eye(w))
        elif mode == "lowrank":                                       # G = I + U V^T, D = 0 at start
            self.U = nn.Parameter(0.01 * torch.randn(w, k))
            self.V = nn.Parameter(torch.zeros(w, k))
        elif mode == "banded":                                        # G = I + sum_d g_d S_d, g = 0 at start
            b = w // 2 if band is None else band                      # 2b+1 taps = SparseTSF conv size
            self.g = nn.Parameter(torch.zeros(2 * b + 1))
            S = torch.stack([torch.diag(torch.ones(w - abs(d - b)), d - b) for d in range(2 * b + 1)])
            self.register_buffer("S", S)
        elif mode == "kron":                                          # G = G1 kron G2, phase j = a*M2 + b
            assert kron is not None and kron[0] * kron[1] == w
            self.G1 = nn.Parameter(torch.eye(kron[0]))
            self.G2 = nn.Parameter(torch.eye(kron[1]))
        elif mode != "core":
            raise ValueError(mode)

    def coupling(self):
        w = self.w
        if self.mode == "full":
            return self.G
        if self.mode == "lowrank":
            return torch.eye(w, device=self.U.device, dtype=self.U.dtype) + self.U @ self.V.T
        if self.mode == "kron":
            return torch.kron(self.G1, self.G2)
        if self.mode == "banded":
            return torch.eye(w, device=self.g.device, dtype=self.g.dtype) + torch.einsum("d,dij->ij", self.g, self.S.to(self.g.dtype))
        return torch.eye(w, device=self.linear.weight.device, dtype=self.linear.weight.dtype)

    def forward(self, x):
        B, L, C = x.shape
        x = x.permute(0, 2, 1).reshape(B * C, L)
        mean = x.mean(dim=1, keepdim=True)
        x = (x - mean)[:, L - self.Lp:]
        z = x.reshape(-1, self.n, self.w).permute(0, 2, 1)           # (BC, w, n): row j = phase j
        q = self.linear(z)                                            # (BC, w, r): W z_j
        y = torch.einsum("ij,bjr->bir", self.coupling(), q)          # y_i = sum_j G_ij W z_j
        y = y.permute(0, 2, 1).reshape(-1, self.Hx)[:, :self.H] + mean
        return y.reshape(B, C, self.H).permute(0, 2, 1)


# ---------------------------------------------------------------- builders
def _freeze_zero(p):
    with torch.no_grad():
        p.zero_()
    p.requires_grad_(False)


def pure_baseline(model, dataset, H, C, repos):
    """Track A: the original module with its extras switched off (window-mean removal kept).
    SparseTSF core: conv weight 0. SWIFT core: conv and bias 0, --no_revin, no dropout."""
    L = ec.SEQ_LEN
    if model == "SparseTSF core":
        hp = dict(ec.SPARSETSF[dataset])
        cfg = SimpleNamespace(seq_len=L, pred_len=H, enc_in=C, period_len=hp["w"], d_model=128,
                              model_type="linear")
        mod = original("SparseTSF", repos["sparsetsf"]).Model(cfg)
        _freeze_zero(mod.conv1d.weight)
        hp.update(track="A")
        return mod, hp
    sw = dict(ec.SWIFT[dataset][H])
    hp = dict(lr=sw["lr"], batch=sw["batch"], kappa=sw["kappa"], use_dropout=False, dropout=0.0, revin=False,
              track="A")
    cfg = SimpleNamespace(seq_len=L, pred_len=H, enc_in=C, conv_kernel=sw["kappa"], use_convdropout=False,
                          conv_dropout=0.0, hidden_size=128, not_independent=False, no_revin=True)
    mod = original("SWIFT", repos["swift"]).Model(cfg)
    _freeze_zero(mod.conv.weight)
    _freeze_zero(mod.yl_upsampler.bias)
    for p in mod.revin_layer.parameters():                        # unused with --no_revin
        p.requires_grad_(False)
    return mod, hp


def build(model, dataset, H, C, repos):
    """Returns (module, hyper-parameters dict) for one run."""
    L = ec.SEQ_LEN
    if model == "SparseTSF":
        hp = dict(ec.SPARSETSF[dataset])
        cfg = SimpleNamespace(seq_len=L, pred_len=H, enc_in=C, period_len=hp["w"], d_model=128,
                              model_type="linear")
        return original("SparseTSF", repos["sparsetsf"]).Model(cfg), hp
    if model == "SWIFT-Linear":
        hp = dict(ec.SWIFT[dataset][H])
        cfg = SimpleNamespace(seq_len=L, pred_len=H, enc_in=C, conv_kernel=hp["kappa"],
                              use_convdropout=hp["use_dropout"], conv_dropout=hp["dropout"],
                              hidden_size=128, not_independent=False, no_revin=not hp["revin"])
        return original("SWIFT", repos["swift"]).Model(cfg), hp
    if model == "SWIFT-MLP":                                      # track B, non-linear reference
        hp = dict(ec.SWIFT_MLP[dataset][H])
        cfg = SimpleNamespace(seq_len=L, pred_len=H, enc_in=C, conv_kernel=hp["kappa"],
                              use_convdropout=hp["use_dropout"], conv_dropout=hp["dropout"],
                              hidden_size=hp["hidden"], not_independent=False, no_revin=not hp["revin"])
        return original("SWIFT-MLP", repos["swift"]).Model(cfg), hp
    if model in ("SparseTSF core", "SWIFT core"):                # track A: original module, extras off
        return pure_baseline(model, dataset, H, C, repos)
    if kx.is_family(model):                                       # KL-SF family of e2e_klsf.py
        base, extra, w_name = kx.parse(model)
        cfg = config.DATASETS[dataset]
        sw_hp = dict(ec.SWIFT[dataset][H])
        # training settings of the compared baseline: SWIFT's for "+SW", SparseTSF's otherwise
        hp = dict(lr=sw_hp["lr"], batch=sw_hp["batch"]) if extra == "+SW" else dict(ec.SPARSETSF[dataset])
        w = w_name or ec.KLSF_W[dataset]
        revin_cls = original("RevIN", repos["swift"]).RevIN if (extra == "+SW" and sw_hp["revin"]) else None
        mod, cell, ws = kx.build(model, L, H, w, swift_hp=sw_hp, C=C, revin_cls=revin_cls)
        hp.update(w=w, cell=cell, track="B" if extra else "A", extra=extra or "-", branch_w=ws,
                  coup_mult=ec.KLSF_COUP_MULT)
        if extra == "+SW":
            hp.update(revin=sw_hp["revin"], dropout=sw_hp["dropout"] if sw_hp["use_dropout"] else 0)
        return mod, hp
    if model.startswith("KL-SF"):
        cfg = config.DATASETS[dataset]
        hp = dict(ec.SPARSETSF[dataset])
        base, _, wtag = model.partition(" (w=")
        if wtag:                                                      # "KL-SF full (w=4)": released period
            if cfg["w_released"] == cfg["w"]:
                return None, None                                     # same as the daily-period model
            hp["w"] = int(wtag.rstrip(")"))
        else:
            hp["w"] = cfg["w"]                                        # daily period
        mode, k = {"KL-SF full": ("full", None), "KL-SF low-rank": ("lowrank", config.LOWRANK_K),
                   "KL-SF rank-1": ("lowrank", 1), "KL-SF banded": ("banded", None),
                   "KL-SF Kron": ("kron", None), "KL-SF core": ("core", None)}[base]
        if mode == "kron" and cfg["kron"] is None:
            return None, None                                         # needs a composite period
        hp["k"] = k
        return KLSF(L, H, hp["w"], mode, k=k or 0, kron=cfg["kron"]), hp
    raise ValueError(model)


def macs(model, dataset, H, hp):
    """Multiply-accumulates per forecast of one channel (analytic, linear parts only)."""
    L = ec.SEQ_LEN
    if model == "SparseTSF":
        w = hp["w"]
        return L * (1 + 2 * (w // 2)) + w * (L // w) * (H // w)
    if model == "SWIFT-Linear":
        return 2 * 2 * hp["kappa"] * (L // 2) + 2 * (L // 2) * (H // 2) + 2 * L     # conv + linear + DWT/IDWT
    if model == "SWIFT-MLP":                                      # conv + two linear layers + DWT/IDWT
        return 2 * 2 * hp["kappa"] * (L // 2) + 2 * hp["hidden"] * (L // 2 + H // 2) + 2 * L
    if model == "SparseTSF core":
        w = hp["w"]
        return w * (L // w) * (H // w)
    if model == "SWIFT core":
        return 2 * (L // 2) * (H // 2) + 2 * L                         # linear + DWT/IDWT
    if "cell" in hp:                                                  # e2e_klsf.py family
        base, extra, w_name = kx.parse(model)
        return kx.macs(kx.build(model, L, H, hp["w"], swift_hp=dict(ec.SWIFT[dataset][H]))[0]) \
            if extra != "+SW" or not hp.get("revin") else \
            kx.macs(kx.build(model, L, H, hp["w"], swift_hp=dict(ec.SWIFT[dataset][H], revin=False))[0])
    w = hp["w"]
    n, r = L // w, -(-H // w)
    base = w * n * r
    model = model.partition(" (w=")[0]
    if model == "KL-SF full":
        return base + w * w * r
    if model in ("KL-SF low-rank", "KL-SF rank-1"):
        return base + 2 * w * hp["k"] * r
    if model == "KL-SF banded":
        return base + (2 * (w // 2) + 1) * w * r                      # dense product with the banded G
    if model == "KL-SF Kron":
        M1, M2 = config.DATASETS[dataset]["kron"]
        return base + (M1 * M1 * M2 + M1 * M2 * M2) * r
    return base
