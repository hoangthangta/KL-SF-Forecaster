"""KL-SF variants as nn.Modules (end-to-end training).

One branch: E = phase split P_in [+ SparseTSF conv], one shared predictor W (K terms = stacked W),
S = phase coupling G, then P_out^T. Couplings: 'none' (G = I, SparseTSF core),
'broadcast' (c I + 1 v^T), 'full', 'lowrank' (I + U V^T), 'banded' (I + banded Toeplitz).
Every G starts at I, so training starts from the SparseTSF core.
Suffixes: '+ST' adds the SparseTSF conv; '+SW' adds the SWIFT bias, RevIN and dropout.
SparseTSF and SWIFT themselves are the original modules (e2e_models.original).
"""
import torch
import torch.nn as nn


class Branch(nn.Module):
    def __init__(self, L, H, w, syn="none", ana_bc=False, K=1, k=1, q=None, conv=False, bias=False,
                 dropout=0.0):
        super().__init__()
        self.L, self.H, self.w, self.syn, self.ana_bc, self.K = L, H, w, syn, ana_bc, K
        self.Lp = (L // w) * w
        self.n = self.Lp // w
        self.Hx = -(-H // w) * w
        self.r = self.Hx // w
        n, r = self.n, self.r
        if q is None:
            self.W = nn.ModuleList([nn.Linear(n, r, bias=bias) for _ in range(K)])
        else:                                                   # low-rank shared predictor W = B A
            self.W = nn.ModuleList([nn.Sequential(nn.Linear(n, q, bias=False), nn.Linear(q, r, bias=bias))
                                    for _ in range(K)])
        self.conv = nn.Conv1d(1, 1, 1 + 2 * (w // 2), padding=w // 2, bias=False) if conv else None
        self.drop = nn.Dropout(dropout) if dropout > 0 else None
        self.coup = nn.ParameterDict()
        if ana_bc:
            self.coup["a"] = nn.Parameter(torch.zeros(w))
        if K > 1:
            assert syn == "full"
            G = torch.zeros(K, w, w)
            G[0] = torch.eye(w)
            G[1:] = 0.01 * torch.randn(K - 1, w, w)
            self.coup["G"] = nn.Parameter(G)
        elif syn == "full":
            self.coup["G"] = nn.Parameter(torch.eye(w)[None])
        elif syn == "broadcast":
            self.coup["c"] = nn.Parameter(torch.ones(1))
            self.coup["v"] = nn.Parameter(torch.zeros(w))
        elif syn == "lowrank":
            self.coup["U"] = nn.Parameter(0.01 * torch.randn(w, k))
            self.coup["V"] = nn.Parameter(torch.zeros(w, k))
        elif syn == "banded":
            b = w // 2
            self.coup["g"] = nn.Parameter(torch.zeros(2 * b + 1))
            self.register_buffer("S", torch.stack([torch.diag(torch.ones(w - abs(d - b)), d - b)
                                                   for d in range(2 * b + 1)]))
        elif syn != "none":
            raise ValueError(syn)
        for p in self.coup.values():
            p._coupling = True

    def coupling(self):
        """G (or the stack G_l) as a dense tensor; None for G = I."""
        if "G" in self.coup:
            return self.coup["G"]
        ref = next(self.parameters())
        I = torch.eye(self.w, device=ref.device, dtype=ref.dtype)
        if self.syn == "broadcast":
            return (self.coup["c"] * I + torch.outer(torch.ones_like(self.coup["v"]), self.coup["v"]))[None]
        if self.syn == "lowrank":
            return (I + self.coup["U"] @ self.coup["V"].T)[None]
        if self.syn == "banded":
            return (I + torch.einsum("d,dij->ij", self.coup["g"], self.S.to(ref.dtype)))[None]
        return None

    def forward(self, x):                                        # x: (BC, L), normalised
        if self.conv is not None:
            x = self.conv(x[:, None, :])[:, 0, :] + x
        z = x[:, self.L - self.Lp:].reshape(-1, self.n, self.w).permute(0, 2, 1)   # (BC, w, n)
        if self.ana_bc:
            z = z + self.coup["a"][None, :, None] * z.sum(1, keepdim=True)
        if self.drop is not None:
            z = self.drop(z)
        G = self.coupling()
        if G is None:
            y = self.W[0](z)
        else:
            y = sum(torch.einsum("ij,bjr->bir", G[l], self.W[l](z)) for l in range(self.K))
        return y.permute(0, 2, 1).reshape(-1, self.Hx)[:, :self.H]


class KLSFX(nn.Module):
    """Sum of DSF branches with window-mean removal, or RevIN of the SWIFT repository ('+SW')."""

    def __init__(self, branches, revin=None):
        super().__init__()
        self.branches = nn.ModuleList(branches)
        self.revin = revin

    def forward(self, x):                                        # (B, L, C) -> (B, H, C)
        B, L, C = x.shape
        if self.revin is not None:
            x = self.revin(x, "norm")
            mean = 0.0
            x = x.permute(0, 2, 1).reshape(B * C, L)
        else:
            x = x.permute(0, 2, 1).reshape(B * C, L)
            mean = x.mean(1, keepdim=True)
            x = x - mean
        y = sum(b(x) for b in self.branches) + mean
        y = y.reshape(B, C, -1).permute(0, 2, 1)
        return self.revin(y, "denorm") if self.revin is not None else y

    def operator(self):
        """Dense H x L matrix of the linear map on centred inputs (tests; no bias, no RevIN)."""
        L = self.branches[0].L
        with torch.no_grad():
            e = torch.eye(L, dtype=next(self.parameters()).dtype)
            return sum(b(e) for b in self.branches).T


# ---------------------------------------------------------------- registry
def swift_params(L, H):
    """Parameters of the SWIFT-Linear predictor without bias: (L/2)(H/2)."""
    return (L // 2) * (H // 2)


BASE = {
    # name: (role, branch specs); w = None means the KL-SF period of the dataset (e2e_config.KLSF_W)
    # main variants, one per budget cell, along the K axis (number of Kronecker terms)
    "KL-SF-B":      ("S", [dict(syn="broadcast")]),                       # G = cI + 1v^T, K = 1
    "KL-SF-K2":     ("light", [dict(syn="full", K=2)]),                   # 2 terms, full G
    "KL-SF-K8":     ("W", [dict(syn="full", K=8, w=4, q="auto")]),        # 8 terms at w = 4, low-rank W
    # ablation along the G axis at K = 1
    "KL-SF-banded": ("ablation", [dict(syn="banded")]),                   # local coupling (control)
    "KL-SF-R1":     ("ablation", [dict(syn="lowrank", k=1)]),             # G = I + u v^T
    "KL-SF-full":   ("ablation", [dict(syn="full")]),                     # any G
    # kept for reproducibility, not in the paper's default runs
    "KL-SF-R2":     ("extra", [dict(syn="lowrank", k=2)]),                # G = I + D, rank 2
    "KL-SF-B2":     ("extra", [dict(syn="broadcast", ana_bc=True)]),      # two-sided broadcast
    "KL-SF-K4w4":   ("extra", [dict(syn="full", K=4, w=4)]),              # 4 terms at w = 4, full W
}
SUFFIXES = ("", " +ST", " +SW")


def parse(name):
    """'KL-SF-K2 +SW (w=4)' -> ('KL-SF-K2', '+SW', 4)."""
    rest, _, wtag = name.partition(" (w=")
    w = int(wtag.rstrip(")")) if wtag else None
    for suf in (" +ST", " +SW"):
        if rest.endswith(suf):
            return rest[:-len(suf)], suf.strip(), w
    return rest, "", w


def is_family(name):
    return parse(name)[0] in BASE


def build(name, L, H, w_klsf, swift_hp=None, C=1, revin_cls=None):
    """Returns (module, budget cell, branch periods); swift_hp is needed for '+SW'."""
    base, extra, w_name = parse(name)
    cell, spec = BASE[base]
    sw = extra == "+SW"
    branches = []
    for kw in spec:
        kw = dict(kw)
        w = kw.pop("w", None) or w_name or w_klsf
        if kw.get("q") == "auto":                              # low-rank W filling the SWIFT budget
            n, r, K = L // w, -(-H // w), kw["K"]
            per_term = swift_params(L, H) / K - w * w - (r if sw else 0)
            kw["q"] = max(1, int(per_term // (n + r)))
        if extra == "+ST":
            kw["conv"] = True
        if sw:
            kw["bias"] = True
            if swift_hp["use_dropout"]:
                kw["dropout"] = swift_hp["dropout"]
        branches.append(Branch(L, H, w, **kw))
    revin = revin_cls(C, affine=True, subtract_last=False) if (sw and swift_hp["revin"]) else None
    return KLSFX(branches, revin), cell, [b.w for b in branches]


def macs(model):
    """Multiply-accumulates per forecast of one channel (linear parts, dense count)."""
    total = 0
    for b in model.branches:
        n, r, w = b.n, b.r, b.w
        for Wl in b.W:
            total += w * sum(m.weight.numel() for m in Wl.modules() if isinstance(m, nn.Linear))
        if b.conv is not None:
            total += b.L * b.conv.weight.numel()
        if b.ana_bc:
            total += 2 * w * n
        if b.K > 1 or b.syn in ("full", "banded"):
            total += b.K * w * w * r
        elif b.syn in ("broadcast", "lowrank"):
            total += 3 * w * r
    return total
