"""Tests of the tracks and the KL-SF modules: operators, identity at start, track A baselines,
budgets, '+SW' extras, released modules untouched.

    python tests_klsf.py [--sparsetsf ./original/SparseTSF --swift ./original/SWIFT]
"""
import argparse
import os

import numpy as np
import torch

import e2e_config as ec
import e2e_klsf as kx
import e2e_models as em
import models as md

torch.set_default_dtype(torch.float64)
fails = []


def ok(name, err, tol):
    status = "PASS" if err <= tol else "FAIL"
    if status == "FAIL":
        fails.append(name)
    print(f"{status}  {name:76s} {err:.2e}")


def randomize(mod, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in mod.parameters():
            if p.requires_grad:
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
    return mod


def branch_operator(b):
    """Numpy H x L operator of one Branch (no bias) from models.period_geometry / compose."""
    L, H, w, n, r = b.L, b.H, b.w, b.n, b.r
    E0, S0, _, _ = md.period_geometry(L, H, w)
    E0 = np.asarray(E0.todense()) if hasattr(E0, "todense") else np.asarray(E0)
    if b.conv is not None:
        k, pad = b.conv.weight.detach().numpy().ravel(), w // 2
        T = np.eye(L)
        for t in range(L):
            for j in range(len(k)):
                if 0 <= t + j - pad < L:
                    T[t, t + j - pad] += k[j]
        E0 = E0 @ T
    if b.ana_bc:
        a = b.coup["a"].detach().numpy()
        E0 = np.kron(np.eye(w) + np.outer(a, np.ones(w)), np.eye(n)) @ E0
    Ws = []
    for Wl in b.W:
        mats = [m.weight.detach().numpy() for m in Wl.modules() if isinstance(m, torch.nn.Linear)]
        W = mats[0]
        for M in mats[1:]:
            W = M @ W
        Ws.append(W)
    if b.syn == "none":
        B = np.kron(np.eye(w), Ws[0])
    elif b.syn == "broadcast":                       # independent formula: c I + 1 v^T
        c, v = b.coup["c"].item(), b.coup["v"].detach().numpy()
        B = np.kron(c * np.eye(w) + np.outer(np.ones(w), v), Ws[0])
    else:
        G = b.coupling().detach().numpy()
        B = sum(np.kron(G[l], Ws[l]) for l in range(b.K))
    return md.compose(S0, B, E0)[:H]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparsetsf", default="./original/SparseTSF")
    ap.add_argument("--swift", default="./original/SWIFT")
    a = ap.parse_args()
    repos = dict(sparsetsf=a.sparsetsf, swift=a.swift)
    have_repos = os.path.isdir(a.sparsetsf) and os.path.isdir(a.swift)
    sw_hp = dict(lr=0.01, batch=32, kappa=3, dropout=0.1, use_dropout=True, revin=False)

    # 1. operators (small L), track A and +ST
    L = 96
    for w_day in (8, 6):
        for H in (16, 20):
            for base in kx.BASE:
                for extra in ("", " +ST"):
                    mod, _, _ = kx.build(base + extra, L, H, w_day, swift_hp=sw_hp)
                    randomize(mod, seed=H + w_day)
                    A_np = sum(branch_operator(b) for b in mod.branches)
                    ok(f"operator {base + extra}, w={w_day}, H={H}", np.abs(mod.operator().numpy() - A_np).max(),
                       1e-10)

    # 2. identity at initialisation (track A, cell S and light)
    torch.manual_seed(0)
    for base in ("KL-SF-B", "KL-SF-B2"):
        mod, _, _ = kx.build(base, L, 16, 8, swift_hp=sw_hp)
        b = mod.branches[0]
        core = kx.Branch(L, 16, 8)
        core.W[0].weight.data.copy_(b.W[0].weight.data)
        x = torch.randn(5, L)
        ok(f"init = SparseTSF core: {base}", (b(x) - core(x)).abs().max().item(), 1e-12)

    L = 720
    cnt = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
    if have_repos:
        # 3. track A baselines: original modules with extras off = DSF cores (Cor. swift for SWIFT)
        for ds, H in (("ETTh1", 96), ("ETTm1", 192), ("Weather", 336)):
            x = torch.randn(3, L, 2)
            st, hp = em.build("SparseTSF core", ds, H, 2, repos)
            st = randomize(st, 1).eval()
            core = kx.KLSFX([kx.Branch(L, H, hp["w"])])
            core.branches[0].W[0].weight.data.copy_(st.linear.weight.data)
            ok(f"SparseTSF core (original, conv off) = DSF core w={hp['w']}, {ds} H={H}",
               (st(x) - core(x)).abs().max().item(), 1e-10)
            ok(f"SparseTSF core: trainable params = n r, {ds} H={H}",
               abs(cnt(st) - (L // hp["w"]) * (H // hp["w"])), 0.5)
            sw, _ = em.build("SWIFT core", ds, H, 2, repos)
            sw = randomize(sw, 2).eval()
            core2 = kx.KLSFX([kx.Branch(L, H, 2)])
            core2.branches[0].W[0].weight.data.copy_(sw.yl_upsampler.weight.data)
            ok(f"Cor. swift: SWIFT core (original, extras off) = SparseTSF core at w=2, {ds} H={H}",
               (sw(x) - core2(x)).abs().max().item(), 1e-10)
            ok(f"SWIFT core: trainable params = (L/2)(H/2), {ds} H={H}", abs(cnt(sw) - (L // 2) * (H // 2)), 0.5)

        # 4. budgets per track and cell, 5. extras of track B
        for ds in ("ETTh1", "ETTm1", "Weather", "Electricity", "Traffic"):
            for H in (96, 336, 720):
                C = 7
                ref = {k: cnt(em.build(v, ds, H, C, repos)[0]) for k, v in ec.REFERENCE.items()}
                for track, final in (("A", ec.FINAL_A), ("B", ec.FINAL_B)):
                    for cell, m in final.items():
                        mod, hp = em.build(m, ds, H, C, repos)
                        p = cnt(mod)
                        if cell == "S":
                            w = hp["w"]
                            budget = (L // w) * (-(-H // w)) + 1 + 2 * (w // 2) + (w + 1 if track == "B" else 0)
                            ok(f"{track}/S {m}, {ds} H={H}: {p} <= {budget}", max(p - budget, 0), 0.5)
                        elif cell == "W":
                            sw_ref = ref[(track, "W")]
                            ok(f"{track}/W {m}, {ds} H={H}: {p} <= {sw_ref} + 1%",
                               max(p / sw_ref - 1.01, 0), 0)
                        else:
                            ok(f"{track}/light {m}, {ds} H={H}: {p} <= {ref[(track, 'W')]}",
                               max(p - ref[(track, "W")], 0), 0.5)
                        if track == "B" and m.endswith("+SW"):
                            s = ec.SWIFT[ds][H]
                            has_revin = mod.revin is not None
                            has_bias = all(any(l.bias is not None for l in Wl.modules() if isinstance(l, torch.nn.Linear))
                                           for b in mod.branches for Wl in b.W)
                            p_drop = [b.drop.p if b.drop is not None else 0.0 for b in mod.branches]
                            want = s["dropout"] if s["use_dropout"] else 0.0
                            ok(f"B +SW extras = SWIFT's, {ds} H={H} (RevIN {s['revin']}, dropout {want})",
                               int(has_revin != s["revin"]) + int(not has_bias) + max(abs(q - want) for q in p_drop), 0)

        # 5b. SWIFT-MLP: original module (models/SWIFT_MLP.py), hidden size and settings of the script
        for ds, H in (("Electricity", 192), ("Traffic", 720), ("ETTh1", 96)):
            mod, hp = em.build("SWIFT-MLP", ds, H, 7, repos)
            src = type(mod).__module__
            ok(f"SWIFT-MLP is the original module ({src}), {ds} H={H}", int(src != "orig_swift_mlp"), 0)
            lin = [m for m in mod.yl_upsampler if isinstance(m, torch.nn.Linear)]
            ok(f"SWIFT-MLP hidden size = {hp['hidden']} ({'script' if hp['released'] else 'ours'}), {ds} H={H}",
               int(lin[0].out_features != hp["hidden"]) + int(not isinstance(mod.yl_upsampler[1], torch.nn.ELU)), 0)
            want = ec.SWIFT_MLP_HIDDEN.get(ds, ec.SWIFT_MLP_HIDDEN["Electricity"])[H]
            ok(f"SWIFT-MLP hidden from electricity.sh / traffic.sh table, {ds} H={H}", abs(hp["hidden"] - want), 0)
            x = torch.randn(2, L, 7)
            ok(f"SWIFT-MLP forward shape, {ds} H={H}", int(tuple(mod(x).shape) != (2, H, 7)), 0)

        # 6. released baselines untouched
        for name in ("SparseTSF", "SWIFT-Linear", "SWIFT-MLP"):
            mod, hp = em.build(name, "ETTh1", 96, 7, repos)
            ok(f"{name}: no KL-SF coupling parameters", len([p for p in mod.parameters()
                                                             if getattr(p, "_coupling", False)]), 0)
            ok(f"{name}: no lr multiplier", int("coup_mult" in hp), 0)
            ok(f"{name}: every parameter trainable (nothing switched off)",
               sum(not p.requires_grad for p in mod.parameters()), 0)
    print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")


if __name__ == "__main__":
    main()
