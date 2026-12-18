"""LaTeX tables of the end-to-end runs (tracks A and B, ablation, cost) and e2e_tracks.csv
(budget-cell comparisons with Wilcoxon tests).

    python e2e_tables.py --res results_e2e > results_e2e/tables_e2e.tex
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="results_e2e")
a = ap.parse_args()
d = pd.read_csv(f"{a.res}/e2e.csv")
g = d.groupby(["dataset", "H", "model"]).agg(mse=("test_mse", "mean"), mse_sd=("test_mse", "std"),
                                              mae=("test_mae", "mean"), mae_sd=("test_mae", "std"),
                                              params=("params", "first"), macs=("macs", "first"),
                                              spe=("sec_per_epoch", "mean"), epochs=("epochs", "mean"),
                                              seeds=("seed", "count")).reset_index()
g.to_csv(f"{a.res}/e2e_summary.csv", index=False)
import e2e_config as ec

DISPLAY = {"SparseTSF core": "SparseTSF core", "SWIFT core": "SWIFT core", "SparseTSF": "SparseTSF",
           "SWIFT-Linear": "SWIFT-Linear", "SWIFT-MLP": "SWIFT-MLP",
           "KL-SF-B": "KL-SF-B", "KL-SF-K2": "KL-SF-K2", "KL-SF-K8": "KL-SF-K8",
           "KL-SF-B +ST": "KL-SF-B", "KL-SF-K2 +SW": "KL-SF-K2", "KL-SF-K8 +SW": "KL-SF-K8",
           "KL-SF-banded": "banded", "KL-SF-R1": "rank-1", "KL-SF-full": "full"}
lab = lambda m: DISPLAY.get(m, m)


def table(models, title, best_from=None):
    """mean +- std over seeds per dataset and horizon; bold = best of best_from (default: all)."""
    models = [m for m in models if m in set(d.model)]
    best_from = [m for m in (best_from or models) if m in models]
    print(f"% ---- {title}")
    print(r"\begin{tabular}{@{}ll" + "c" * len(models) + "@{}}\n\\toprule")
    print(" & $H$ & " + " & ".join(lab(m) for m in models) + r"\\" + "\n\\midrule")
    for ds, gd in g.groupby("dataset", sort=False):
        for i, (H, gh) in enumerate(gd.groupby("H")):
            t_ = gh.set_index("model")
            cand = t_.loc[t_.index.isin(best_from)]
            best = cand.mse.idxmin() if len(cand) else None
            cells = []
            for m in models:
                if m not in t_.index:
                    cells.append("--"); continue
                v = f"{t_.loc[m, 'mse']:.4f}$\\pm${t_.loc[m, 'mse_sd']:.4f}"
                cells.append(r"\textbf{" + v + "}" if m == best else v)
            lead = (r"\multirow{%d}{*}{%s}" % (gd.H.nunique(), ds)) if i == 0 else ""
            print(f"{lead} & {H} & " + " & ".join(cells) + r" \\")
        print(r"\midrule")
    print(r"\bottomrule" + "\n" + r"\end{tabular}")


table(ec.TRACK_A, "Track A, pure DSF: references and KL-SF main variants")
table(ec.TRACK_B, "Track B, full components: KL-SF-B with the SparseTSF conv, KL-SF-K2 / K8 with the "
      "SWIFT components; SWIFT-MLP is a non-linear reference (not bold)",
      best_from=[m for m in ec.TRACK_B if m != "SWIFT-MLP"])
table(["SparseTSF core"] + ec.ABLATION[:1] + ["KL-SF-B"] + ec.ABLATION[1:], "Ablation, coupling axis at K = 1 (track A)")
print("% efficiency (H = 96): params, MACs per channel forecast, seconds per epoch, epochs")
print(g[g.H == 96][["dataset", "model", "params", "macs", "spe", "epochs"]].to_string(index=False))

# ---------------------------------------------------------------- two tracks x budget cells
# per cell: mean test MSE, relative change, wins over (H, seed), Wilcoxon p-value
try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None
if wilcoxon is not None:
    p = d.pivot_table(index=["dataset", "H", "seed"], columns="model", values="test_mse")
    prm = d.groupby(["dataset", "model"]).params.median()
    out = []
    for track, final in (("A", ec.FINAL_A), ("B", ec.FINAL_B)):
        for cell, m in final.items():
            refs = [ec.REFERENCE[(track, c)] for c in (("S", "W") if cell == "light" else (cell,))]
            if track == "B" and cell in ("W", "light"):
                refs.append("SWIFT-MLP")                          # non-linear reference
            for ref in refs:
                if m not in p or ref not in p:
                    continue
                for ds in dict.fromkeys(d.dataset):
                    q = p.loc[ds][[m, ref]].dropna()
                    if len(q) < 6:
                        continue
                    pv = wilcoxon(q[m], q[ref]).pvalue if (q[m] != q[ref]).any() else 1.0
                    out.append(dict(track=track, cell=cell, model=m, reference=ref, dataset=ds, n=len(q),
                                    params=prm.get((ds, m)), ref_params=prm.get((ds, ref)),
                                    mse=q[m].mean(), ref_mse=q[ref].mean(),
                                    rel=100 * (q[m].mean() / q[ref].mean() - 1), wins=int((q[m] < q[ref]).sum()),
                                    p=pv))
    if out:
        tb = pd.DataFrame(out)
        tb.to_csv(f"{a.res}/e2e_tracks.csv", index=False)
        print("% track / cell comparisons (median params; mean MSE over H and seeds; Wilcoxon over (H, seed))")
        for _, r in tb.iterrows():
            print(f"% {r.track} {r.cell:5s} {r.model:28s} vs {r.reference:14s} {r.dataset:12s} "
                  f"{r.mse:.4f} vs {r.ref_mse:.4f} ({r.rel:+.2f}%, wins {r.wins}/{r.n}, p={r.p:.3g}; "
                  f"params {r.params:.0f} vs {r.ref_params:.0f})")
