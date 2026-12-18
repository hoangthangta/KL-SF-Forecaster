"""LaTeX tables of least-squares fitting (track A): main comparison, ablation, parameters, diagnostics.

    python make_tables.py --res ./results > tables.tex
"""
import argparse

import pandas as pd

REFS = ["SparseTSF core", "SparseTSF", "SWIFT core", "SWIFT-Linear"]
MAIN = ["KL-SF-B", "KL-SF-B +ST", "KL-SF-K2", "KL-SF-K8"]                 # K axis: S, S (+conv), light, W
ABLATION = ["SparseTSF core", "KL-SF-banded", "KL-SF-B", "KL-SF-R1", "KL-SF-full",
            "Per-phase (no sharing)"]                                     # G axis at K = 1
DENSE = "Dense reference"
DISPLAY = {"SparseTSF core": "SparseTSF core", "SparseTSF": "SparseTSF", "SWIFT core": "SWIFT core",
           "SWIFT-Linear": "SWIFT-Linear", "Dense reference": "Dense", "Per-phase (no sharing)": "Per-phase",
           "KL-SF-B": "KL-SF-B", "KL-SF-B +ST": "KL-SF-B+conv", "KL-SF-K2": "KL-SF-K2", "KL-SF-K8": "KL-SF-K8",
           "KL-SF-banded": "banded", "KL-SF-R1": "rank-1", "KL-SF-full": "full"}
lab = lambda m: DISPLAY.get(m, m)


def table_mse(acc, models, with_dense=True):
    """Test MSE per dataset and horizon; bold = best among the listed models (Dense excluded)."""
    cols = [m for m in models if m in acc.model.values] + ([DENSE] if with_dense and DENSE in acc.model.values else [])
    out = [r"\begin{tabular}{@{}ll" + "c" * len(cols) + "@{}}", r"\toprule",
           " & $H$ & " + " & ".join(lab(m) for m in cols) + r"\\", r"\midrule"]
    for ds, g in acc.groupby("dataset", sort=False):
        for i, (H, gh) in enumerate(g.groupby("H")):
            d = gh.set_index("model")
            cand = d.loc[d.index.isin([m for m in cols if m != DENSE])]
            best = cand.test_mse.idxmin() if len(cand) else None
            cells = []
            for m in cols:
                if m not in d.index:
                    cells.append("--"); continue
                v = f"{d.loc[m, 'test_mse']:.4f}"
                cells.append(r"\textbf{" + v + "}" if m == best else v)
            lead = (r"\multirow{%d}{*}{%s}" % (g.H.nunique(), ds)) if i == 0 else ""
            out.append(f"{lead} & {H} & " + " & ".join(cells) + r" \\")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    return "\n".join(out + [r"\end{tabular}"])


def table_params(acc, models):
    models = [m for m in models if m in acc.model.values]
    out = [r"\begin{tabular}{@{}l" + "c" * acc.dataset.nunique() + "@{}}", r"\toprule",
           "Model & " + " & ".join(acc.dataset.unique()) + r"\\", r"\midrule"]
    fmt = lambda v: "--" if v is None else f"{int(v):,}".replace(",", "{,}")
    for m in models:
        cells = []
        for ds in acc.dataset.unique():
            g = acc[(acc.dataset == ds) & (acc.model == m)].set_index("H").params
            cells.append(f"{fmt(g.get(96))} / {fmt(g.get(720))}" if len(g) else "--")
        out.append(f"{lab(m)} & " + " & ".join(cells) + r"\\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def table_summary(acc, models):
    """Mean MSE over horizons per dataset, rank per dataset, and number of (dataset, H) wins."""
    models = [m for m in models if m in acc.model.values]
    a = acc[acc.model.isin(models)]
    m = a.pivot_table(index="model", columns="dataset", values="test_mse")[list(dict.fromkeys(acc.dataset))]
    r = a.pivot_table(index=["dataset", "H"], columns="model", values="test_mse")
    wins = r.idxmin(axis=1).value_counts()
    out = [r"\begin{tabular}{@{}l" + "c" * (m.shape[1] + 1) + "@{}}", r"\toprule",
           "Model & " + " & ".join(m.columns) + r" & Wins\\", r"\midrule"]
    rank = m.rank()
    for k in models:
        cells = [f"{m.loc[k, ds]:.4f} ({int(rank.loc[k, ds])})" for ds in m.columns]
        out.append(f"{lab(k)} & " + " & ".join(cells) + f" & {int(wins.get(k, 0))}/{len(r)}" + r"\\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


def table_diag(diag):
    d = diag[diag.model == DENSE]
    out = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
           r"Dataset & $w$ & Leakage & Dispersion & $\F_P$ error & $\F_{\rm kron}$, $K=1$ & $K=2$ & Outside\\",
           r"\midrule"]
    for _, r in d.iterrows():
        out.append(f"{r.dataset} & {r.w} & {r.leakage:.3f} & {r.dispersion:.3f} & {r.FP_error:.3f} & "
                   f"{r.kron_K1:.3f} & {r.kron_K2:.3f} & {r.outside:.3f}\\\\")
    return "\n".join(out + [r"\bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    a = ap.parse_args()
    acc = pd.read_csv(f"{a.res}/acc.csv")
    diag = pd.read_csv(f"{a.res}/diag_models.csv")
    eq = pd.read_csv(f"{a.res}/equiv.csv")
    print("% ---- Table main: references and KL-SF main variants (test MSE)\n" + table_mse(acc, REFS + MAIN))
    print("% ---- Table main summary: mean over H (rank per dataset), wins over (dataset, H)\n"
          + table_summary(acc, REFS + MAIN))
    print("% ---- Table ablation: coupling axis at K = 1\n" + table_mse(acc, ABLATION, with_dense=False))
    print("% ---- Table ablation summary\n" + table_summary(acc, ABLATION))
    print("% ---- Table params (H = 96 / H = 720)\n" + table_params(acc, REFS + MAIN + ABLATION[1:] + [DENSE]))
    print("% ---- Table diag (dense reference)\n" + table_diag(diag))
    print(f"% ---- Table equiv: max |dMSE|  DCT {eq.dct.max():.1e}  KLT {eq.klt.max():.1e}  SWIFT {eq.swift.max():.1e}")
