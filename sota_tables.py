"""Comparison tables with the reference forecasters (and the latency table).

    python sota_tables.py --e2e results_e2e/e2e.csv --sota results_sota/sota.csv [--latency results_latency/latency.csv]
"""
import argparse
import os

import pandas as pd

OURS = ["KL-SF-B", "KL-SF-K2", "KL-SF-K8", "KL-SF-K8 +SW"]
BASE = ["SparseTSF", "SWIFT-Linear"]
SOTA = ["DLinear", "FITS", "CycleNet", "PatchTST"]
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity"]
SHORT = {"Electricity": "Elec."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e", default="results_e2e/e2e.csv")
    ap.add_argument("--sota", default="results_sota/sota.csv")
    ap.add_argument("--latency", default=None)
    ap.add_argument("--out", default="results_sota/tables.tex")
    a = ap.parse_args()
    cols = ["dataset", "H", "model", "seed", "params", "test_mse", "test_mae"]
    df = pd.concat([pd.read_csv(a.e2e)[cols], pd.read_csv(a.sota)[cols]])
    models = [m for m in SOTA + BASE + OURS if m in set(df.model)]
    df = df[df.model.isin(models) & df.dataset.isin(DATASETS)]
    per = df.groupby(["dataset", "H", "model"]).agg(mse=("test_mse", "mean"), mae=("test_mae", "mean"),
                                                    seeds=("seed", "nunique"), params=("params", "first")).reset_index()
    # settings in which every model has a result
    full = per.groupby(["dataset", "H"]).model.nunique()
    keep = full[full == len(models)].index
    common = per.set_index(["dataset", "H"]).loc[keep].reset_index()
    common["rank"] = common.groupby(["dataset", "H"]).mse.rank()
    missing = sorted(set(per.set_index(["dataset", "H"]).index) - set(keep))
    if missing:
        print("settings without every model (left out of ranks and averages):", missing)
    avg = common.groupby(["model", "dataset"]).mse.mean().unstack()[[d for d in DATASETS if d in set(common.dataset)]]
    rank = common.groupby("model")["rank"].mean()
    best = common.loc[common.groupby(["dataset", "H"]).mse.idxmin()].model.value_counts()
    p96 = per[per.H == 96].pivot_table(index="model", columns="dataset", values="params", aggfunc="first")
    lines = []
    ds_cols = list(avg.columns)
    lines.append(r"\begin{tabular}{@{}l" + "c" * (len(ds_cols) + 4) + "@{}}")
    lines.append(r"\toprule")
    lines.append("Model & Params & " + " & ".join(SHORT.get(d, d) for d in ds_cols) + r" & Avg. & Rank & Best\\")
    lines.append(r"\midrule")
    col_min = avg.min()
    for grp in (SOTA, BASE, OURS):
        for m in [m for m in grp if m in avg.index]:
            pr = p96.loc[m] if m in p96.index else None
            par = "--" if pr is None else f"{int(pr.get('ETTh1', 0)):,} / {int(pr.get('Electricity', 0)):,}".replace(",", "{,}")
            cells = [(r"\textbf{%.4f}" % v) if abs(v - col_min[d]) < 1e-12 else "%.4f" % v for d, v in avg.loc[m].items()]
            lines.append(f"{m} & {par} & " + " & ".join(cells) +
                         f" & {avg.loc[m].mean():.4f} & {rank[m]:.2f} & {int(best.get(m, 0))}\\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    t1 = "\n".join(lines)
    print("\nTest MSE averaged over horizons and seeds (params at H=96: ETTh1 / Electricity)\n")
    print(avg.assign(Avg=avg.mean(axis=1), Rank=rank).reindex([m for m in models if m in avg.index]).to_string(float_format="%.4f"))
    print("\nseeds per model:", per.groupby("model").seeds.min().to_dict())
    byH = common.pivot_table(index="model", columns=["dataset", "H"], values="mse").reindex(
        [m for m in models if m in set(common.model)])
    print("\nPer horizon:\n" + byH.to_string(float_format="%.4f"))
    out = [r"% Table: comparison with reference forecasters", t1,
           r"% Per horizon", byH.to_latex(float_format="%.4f")]
    if a.latency:
        lat = pd.read_csv(a.latency)
        lt = lat.pivot_table(index="model", columns=["dataset", "H"], values="median_ms").reindex(
            [m for m in lat.model.unique()])
        print("\nMedian CPU latency (ms):\n" + lt.to_string(float_format="%.3f"))
        out += [r"% Median CPU latency (ms)", lt.to_latex(float_format="%.3f")]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n\n".join(out))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
