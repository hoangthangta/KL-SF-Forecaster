"""fig_sota.pdf: mean test MSE over the 24 end-to-end settings vs median parameters.

    python plot_sota.py --sota results_sota/sota.csv --e2e results_e2e/e2e.csv --out fig_sota.pdf
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd

# (model name in the CSV files, label in the figure, colour, marker)
# one colour and marker per model (readable in greyscale)
MODELS = [
    ("DLinear",      "DLinear",      "#6b6b6b", "v"),
    ("FITS",         "FITS",         "#eda100", "D"),
    ("CycleNet",     "CycleNet",     "#008300", "P"),
    ("SparseTSF",    "SparseTSF",    "#1baf7a", "s"),
    ("SWIFT-Linear", "SWIFT-Linear", "#6250d6", "^"),
    ("KL-SF-B",      "KL-SF-B",      "#2a78d6", "o"),
    ("KL-SF-K2 +SW", "KL-SF-K2 +SW", "#e87ba4", "p"),
    ("KL-SF-K8",     "KL-SF-K8",     "#eb6834", "h"),
    ("KL-SF-K8 +SW", "KL-SF-K8 +SW", "#e34948", "*"),
]

def load(sota_csv, e2e_csv):
    """Mean test MSE over horizons and seeds (24 settings) and median parameter count."""
    d = pd.concat([pd.read_csv(sota_csv), pd.read_csv(e2e_csv)], ignore_index=True)
    rows = []
    for name, label, colour, marker in MODELS:
        m = d[d.model == name]
        if m.empty:
            raise ValueError(f"model {name!r} not found in the CSV files")
        per_setting = m.groupby(["dataset", "H"]).test_mse.mean()   # mean over seeds
        rows.append(dict(name=name, label=label, colour=colour, marker=marker,
                         mse=per_setting.mean(),                    # mean over 24 settings
                         n=len(per_setting),
                         params=m.params.median()))
    return pd.DataFrame(rows)


def plot(df, out):
    """Scatter with a broken y-axis (DLinear in the upper panel)."""
    plt.rcParams.update({"font.family": "serif", "font.size": 12,
                         "xtick.labelsize": 11, "ytick.labelsize": 11})
    fig, (top, bot) = plt.subplots(2, 1, sharex=True, figsize=(5.8, 4.0),
                                   gridspec_kw=dict(height_ratios=[1, 4], hspace=0.08))
    lo = df[df.mse < 0.31]
    hi = df[df.mse >= 0.31]
    for ax in (top, bot):
        ax.grid(True, which="major", color="#e4e3dd", linewidth=0.6)
        ax.set_axisbelow(True)
        for r in df.itertuples():
            size = 220 if r.marker == "*" else 110
            ax.scatter(r.params, r.mse, s=size, color=r.colour, marker=r.marker,
                       edgecolors="white", linewidths=0.8, zorder=3,
                       label=r.label if ax is bot else None)
    pad = 0.0009
    bot.set_ylim(lo.mse.min() - 2 * pad, lo.mse.max() + 2 * pad)
    top.set_ylim(hi.mse.min() - 3 * pad, hi.mse.max() + 3 * pad)

    # break marks between the two panels
    top.spines["bottom"].set_visible(False)
    bot.spines["top"].set_visible(False)
    top.tick_params(axis="x", which="both", bottom=False)
    for ax in (top, bot):
        ax.spines["right"].set_visible(False)
    top.spines["top"].set_visible(False)
    kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=8, linestyle="none",
              color="k", mec="k", mew=0.8, clip_on=False)
    top.plot([0], [0], transform=top.transAxes, **kw)
    bot.plot([0], [1], transform=bot.transAxes, **kw)

    bot.set_xscale("log")
    bot.set_xlim(df.params.min() / 1.6, df.params.max() * 1.6)  # room for large markers
    bot.set_xlabel("Median number of parameters (log scale)")
    fig.supylabel("Average test MSE", fontsize=12, x=-0.01)
    bot.legend(loc="center left", bbox_to_anchor=(1.02, 0.6), frameon=False,
               fontsize=11, handletextpad=0.4, markerscale=1.0, labelspacing=0.6, borderaxespad=0)
    fig.savefig(out, bbox_inches="tight")
    print(df[["label", "params", "mse", "n"]].to_string(index=False))
    print(f"saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sota", default="results_sota/sota.csv")
    p.add_argument("--e2e", default="results_e2e/e2e.csv")
    p.add_argument("--out", default="fig_sota.pdf")
    a = p.parse_args()
    plot(load(a.sota, a.e2e), a.out)
