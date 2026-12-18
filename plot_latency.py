"""fig_latency.pdf: CPU inference latency (Table latency).

    python plot_latency.py --out fig_latency.pdf
"""
import argparse
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# (group, model, ETTh1 H96, ETTh1 H720, Elec H96, Elec H720)
ROWS = [
    ("A", "SparseTSF core", 0.089, 0.093, 2.53, 2.24),
    ("A", "SWIFT core",     0.274, 0.338, 4.27, 4.27),
    ("A", "KL-SF-B",        0.061, 0.068, 0.296, 0.647),
    ("A", "KL-SF-K2",       0.064, 0.074, 0.459, 0.921),
    ("A", "KL-SF-K8",       0.207, 0.285, 1.62, 4.74),
    ("B", "SparseTSF",      0.091, 0.093, 2.13, 2.08),
    ("B", "SWIFT-Linear",   0.288, 0.352, 5.71, 5.26),
    ("B", "SWIFT-MLP",      0.326, 0.460, 5.83, 7.91),
    ("B", "KL-SF-B +ST",    0.156, 0.166, 2.24, 2.53),
    ("B", "KL-SF-K2 +SW",   0.071, 0.084, 1.71, 2.42),
    ("B", "KL-SF-K8 +SW",   0.225, 0.319, 2.82, 6.46),
    ("Ref.", "DLinear",     0.074, 0.186, 0.551, 2.49),
    ("Ref.", "FITS",        0.076, 0.099, 5.94, 6.44),
    ("Ref.", "CycleNet",    0.092, 0.215, 1.69, 3.88),
    ("Ref.", "PatchTST",    1.09, 1.21, 409, 414),
]
KLSF, OTHER = "#2a78d6", "#6b6b6b"


MS = 46  # marker area


def marker(ax, x, y, col, filled, striped, z):
    """Open (H=96) or filled (H=720) circle; KL-SF markers are striped."""
    if filled:
        ax.scatter(x, y, s=MS, color=col, zorder=z)
        if striped:  # white stripes over the blue fill
            ax.scatter(x, y, s=MS, facecolors="none", edgecolors="white", hatch="-----",
                       lw=0, zorder=z + 0.1)
    else:
        ax.scatter(x, y, s=MS, facecolors="white", edgecolors=col, lw=1.0, zorder=z,
                   hatch="-----" if striped else None)


def plot(out):
    plt.rcParams.update({"hatch.linewidth": 0.8})
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.4), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    # y positions with a gap between groups, top to bottom
    ys, y, prev = [], 0.0, ROWS[0][0]
    for g, *_ in ROWS:
        if g != prev:
            y += 0.8
            prev = g
        ys.append(-y)
        y += 1
    for ax, (i96, i720, title, ticks) in zip(axes, [(2, 3, "ETTh1 (7 channels)", [0.05, 0.1, 0.2, 0.5, 1]),
                                            (4, 5, "Electricity (321 channels)", [0.3, 1, 3, 10, 30, 100, 400])]):
        for yy, r in zip(ys, ROWS):
            col = KLSF if r[1].startswith("KL-SF") else OTHER
            ax.plot([r[i96], r[i720]], [yy, yy], color=col, lw=0.8, zorder=1)
            kl = r[1].startswith("KL-SF")
            marker(ax, r[i96], yy, col, filled=False, striped=kl, z=2)
            marker(ax, r[i720], yy, col, filled=True, striped=kl, z=3)
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel(r"Latency (ms, log scale) $\downarrow$")
        ax.grid(axis="x", which="major", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[1] for r in ROWS])
    for t, r in zip(axes[0].get_yticklabels(), ROWS):
        if r[1].startswith("KL-SF"):
            t.set_color(KLSF)
    # group labels at the left margin
    for g in ("A", "B", "Ref."):
        yy = [y for y, r in zip(ys, ROWS) if r[0] == g]
        axes[0].annotate(g, xy=(-0.42, (max(yy) + min(yy)) / 2), xycoords=("axes fraction", "data"),
                         ha="center", va="center", fontweight="bold")
    for ax in axes:
        ax.set_ylim(min(ys) - 0.7, 0.7)
    handles = [Line2D([], [], ls="", marker="o", mfc="white", mec="black", label="$H=96$"),
               Line2D([], [], ls="", marker="o", color="black", label="$H=720$")]
    # proxy for the striped KL-SF marker
    proxy = axes[1].scatter([], [], s=MS, color=KLSF, hatch="-----", edgecolors="white", lw=0)
    handles.append(proxy)
    labels = [h.get_label() for h in handles[:2]] + ["KL-SF (striped)"]
    fig.legend(handles=handles, labels=labels, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.55, 0.97))
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="fig_latency.pdf")
    plot(p.parse_args().out)
