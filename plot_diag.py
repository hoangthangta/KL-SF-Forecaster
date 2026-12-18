"""fig_diag.pdf: (a) error of the dense reference per model class, (b) learned leakage.

    python plot_diag.py --out fig_diag.pdf
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

DATA = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic"]

# tab:diag: F_P error (= leakage + dispersion), F_kron K=1, K=2
FP   = [0.586, 0.807, 0.780, 0.906, 0.995, 0.275, 0.221]
K1   = [0.461, 0.347, 0.325, 0.199, 0.202, 0.196, 0.116]
K2   = [0.184, 0.159, 0.049, 0.039, 0.073, 0.047, 0.048]
LEAK = [0.582, 0.794, 0.779, 0.903, 0.993, 0.273, 0.221]  # dense reference

# tab:diagmodels: (label, colour, marker, filled, values)
MODELS = [
    ("SparseTSF core", "#1baf7a", "s", False, [0.000, 0.000, 0.628, 0.766, 0.952, 0.000, 0.000]),
    ("SparseTSF",      "#1baf7a", "s", True,  [0.099, 0.241, 0.687, 0.763, 0.974, 0.015, 0.040]),
    ("SWIFT core",     "#6250d6", "^", False, [0.479, 0.771, 0.700, 0.838, 0.982, 0.187, 0.075]),
    ("SWIFT-Linear",   "#6250d6", "^", True,  [0.511, 0.771, 0.862, 0.837, 0.994, 0.202, 0.162]),
    ("KL-SF-B",        "#2a78d6", "o", True,  [0.106, 0.346, 0.746, 0.766, 0.987, 0.007, 0.000]),
    ("KL-SF-K2",       "#e87ba4", "p", True,  [0.365, 0.728, 0.711, 0.913, 0.988, 0.150, 0.130]),
    ("KL-SF-K8",       "#eb6834", "h", True,  [0.470, 0.765, 0.751, 0.915, 0.992, 0.223, 0.174]),
]
W4 = {"ETTm1", "ETTm2", "Weather"}  # models use w=4 here, not the daily period


def plot(out):
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 4.1), sharey=True,
                               gridspec_kw={"wspace": 0.08})
    x = np.arange(len(DATA))

    # (a) grouped bars
    bw = 0.26
    for k, (vals, lab, col) in enumerate([(FP, r"$\mathcal{F}_P$", "#9a9a9a"),
                                          (K1, r"$\mathcal{F}_{\rm kron}$, $K=1$", "#7fb2e8"),
                                          (K2, r"$\mathcal{F}_{\rm kron}$, $K=2$", "#1f5fae")]):
        a.bar(x + (k - 1) * bw, vals, bw, color=col, edgecolor="white", linewidth=0.6, label=lab)
    a.set_title("(a) Approximation error")
    a.set_ylabel(r"Fraction of $\|A\|_F^2$")

    # (b) learned leakage, one offset per model
    off = np.linspace(-0.33, 0.33, len(MODELS))
    for i, d in enumerate(DATA):
        if d in W4:
            b.axvspan(i - 0.45, i + 0.45, color="#f0f0f0", zorder=0, lw=0)
        b.hlines(LEAK[i], i - 0.42, i + 0.42, color="black", lw=1.2, zorder=1)
    for (lab, col, mk, filled, vals), o in zip(MODELS, off):
        b.scatter(x + o, vals, s=42, marker=mk, zorder=3, linewidths=1.0,
                  facecolors=col if filled else "white", edgecolors=col)
    b.set_title("(b) Learned leakage")
    handles = list(a.get_legend_handles_labels()[0])
    handles += [Line2D([], [], ls="", marker=mk, ms=7, mec=col,
                      mfc=col if f else "white", label=lab) for lab, col, mk, f, _ in MODELS]
    handles.append(Line2D([], [], color="black", lw=1.2, label="Dense reference"))
    handles.append(Patch(color="#f0f0f0", label="Models use $w=4$"))
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.0)

    for ax in (a, b):
        ax.set_xticks(x)
        ax.set_xticklabels(DATA, rotation=35, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.55, len(DATA) - 0.45)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="fig_diag.pdf")
    plot(p.parse_args().out)
