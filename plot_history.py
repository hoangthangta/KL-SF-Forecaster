"""Learning curves of least-squares fitting (train / val MSE per ALS sweep).

    python plot_history.py --res results --dataset ETTh1 --H 96
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="results")
ap.add_argument("--dataset", required=True)
ap.add_argument("--H", type=int, required=True)
a = ap.parse_args()

h = pd.read_csv(f"{a.res}/history.csv")
h = h[(h.dataset == a.dataset) & (h.H == a.H)]
models = [m for m in h.model.unique() if h[h.model == m].sweep.max() > 1]   # ALS models only
fig, axes = plt.subplots(len(models), 2, figsize=(10, 2.6 * len(models)), squeeze=False)
for i, m in enumerate(models):
    for alpha, g in h[h.model == m].groupby("alpha"):
        axes[i, 0].plot(g.sweep, g.train_mse, label=f"alpha={alpha:.0e}")
        axes[i, 1].plot(g.sweep, g.val_mse, label=f"alpha={alpha:.0e}")
    axes[i, 0].set_title(f"{m}: train MSE"); axes[i, 1].set_title(f"{m}: validation MSE")
    for ax in axes[i]:
        ax.set_xlabel("iteration (ALS sweep or L-BFGS step)"); ax.grid(alpha=0.3)
    axes[i, 1].legend(fontsize=7)
fig.tight_layout()
out = f"{a.res}/curves_{a.dataset}_H{a.H}.png"
fig.savefig(out, dpi=130)
print("saved", out)
