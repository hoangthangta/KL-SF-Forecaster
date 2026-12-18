"""Summary of the multi-horizon diagnostics (Table diagH).

    python exp_real.py ... --diag-only --diag-all-horizons --out results_diag
    python diag_summary.py results_diag/diag_models.csv       # also writes diag_by_H.csv
"""
import os
import sys

import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results_diag/diag_models.csv"
d = pd.read_csv(path)
order = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic"]
d["dataset"] = pd.Categorical(d["dataset"], order, ordered=True)
pd.set_option("display.width", 200)

ref = d[d.model == "Dense reference"].sort_values(["dataset", "H"])
cols = ["dataset", "H", "Hd", "w", "leakage", "dispersion", "FP_error", "kron_K1", "kron_K2", "outside"]
print("Dense reference (fractions of ||A||_F^2):")
print(ref[cols].to_string(index=False, float_format="%.3f"))

print("\nLeakage share of the error, leakage / (leakage + dispersion), per horizon:")
ref = ref.assign(leak_share=ref.leakage / (ref.leakage + ref.dispersion))
print(ref.pivot_table(index="dataset", columns="H", values="leak_share", observed=True).round(3).to_string())

print("\nLeakage learned by each fitted model (fraction of ||A||_F^2), averaged over datasets:")
print(d.pivot_table(index="model", columns="H", values="leakage", observed=True).round(3).to_string())

out = os.path.join(os.path.dirname(path) or ".", "diag_by_H.csv")
d.sort_values(["dataset", "H", "model"]).to_csv(out, index=False)
print(f"\nwrote {out}")
