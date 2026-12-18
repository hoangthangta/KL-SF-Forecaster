"""Selection of the KL-SF variants on validation MSE (one seed, end-to-end).
Test MSE is recorded but not used.

    python screen_klsf.py --data ./dataset --datasets ETTh1 ETTh2 ETTm1 ETTm2 --horizons 96 336
"""
import argparse
import itertools
import os
import time

import pandas as pd
import torch

import config
import data
import e2e_config as ec
import e2e_train as et


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./dataset")
    ap.add_argument("--out", default="results_screen")
    ap.add_argument("--datasets", nargs="*", default=["ETTh1", "ETTh2", "ETTm1", "ETTm2"])
    ap.add_argument("--horizons", nargs="*", type=int, default=[96, 336])
    ap.add_argument("--models", nargs="*", default=ec.CANDIDATES_A + ec.CANDIDATES_B)
    ap.add_argument("--mults", nargs="*", type=float, default=[1.0])
    ap.add_argument("--seed", type=int, default=2023)
    ap.add_argument("--sparsetsf", default="./original/SparseTSF")
    ap.add_argument("--swift", default="./original/SWIFT")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(f"{a.out}/checkpoints", exist_ok=True)
    et.log = et.Log(f"{a.out}/log.txt")
    path = f"{a.out}/screen.csv"
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["dataset"], r["H"], r["model"], r["w"], r["coup_mult"]) for r in rows}
    for ds in a.datasets:
        splits = data.load(ds, a.data, L=ec.SEQ_LEN)
        ws = [ec.KLSF_W[ds]]                                  # chosen in the first screening
        for H, name, w, mult in itertools.product(a.horizons, a.models, ws, a.mults):
            if (ds, H, name, w, mult) in done:
                continue
            ec.KLSF_COUP_MULT = mult
            t0 = time.time()
            mname = name if name in ("SparseTSF core", "SWIFT core") else f"{name} (w={w})"
            row, _ = et.run_one(mname, ds, H, a.seed, splits, dict(sparsetsf=a.sparsetsf, swift=a.swift),
                                a.device, 0, f"{a.out}/checkpoints")
            if row is None:
                continue
            row.update(model=name, w=w, coup_mult=mult)
            rows.append(row)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{ds} H={H} {name:24s} w={w:3d} mult={mult:<4} params={row['params']:7d} "
                  f"val={row['val_mse']:.4f} test={row['test_mse']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    summarize(pd.DataFrame(rows))


def summarize(d):
    """Per track and budget cell: mean rank of validation MSE over (dataset, H)."""
    import e2e_klsf as kx
    d = d[d.model.map(kx.is_family)].copy()
    d["track"] = d.model.map(lambda m: "B" if kx.parse(m)[1] else "A")
    d["cell"] = d.model.map(lambda m: kx.BASE[kx.parse(m)[0]][0])
    d = d[(d.w == d.dataset.map(ec.KLSF_W)) | d.model.str.contains("w4")]
    d["rank"] = d.groupby(["dataset", "H", "track", "cell"]).val_mse.rank()
    print("\nmean validation rank within (track, cell); lower is better:")
    print(d.groupby(["track", "cell", "model"])["rank"].mean().round(2).to_string())
    print("\nmean validation MSE:")
    print(d.pivot_table(index=["track", "cell", "model"], columns="dataset", values="val_mse").round(4).to_string())


if __name__ == "__main__":
    main()
