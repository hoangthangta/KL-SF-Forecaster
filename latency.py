"""CPU inference latency of all models (untrained weights; latency does not depend on them).
One window with all channels, batch 1; median and 90th percentile of --reps timed calls.

    python latency.py --datasets ETTh1 Electricity --horizons 96 720 --threads 1
Writes results_latency/latency.csv.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

import config
import e2e_config as ec
import e2e_models as em
import sota_models as sm

N_CHANNELS = {"ETTh1": 7, "ETTh2": 7, "ETTm1": 7, "ETTm2": 7, "Weather": 21, "Electricity": 321, "Traffic": 862}
OURS = ec.TRACK_A + ec.TRACK_B


def time_model(model, x, cyc, warmup, reps):
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(x) if cyc is None else model(x, cyc)
        t = []
        for _ in range(reps):
            t0 = time.perf_counter()
            model(x) if cyc is None else model(x, cyc)
            t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 90))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparsetsf", default="./original/SparseTSF")
    ap.add_argument("--swift", default="./original/SWIFT")
    ap.add_argument("--root", default="./original", help="folder with LTSF-Linear, FITS, CycleNet, PatchTST")
    ap.add_argument("--out", default="results_latency")
    ap.add_argument("--datasets", nargs="*", default=["ETTh1", "Electricity"])
    ap.add_argument("--horizons", nargs="*", type=int, default=[96, 720])
    ap.add_argument("--models", nargs="*", default=OURS + sm.MODELS)
    ap.add_argument("--batch", type=int, default=1, help="windows per call")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--lookback", choices=["released", "720"], default="released",
                    help="look-back of DLinear/FITS/CycleNet/PatchTST (ours always use 720)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    repos = dict(sparsetsf=a.sparsetsf, swift=a.swift)
    rows = []
    for ds in a.datasets:
        C = N_CHANNELS[ds]
        for H in a.horizons:
            for name in a.models:
                if name in sm.MODELS:
                    model, hp = sm.build(name, ds, H, C, a.root, seq_len=720 if a.lookback == "720" else None)
                    if model is None:
                        continue
                    L = hp["seq_len"]
                    cyc = torch.zeros(a.batch, dtype=torch.long) if name == "CycleNet" else None
                else:
                    model, hp = em.build(name, ds, H, C, repos)
                    if model is None:
                        continue
                    L, cyc = ec.SEQ_LEN, None
                model = model.cpu()
                x = torch.randn(a.batch, L, C)
                params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
                med, p90 = time_model(model, x, cyc, a.warmup, a.reps)
                rows.append(dict(dataset=ds, H=H, model=name, L=L, channels=C, batch=a.batch, threads=a.threads,
                                 params=params, median_ms=med, p90_ms=p90))
                print(f"{ds:12s} H={H:3d}  {name:16s} L={L:3d}  params={params:8d}  median={med:8.3f} ms  p90={p90:8.3f} ms")
                pd.DataFrame(rows).to_csv(f"{a.out}/latency.csv", index=False)
    df = pd.DataFrame(rows)
    tab = df.pivot_table(index="model", columns=["dataset", "H"], values="median_ms").reindex(
        [m for m in a.models if m in set(df.model)])
    print("\nMedian latency (ms), batch =", a.batch, ", threads =", a.threads)
    print(tab.to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
