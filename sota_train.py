"""End-to-end training of DLinear, FITS, CycleNet and PatchTST with their released settings
(look-back, lr, batch, epochs, schedule) on the data, seeds and test windows of e2e_train.py.

    python sota_train.py --data ./dataset --out results_sota --models DLinear FITS CycleNet
    python sota_train.py --data ./dataset --out results_sota --lookback 720    # common look-back
Writes results_sota/sota.csv, sota_history.csv and log.txt.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset

import config
import data
import e2e_config as ec
import sota_models as sm
from progress import Log, bar

log = print
E2E_DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity"]


class Windows(Dataset):
    """x = s[i:i+L], y = s[i+L:i+L+H]; cyc = CycleNet cycle index of the window."""

    def __init__(self, split, L, H, start, cycle):
        self.s = torch.from_numpy(np.ascontiguousarray(split.T)).float()
        self.L, self.H, self.start, self.cycle = L, H, start, max(cycle, 1)

    def __len__(self):
        return len(self.s) - self.L - self.H + 1

    def __getitem__(self, i):
        return (self.s[i:i + self.L], self.s[i + self.L:i + self.L + self.H],
                torch.tensor((self.start + i + self.L) % self.cycle))


def split_starts(dataset, data_dir, L):
    cfg = config.DATASETS[dataset]
    n = sum(1 for _ in open(os.path.join(data_dir, cfg["file"]))) - 1
    b1, _ = data.borders(cfg["split"], n, L)
    return dict(train=b1[0], val=b1[1], test=b1[2])


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def mean_batch_loss(model, loader, device, crit):
    model.eval(); out = []
    with torch.no_grad():
        for x, y, c in loader:
            out.append(crit(model(x.to(device), c.to(device)).cpu(), y).item())
    model.train()
    return float(np.average(out))


def test_metrics(model, loader, device, chunk=32):
    model.eval(); se = ae = 0.0; cnt = 0
    with torch.no_grad():
        for x, y, c in loader:
            for k in range(0, len(x), chunk):
                p = model(x[k:k + chunk].to(device), c[k:k + chunk].to(device)).double().cpu()
                d = p - y[k:k + chunk].double()
                se += float((d ** 2).sum()); ae += float(d.abs().sum()); cnt += d.numel()
    model.train()
    return se / cnt, ae / cnt


def train_phase(model, hp, dl, device, path, ft, tag, hist, meta):
    """One call of exp.train(setting, ft) of the original code."""
    name = hp["repo"]
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    crit = nn.MSELoss()
    sched = None
    if hp["lradj"] == "TST":
        sched = lr_scheduler.OneCycleLR(optimizer=opt, steps_per_epoch=len(dl["train"]), pct_start=hp["pct_start"],
                                        epochs=hp["epochs"], max_lr=hp["lr"])
    best, wait, best_epoch, t_train, n_ep = np.inf, 0, 0, 0.0, 0
    for epoch in range(1, hp["epochs"] + 1):
        t0 = time.time(); losses = []
        for x, y, c in bar(dl["train"], desc=f"{tag} ep{epoch}", leave=False, unit="batch"):
            x, y, c = x.to(device), y.to(device), c.to(device)
            opt.zero_grad()
            if name == "FITS" and not ft:
                loss = crit(model.full(x), torch.cat([x, y], dim=1))
            else:
                loss = crit(model(x, c), y)
            loss.backward(); opt.step(); losses.append(loss.item())
            if sched is not None:                   # PatchTST/CycleNet: adjust_learning_rate + scheduler.step per batch
                sched.step()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - t0; t_train += dt; n_ep += 1
        va = mean_batch_loss(model, dl["val"], device, crit)
        te = mean_batch_loss(model, dl["test_b"], device, crit)
        improved = va <= best
        if improved:
            best, wait, best_epoch = va, 0, epoch
            torch.save(model.state_dict(), path)
        else:
            wait += 1
        lr, pat = opt.param_groups[0]["lr"], hp["patience"]
        hist.append(dict(meta, phase="xy" if (name == "FITS" and not ft) else "y", epoch=epoch, lr=lr,
                         train_loss=float(np.average(losses)), val_loss=va, test_loss=te, epoch_sec=dt))
        log(f"      epoch {epoch:3d}  lr={lr:.2e}  train={np.average(losses):.4f}  val={va:.4f}  test={te:.4f}  "
            f"({dt:.1f}s)" + ("  *" if improved else f"  early-stop {wait}/{pat}"))
        if wait >= hp["patience"]:
            break
        if hp["lradj"] != "TST":
            for g in opt.param_groups:
                g["lr"] = sm.lr_at(name, hp["lradj"], hp["lr"], epoch)
    model.load_state_dict(torch.load(path, map_location=device))
    return t_train, n_ep, best_epoch


def run_one(name, dataset, H, seed, args, ckpt_dir):
    L_fix = 720 if args.lookback == "720" else None
    cfg_hp = sm.config(name, dataset, H, args.root)
    if cfg_hp is None:
        return None, []
    L = L_fix or int(cfg_hp["seq_len"])
    splits = data.load(dataset, args.data, L=L)
    starts = split_starts(dataset, args.data, L)
    C = splits["train"].shape[0]
    set_seed(seed)
    model, hp = sm.build(name, dataset, H, C, args.root, seq_len=L_fix)
    model = model.to(args.device)
    if args.max_epochs:
        hp["epochs"] = min(hp["epochs"], args.max_epochs)
    ds = {k: Windows(splits[k], L, H, starts[k], hp["cycle"]) for k in splits}
    g = torch.Generator(); g.manual_seed(seed)
    dl = dict(train=DataLoader(ds["train"], batch_size=hp["batch"], shuffle=True, drop_last=True,
                               num_workers=args.num_workers, generator=g),
              val=DataLoader(ds["val"], batch_size=hp["batch"], shuffle=True, drop_last=True,
                             num_workers=args.num_workers),
              test_b=DataLoader(ds["test"], batch_size=hp["batch"], shuffle=False, drop_last=False,
                                num_workers=args.num_workers),
              test=DataLoader(ds["test"], batch_size=128, shuffle=False, drop_last=False))
    params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters() if p.requires_grad)
    path = os.path.join(ckpt_dir, f"{dataset}_{H}_{name}_{seed}.pth")
    meta = dict(dataset=dataset, H=H, model=name, seed=seed)
    log(f"   [{name}] seed={seed} L={L} params={params} lr={hp['lr']} batch={hp['batch']} epochs={hp['epochs']} "
        f"patience={hp['patience']} lradj={hp['lradj']}"
        + (f" train_mode={hp['train_mode']}" if name == "FITS" else "") + (f" cycle={hp['cycle']}" if hp["cycle"] else ""))
    hist = []
    phases = [False, True] if (name == "FITS" and hp["train_mode"] == 2) else \
             [False] if (name == "FITS" and hp["train_mode"] == 0) else [True]
    t_train = n_ep = best_epoch = 0
    for ft in phases:
        t, n, best_epoch = train_phase(model, hp, dl, args.device, path, ft, f"{dataset} H={H} {name} s{seed}", hist, meta)
        t_train += t; n_ep += n
    mse, mae = test_metrics(model, dl["test"], args.device)
    val_mse, _ = test_metrics(model, DataLoader(ds["val"], batch_size=128), args.device)
    row = dict(dataset=dataset, H=H, model=name, seed=seed, seq_len=L, params=params, epochs=n_ep,
               best_epoch=best_epoch, train_sec=round(t_train, 2), sec_per_epoch=round(t_train / max(n_ep, 1), 3),
               val_mse=val_mse, test_mse=mse, test_mae=mae)
    log(f"      -> test MSE={mse:.4f}  MAE={mae:.4f}  (train {t_train:.1f}s, {n_ep} epochs)")
    return row, hist


def main():
    global log
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--root", default="./original", help="folder with LTSF-Linear, FITS, CycleNet, PatchTST")
    ap.add_argument("--out", default="results_sota")
    ap.add_argument("--datasets", nargs="*", default=E2E_DATASETS)
    ap.add_argument("--horizons", nargs="*", type=int, default=config.HORIZONS)
    ap.add_argument("--models", nargs="*", default=sm.MODELS)
    ap.add_argument("--seeds", nargs="*", type=int, default=ec.SEEDS)
    ap.add_argument("--lookback", choices=["released", "720"], default="released")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--max-epochs", type=int, default=None, help="smoke tests only (caps the released epochs)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "checkpoints"); os.makedirs(ckpt, exist_ok=True)
    log = Log(f"{args.out}/log.txt")
    res_f, hist_f = f"{args.out}/sota.csv", f"{args.out}/sota_history.csv"
    rows = pd.read_csv(res_f).to_dict("records") if os.path.exists(res_f) else []
    hist = pd.read_csv(hist_f).to_dict("records") if os.path.exists(hist_f) else []
    done = {(r["dataset"], r["H"], r["model"], r["seed"]) for r in rows}
    log(f"Run {time.strftime('%Y-%m-%d %H:%M')}  datasets={args.datasets} horizons={args.horizons} "
        f"models={args.models} seeds={args.seeds} lookback={args.lookback} device={args.device}")
    for dataset in args.datasets:
        for H in args.horizons:
            log("-" * 96 + f"\n{dataset}  H={H}")
            for name in args.models:
                for seed in args.seeds:
                    if (dataset, H, name, seed) in done:
                        continue
                    row, h = run_one(name, dataset, H, seed, args, ckpt)
                    if row is None:
                        log(f"   [{name}] no released script for {dataset} H={H}: skipped"); break
                    rows.append(row); hist += h
                    pd.DataFrame(rows).to_csv(res_f, index=False)
                    pd.DataFrame(hist).to_csv(hist_f, index=False)
    log("done")


if __name__ == "__main__":
    main()
