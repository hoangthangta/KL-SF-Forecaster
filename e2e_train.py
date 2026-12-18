"""End-to-end training with the pipeline of the original exp/exp_main.py
(Adam, MSE, lradj='type3', early stopping with patience 5, at most 30 epochs, best checkpoint
reloaded; test MSE / MAE on all test windows). Finished runs are skipped on restart.

    python e2e_train.py --data ./dataset --out results_e2e --datasets ETTh1 --device cuda
Writes results_e2e/e2e.csv, e2e_history.csv and log.txt.
"""
import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import config
import data
import e2e_config as ec
import e2e_models as em
from progress import Log, bar

log = print


class Windows(Dataset):
    """x = s[i:i+L], y = s[i+L:i+L+H] (all channels), as in the original __getitem__."""

    def __init__(self, split, L, H):
        self.s = torch.from_numpy(np.ascontiguousarray(split.T)).float()   # (T, C)
        self.L, self.H = L, H

    def __len__(self):
        return len(self.s) - self.L - self.H + 1

    def __getitem__(self, i):
        return self.s[i:i + self.L], self.s[i + self.L:i + self.L + self.H]


def adjust_learning_rate(opt, epoch, lr0, lradj):
    """utils/tools.py, lradj='type3' (epoch counted from 1)."""
    if lradj == "type3":
        lr = lr0 if epoch < 3 else lr0 * (0.8 ** ((epoch - 3) // 1))
    elif lradj == "constant":
        lr = lr0
    else:
        raise ValueError(lradj)
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_mult", 1.0)          # lr_mult only for KL-SF coupling parameters
    return lr


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batch_loss(model, loader, H, device, crit):
    """exp_main.vali: average of the per-batch losses."""
    model.eval()
    out = []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device))[:, -H:, :]
            out.append(crit(pred.cpu(), y).item())
    model.train()
    return float(np.average(out))


def test_metrics(model, loader, H, device, chunk=32):
    """MSE / MAE in float64, computed in chunks to limit memory."""
    model.eval()
    se, ae, cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            for k in range(0, len(x), chunk):
                xc, yc = x[k:k + chunk], y[k:k + chunk]
                p = model(xc.to(device))[:, -H:, :].double().cpu()
                d = p - yc.double()
                se += float((d ** 2).sum()); ae += float(d.abs().sum()); cnt += d.numel()
                del p, d
    model.train()
    return se / cnt, ae / cnt


def run_one(name, dataset, H, seed, splits, repos, device, num_workers, ckpt_dir):
    C = splits["train"].shape[0]
    set_seed(seed)
    model, hp = em.build(name, dataset, H, C, repos)
    if model is None:
        return None, []
    model = model.to(device)
    L = ec.SEQ_LEN
    ds = {k: Windows(splits[k], L, H) for k in splits}
    g = torch.Generator(); g.manual_seed(seed)
    dl = dict(train=DataLoader(ds["train"], batch_size=hp["batch"], shuffle=True, drop_last=True,
                               num_workers=num_workers, generator=g),
              val=DataLoader(ds["val"], batch_size=hp["batch"], shuffle=True, drop_last=True,
                             num_workers=num_workers),
              test=DataLoader(ds["test"], batch_size=hp["batch"], shuffle=False, drop_last=False,
                              num_workers=num_workers))
    coup = [p for p in model.parameters() if getattr(p, "_coupling", False)]
    if coup and hp.get("coup_mult", 1.0) != 1.0:      # KL-SF family: own lr for the couplings
        ids = {id(p) for p in coup}
        opt = torch.optim.Adam([dict(params=[p for p in model.parameters() if id(p) not in ids]),
                                dict(params=coup, lr=hp["lr"] * hp["coup_mult"], lr_mult=hp["coup_mult"])],
                               lr=hp["lr"])
    else:                                             # SparseTSF, SWIFT: exactly as released
        opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    crit = nn.MSELoss()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    path = os.path.join(ckpt_dir, f"{dataset}_{H}_{name.replace(' ', '_')}_{seed}.pth")
    best, wait, best_epoch, hist = np.inf, 0, 0, []
    t_train = 0.0
    log(f"   [{name}] seed={seed} params={params} lr={hp['lr']} batch={hp['batch']} "
        f"train batches/epoch={len(dl['train'])}"
        + (f" w={hp['w']}" if "w" in hp else f" kappa={hp['kappa']} dropout={hp['dropout'] if hp['use_dropout'] else 0} "
                                              f"revin={hp['revin']}"))
    for epoch in range(1, ec.EPOCHS + 1):
        t0 = time.time()
        losses = []
        for x, y in bar(dl["train"], desc=f"{dataset} H={H} {name} s{seed} ep{epoch}", leave=False, unit="batch"):
            opt.zero_grad()
            loss = crit(model(x.to(device))[:, -H:, :], y.to(device))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - t0
        t_train += dt
        tr = float(np.average(losses))
        va = batch_loss(model, dl["val"], H, device, crit)
        te = batch_loss(model, dl["test"], H, device, crit)
        lr = opt.param_groups[0]["lr"]
        improved = va <= best                    # EarlyStopping: ties count as improvement
        if improved:
            best, wait, best_epoch = va, 0, epoch
            torch.save(model.state_dict(), path)
        else:
            wait += 1
        hist.append(dict(dataset=dataset, H=H, model=name, seed=seed, epoch=epoch, lr=lr, train_loss=tr,
                         val_loss=va, test_loss=te, epoch_sec=dt))
        log(f"      epoch {epoch:2d}  lr={lr:.2e}  train={tr:.4f}  val={va:.4f}  test={te:.4f}  "
            f"({dt:.1f}s){'  *' if improved else f'  early-stop {wait}/{ec.PATIENCE}'}")
        if wait >= ec.PATIENCE:
            break
        adjust_learning_rate(opt, epoch, hp["lr"], ec.LRADJ)
    model.load_state_dict(torch.load(path, map_location=device))
    mse, mae = test_metrics(model, dl["test"], H, device)
    val_mse, _ = test_metrics(model, DataLoader(ds["val"], batch_size=128), H, device)
    row = dict(dataset=dataset, H=H, model=name, seed=seed, params=params, macs=em.macs(name, dataset, H, hp),
               epochs=len(hist), best_epoch=best_epoch, train_sec=round(t_train, 2),
               sec_per_epoch=round(t_train / len(hist), 3), val_mse=val_mse, test_mse=mse, test_mae=mae)
    log(f"      -> best epoch {best_epoch}: test MSE={mse:.4f}  MAE={mae:.4f}  "
        f"(train {t_train:.1f}s, {t_train / len(hist):.2f}s/epoch)")
    return row, hist


def main():
    global log
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--sparsetsf", default="./original/SparseTSF", help="path of the SparseTSF repository")
    ap.add_argument("--swift", default="./original/SWIFT", help="path of the SWIFT repository")
    ap.add_argument("--out", default="results_e2e")
    ap.add_argument("--datasets", nargs="*", default=list(config.DATASETS))
    ap.add_argument("--horizons", nargs="*", type=int, default=config.HORIZONS)
    ap.add_argument("--models", nargs="*", default=ec.MODELS)
    ap.add_argument("--seeds", nargs="*", type=int, default=ec.SEEDS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-workers", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ckpt = os.path.join(a.out, "checkpoints"); os.makedirs(ckpt, exist_ok=True)
    log = Log(f"{a.out}/log.txt")
    repos = dict(sparsetsf=a.sparsetsf, swift=a.swift)
    res_f, hist_f = f"{a.out}/e2e.csv", f"{a.out}/e2e_history.csv"
    rows = pd.read_csv(res_f).to_dict("records") if os.path.exists(res_f) else []
    hist = pd.read_csv(hist_f).to_dict("records") if os.path.exists(hist_f) else []
    done = {(r["dataset"], r["H"], r["model"], r["seed"]) for r in rows}
    log(f"Run {time.strftime('%Y-%m-%d %H:%M')}  datasets={a.datasets} horizons={a.horizons} models={a.models} "
        f"seeds={a.seeds} device={a.device}  L={ec.SEQ_LEN} epochs={ec.EPOCHS} patience={ec.PATIENCE} "
        f"lradj={ec.LRADJ}")
    for dataset in a.datasets:
        splits = data.load(dataset, a.data, L=ec.SEQ_LEN)
        C = splits["train"].shape[0]
        log("=" * 96)
        log(f"{dataset}: {C} channels; split lengths train/val/test = "
            f"{[splits[k].shape[1] for k in ('train', 'val', 'test')]} steps")
        for H in a.horizons:
            n = {k: splits[k].shape[1] - ec.SEQ_LEN - H + 1 for k in splits}
            log("-" * 96)
            log(f"{dataset}  L={ec.SEQ_LEN}  H={H}  windows train/val/test = {n['train']}/{n['val']}/{n['test']} "
                f"(x {C} channels in every batch)")
            for name in a.models:
                for seed in a.seeds:
                    if (dataset, H, name, seed) in done:
                        continue
                    row, h = run_one(name, dataset, H, seed, splits, repos, a.device, a.num_workers, ckpt)
                    if row is None:
                        log(f"   [{name}] skipped: not defined for {dataset} (no composite period / w_released = w)"); break
                    rows.append(row); hist += h
                    pd.DataFrame(rows).to_csv(res_f, index=False)
                    pd.DataFrame(hist).to_csv(hist_f, index=False)
            sub = pd.DataFrame([r for r in rows if r["dataset"] == dataset and r["H"] == H])
            if len(sub):
                s = sub.groupby("model").agg(params=("params", "first"), test_mse=("test_mse", "mean"),
                                             std=("test_mse", "std"), test_mae=("test_mae", "mean"),
                                             sec_per_epoch=("sec_per_epoch", "mean"))
                log(f"   Results {dataset} H={H} (mean over seeds):")
                log("\n".join("      " + l for l in s.sort_values("test_mse").to_string(float_format="%.4f").split("\n")))
    log("done")


if __name__ == "__main__":
    main()