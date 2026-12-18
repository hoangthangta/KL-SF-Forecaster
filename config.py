"""Shared settings: datasets, L = 720, horizons, periods, SWIFT kernel sizes, ridge grid.

If w does not divide L, period models use the last floor(L/w)*w steps of the window;
if w does not divide H, they predict ceil(H/w)*w steps and crop to H.
"""

L = 720
HORIZONS = [96, 192, 336, 720]

# split borders: Dataset_ETT_hour ('ett_h'), Dataset_ETT_minute ('ett_m'), Dataset_Custom 70/10/20 ('custom')
DATASETS = {
    "ETTh1":   dict(file="ETTh1.csv",   split="ett_h",  w=24,  w_released=24, kron=None),
    "ETTh2":   dict(file="ETTh2.csv",   split="ett_h",  w=24,  w_released=24, kron=None),
    "ETTm1":   dict(file="ETTm1.csv",   split="ett_m",  w=96,  w_released=4,  kron=(24, 4)),
    "ETTm2":   dict(file="ETTm2.csv",   split="ett_m",  w=96,  w_released=4,  kron=(24, 4)),
    "Weather": dict(file="weather.csv", split="custom", w=144, w_released=4,  kron=(24, 6)),
    "Electricity": dict(file="electricity.csv", split="custom", w=24, w_released=24, kron=None),
    "Traffic":     dict(file="traffic.csv",     split="custom", w=24, w_released=24, kron=None),
}

# SWIFT-Linear kernel size kappa per (dataset, H), from the released scripts (commit f1f4be7)
SWIFT_KAPPA = {
    "ETTh1":   {96: 13, 192: 13, 336: 13, 720: 13},
    "ETTh2":   {96: 13, 192: 13, 336: 13, 720: 13},
    "ETTm1":   {96: 3,  192: 3,  336: 3,  720: 3},
    "ETTm2":   {96: 17, 192: 5,  336: 17, 720: 17},
    "Weather": {96: 25, 192: 25, 336: 25, 720: 25},
    "Electricity": {96: 25, 192: 25, 336: 25, 720: 25},
    "Traffic":     {96: 25, 192: 25, 336: 25, 720: 25},
}

TARGET = "OT"            # only used to reproduce the column order of Dataset_Custom
LOWRANK_K = 2            # rank bound k of D in G = I + D
ALPHAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]   # ridge grid, relative to mean Gram diagonal
ALS_SWEEPS = 8
ROWS = 32768             # samples per block when summing window moments (memory only; results do not change)
DEVICE = "cpu"            # "cuda" computes the window moments with PyTorch on the GPU (exp_real.py --device)
