"""Settings of end-to-end training, copied from the released scripts, and the model lists.

SparseTSF: scripts/SparseTSF/linear/<dataset>.sh (commit 956823c).
SWIFT:     scripts/SWIFT/<dataset>.sh (commit f1f4be7).
Options not set in the scripts use run_longExp.py defaults: Adam, MSE, lradj='type3'.
"""
SEQ_LEN = 720
EPOCHS = 30
PATIENCE = 5
LRADJ = "type3"
SEEDS = [2023, 2024, 2025, 2026, 2027]

# SparseTSF (linear): same for every horizon. w = period_len of the script.
SPARSETSF = {
    "ETTh1":       dict(lr=0.02, batch=256, w=24),
    "ETTh2":       dict(lr=0.03, batch=256, w=24),
    "ETTm1":       dict(lr=0.02, batch=256, w=4),
    "ETTm2":       dict(lr=0.02, batch=256, w=4),
    "Weather":     dict(lr=0.02, batch=256, w=4),
    "Electricity": dict(lr=0.02, batch=128, w=24),
    "Traffic":     dict(lr=0.03, batch=128, w=24),
}

# SWIFT-Linear, per horizon. revin: script has no --no_revin; dropout only with --use_convdropout.
def _s(lr, batch, kappa, dropout, use_dropout=True, revin=False):
    return dict(lr=lr, batch=batch, kappa=kappa, dropout=dropout, use_dropout=use_dropout, revin=revin)


SWIFT = {
    "ETTh1": {96: _s(0.02, 256, 13, 0.4), 192: _s(0.03, 256, 13, 0.4),
              336: _s(0.01, 128, 13, 0.4), 720: _s(0.03, 256, 13, 0.4)},
    "ETTh2": {96: _s(0.02, 128, 13, 0.1), 192: _s(0.025, 256, 13, 0.1),
              336: _s(0.003, 64, 13, 0.1), 720: _s(0.001, 32, 13, 0.1)},
    "ETTm1": {96: _s(0.001, 64, 3, 0.1), 192: _s(0.005, 256, 3, 0.1),
              336: _s(0.005, 256, 3, 0.1), 720: _s(0.01, 256, 3, 0.1)},
    "ETTm2": {96: _s(0.01, 256, 17, 0.02), 192: _s(0.003, 128, 5, 0.02),
              336: _s(0.005, 128, 17, 0.02), 720: _s(0.005, 128, 17, 0.02)},
    "Weather": {H: _s(0.001, 16, 25, 0.01, revin=True) for H in (96, 192, 336, 720)},
    "Electricity": {96: _s(0.001, 4, 25, 0.01, use_dropout=False, revin=True),
                    192: _s(0.001, 4, 25, 0.02, revin=True),
                    336: _s(0.02, 256, 25, 0.02, revin=True),
                    720: _s(0.005, 16, 25, 0.02, revin=True)},
    "Traffic": {96: _s(0.01, 32, 25, 0.01, revin=True), 192: _s(0.005, 16, 25, 0.01, revin=True),
                336: _s(0.01, 16, 25, 0.01, revin=True),
                720: _s(0.01, 32, 25, 0.03, use_dropout=False, revin=True)},
}

# names of the first KL-SF version; still accepted by e2e_models.build, not run by default
LEGACY_KLSF = ["KL-SF full", "KL-SF low-rank", "KL-SF rank-1", "KL-SF banded", "KL-SF Kron",
               "KL-SF full (w=4)", "KL-SF banded (w=4)"]

# ---------------------------------------------------------------- KL-SF family (e2e_klsf.py)
# KL-SF period = period of the released SparseTSF scripts; "(w=X)" in a name overrides it.
KLSF_W = {"ETTh1": 24, "ETTh2": 24, "ETTm1": 4, "ETTm2": 4, "Weather": 4, "Electricity": 24, "Traffic": 24}
# w and the coupling lr multiplier were chosen on validation MSE (screen_klsf.py).
KLSF_COUP_MULT = 1.0
# SWIFT-MLP: settings of electricity.sh / traffic.sh. Other datasets have no released script:
# they use their SWIFT-Linear settings and the hidden sizes of electricity.sh.
SWIFT_MLP_HIDDEN = {
    "Electricity": {96: 128, 192: 188, 336: 256, 720: 512},          # electricity.sh
    "Traffic": {96: 192, 192: 256, 336: 256, 720: 512},              # traffic.sh
}
SWIFT_MLP_RELEASED = ("Electricity", "Traffic")
SWIFT_MLP = {ds: {H: dict(SWIFT[ds][H], hidden=SWIFT_MLP_HIDDEN.get(ds, SWIFT_MLP_HIDDEN["Electricity"])[H],
                          released=ds in SWIFT_MLP_RELEASED)
                  for H in (96, 192, 336, 720)} for ds in SWIFT}

# ---------------------------------------------------------------- two comparison tracks
# A: pure DSF, baseline extras switched off. B: full components (+ST: SparseTSF conv;
#    +SW: SWIFT bias, RevIN, dropout, lr and batch of the same dataset and H).
# Budget cells: S = SparseTSF, W = SWIFT-Linear (+1 %), light = smaller.
# Main: KL-SF-B (S), KL-SF-K2 (light), KL-SF-K8 (W). Ablation: KL-SF-banded, -R1, -full (K = 1).
# Main variants were selected on validation MSE (screen_klsf.py) within their budget.
CANDIDATES_A = ["KL-SF-B", "KL-SF-B2", "KL-SF-K2", "KL-SF-K4w4", "KL-SF-K8"]
CANDIDATES_B = ["KL-SF-B +ST", "KL-SF-B2 +ST", "KL-SF-K2 +ST", "KL-SF-K2 +SW", "KL-SF-K4w4 +SW", "KL-SF-K8 +SW"]
FINAL_A = {"S": "KL-SF-B", "W": "KL-SF-K8", "light": "KL-SF-K2"}
FINAL_B = {"S": "KL-SF-B +ST", "W": "KL-SF-K8 +SW", "light": "KL-SF-K2 +SW"}
REFERENCE = {("A", "S"): "SparseTSF core", ("A", "W"): "SWIFT core",
             ("B", "S"): "SparseTSF", ("B", "W"): "SWIFT-Linear"}
TRACK_A = ["SparseTSF core", "SWIFT core"] + list(FINAL_A.values())
# SWIFT-MLP: non-linear reference of track B
TRACK_B = ["SparseTSF", "SWIFT-Linear", "SWIFT-MLP"] + list(FINAL_B.values())
ABLATION = ["KL-SF-banded", "KL-SF-R1", "KL-SF-full"]

# default model list of e2e_train.py
MODELS = TRACK_A + TRACK_B + ABLATION
