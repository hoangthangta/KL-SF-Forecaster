"""Run all experiments: tests, synthetic, least-squares fitting, end-to-end training, tables.

    python run_all.py                       # everything
    python run_all.py --skip-e2e            # least-squares fitting only
    python run_all.py --skip-exact          # end-to-end only
    python run_all.py --datasets ETTh1 --seeds 2023 2024
"""
import argparse
import glob
import os
import subprocess
import sys
import time

import pandas as pd

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic"]
SEEDS = [2023, 2024, 2025, 2026, 2027]


def run(cmd, threads=None, stdout=None):
    env = dict(os.environ)
    if threads:
        env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    print(f"\n>> {' '.join(cmd)}", flush=True)
    t = time.time()
    subprocess.run(cmd, env=env, check=True, stdout=stdout)
    print(f"<< done in {(time.time() - t) / 60:.1f} min", flush=True)


def tests_pass(cmd):
    """Run a test script and stop if any line reports FAIL."""
    print(f"\n>> {' '.join(cmd)}", flush=True)
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    print(out)
    if "FAIL" in out:
        sys.exit(f"stopped: a test failed in {cmd[1]}")


def merge(src_glob, dst_dir, files):
    os.makedirs(dst_dir, exist_ok=True)
    for f in files:
        parts = [pd.read_csv(p) for p in sorted(glob.glob(f"{src_glob}/{f}"))
                 if os.path.normpath(dst_dir) not in os.path.normpath(p)]
        if parts:
            pd.concat(parts).to_csv(f"{dst_dir}/{f}", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./dataset")
    ap.add_argument("--sparsetsf", default="./original/SparseTSF")
    ap.add_argument("--swift", default="./original/SWIFT")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--jobs", type=int, default=6, help="ridge strengths fitted in parallel (exact fitting)")
    ap.add_argument("--rows", type=int, default=16384, help="samples per block for the window moments")
    ap.add_argument("--models", nargs="*", default=None,
                    help="exact fitting: only these models, merged into the existing results/<dataset>")
    ap.add_argument("--e2e-models", nargs="*", default=None, help="end-to-end: only these models")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-synth", action="store_true")
    ap.add_argument("--skip-exact", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    a = ap.parse_args()
    py = sys.executable
    t0 = time.time()

    # 0. tests
    if not a.skip_tests:
        tests_pass([py, "tests.py"])
        tests_pass([py, "tests_data.py", "--data", a.data])
        if not a.skip_e2e:
            tests_pass([py, "tests_e2e.py", "--data", a.data, "--sparsetsf", a.sparsetsf, "--swift", a.swift])
            tests_pass([py, "tests_klsf.py", "--sparsetsf", a.sparsetsf, "--swift", a.swift])

    # 1. synthetic data and closed forms
    if not a.skip_synth:
        run([py, "exp_synth.py", "--out", "results/synth"])

    # 2. least-squares fitting, one folder per dataset
    if not a.skip_exact:
        for ds in a.datasets:
            run([py, "exp_real.py", "--data", a.data, "--out", f"results/{ds}", "--datasets", ds,
                 "--jobs", str(a.jobs), "--device", a.device, "--rows", str(a.rows)]
                + (["--models", *a.models] if a.models else []), threads=1)
        merge("results/*", "results/all", ["acc.csv", "history.csv", "equiv.csv", "diag_models.csv"])
        with open("results/all/tables.tex", "w") as fh:
            run([py, "make_tables.py", "--res", "results/all"], stdout=fh)

    # 3. end-to-end training, all datasets in one resumable folder
    if not a.skip_e2e:
        for ds in a.datasets:
            run([py, "e2e_train.py", "--data", a.data, "--sparsetsf", a.sparsetsf, "--swift", a.swift,
                 "--out", "results_e2e", "--datasets", ds, "--device", a.device,
                 "--seeds", *map(str, a.seeds)] + (["--models", *a.e2e_models] if a.e2e_models else []))
        with open("results_e2e/tables_e2e.tex", "w") as fh:
            run([py, "e2e_tables.py", "--res", "results_e2e"], stdout=fh)

    print(f"\nall done in {(time.time() - t0) / 3600:.2f} h")
    print("send: results/all/acc.csv, results/all/diag_models.csv, results/all/equiv.csv, results_e2e/e2e.csv")


if __name__ == "__main__":
    main()
