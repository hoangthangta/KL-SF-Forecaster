"""Download the 7 dataset CSV files and check their number of rows and columns.

    python download_data.py [--out ./dataset]
"""
import argparse
import os
import urllib.request

import pandas as pd

ETT = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}"
PILE = "https://huggingface.co/datasets/AutonLab/Timeseries-PILE/resolve/main/forecasting/autoformer/{}"
WEATHER2 = "https://huggingface.co/datasets/pkr7098/weather/resolve/main/{}"

FILES = {                     # file: (rows, columns incl. 'date', [urls])
    "ETTh1.csv":   (17420, 8,  [ETT, PILE]),
    "ETTh2.csv":   (17420, 8,  [ETT, PILE]),
    "ETTm1.csv":   (69680, 8,  [ETT, PILE]),
    "ETTm2.csv":   (69680, 8,  [ETT, PILE]),
    "weather.csv": (52696, 22, [PILE, WEATHER2]),
    "electricity.csv": (26304, 322, [PILE]),
    "traffic.csv":     (17544, 863, [PILE]),
}


def valid(path, rows, cols):
    try:
        df = pd.read_csv(path)
    except Exception:
        return False
    return df.shape == (rows, cols) and df.columns[0] == "date" and "OT" in df.columns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--only", nargs="*", default=None, help="e.g. --only electricity.csv traffic.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, (rows, cols, urls) in FILES.items():
        if a.only and name not in a.only:
            continue
        path = os.path.join(a.out, name)
        if valid(path, rows, cols):
            print(f"ok    {name:12s} already present ({rows} x {cols})")
            continue
        for u in urls:
            url = u.format(name)
            try:
                print(f"get   {url}")
                urllib.request.urlretrieve(url, path)
            except Exception as e:
                print(f"      failed: {e}")
                continue
            if valid(path, rows, cols):
                print(f"ok    {name:12s} {rows} x {cols}")
                break
            print("      unexpected content, trying the next source")
        else:
            raise SystemExit(f"could not download {name}; place it in {a.out} by hand")


if __name__ == "__main__":
    main()
