import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_series, score_runs, segments, smd_files

GROUPS = [("short", 1, 10), ("medium", 11, 60), ("long", 61, None)]

parser = argparse.ArgumentParser()
parser.add_argument("--methods", nargs="+", required=True)
parser.add_argument("--data", default="data/TSB-AD-M")
parser.add_argument("--scores", default="scores")
parser.add_argument("--out", default="results/lengths")
args = parser.parse_args()

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)


def group(length):
    return next(name for name, low, high in GROUPS if length >= low and (high is None or length <= high))


def separation(values, normal_sorted):
    below = np.searchsorted(normal_sorted, values, side="left")
    not_above = np.searchsorted(normal_sorted, values, side="right")
    return float(((below + not_above) / 2 / len(normal_sorted)).mean())


for method in args.methods:
    rows = []
    for path in smd_files(args.data):
        raw, data, label, train_len = load_series(path)
        test_label = label[train_len:].astype(bool)
        for seed, score in score_runs(method, path, args.scores):
            test_score = np.nan_to_num(score[train_len:], nan=0.0)
            normal_sorted = np.sort(test_score[~test_label])
            for s, e in segments(test_label):
                values = test_score[s:e]
                half = (e - s) // 2
                rows.append({"server": path.name[:3], "method": method, "seed": seed, "start": s,
                             "length": e - s, "group": group(e - s),
                             "separation": round(separation(values, normal_sorted), 4),
                             "first_half": round(separation(values[:half], normal_sorted), 4) if half else np.nan,
                             "second_half": round(separation(values[half:], normal_sorted), 4) if half else np.nan})
    if not rows:
        print(f"{method}: no score files found", flush=True)
        continue
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"{method.lower()}.csv", index=False)
    per_group = table.groupby("group")["separation"].mean()
    long = table[table["group"] == "long"]
    print(f"{method}: " + ", ".join(f"{g}={per_group[g]:.3f}" for g, _, _ in GROUPS if g in per_group)
          + f" | long anomalies: first half={long['first_half'].mean():.3f}, "
          f"second half={long['second_half'].mean():.3f}", flush=True)
