import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_series, smd_files

ZERO_SHOT = {"TiRex-2": "scores/tirex2", "Toto": "scores/toto",
             "TiRex-2-h1": "scores/tirex2_h1", "Toto-h1": "scores/toto_h1"}

parser = argparse.ArgumentParser()
parser.add_argument("--methods", nargs="+", required=True)
parser.add_argument("--quantile", type=float, default=0.99)
parser.add_argument("--calib", type=float, default=0.2)
parser.add_argument("--gap", type=int, default=0)
parser.add_argument("--data", default="data/TSB-AD-M")
parser.add_argument("--scores", default="scores")
parser.add_argument("--out", default="results/alarms")
args = parser.parse_args()

out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)


def segments(mask, gap=0):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    segs = [[s, e] for s, e in zip(edges[::2], edges[1::2])]
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def runs(method, path):
    if method in ZERO_SHOT:
        f = Path(ZERO_SHOT[method]) / f"{path.stem}.npy"
        return [(0, np.load(f).mean(axis=1))] if f.exists() else []
    files = sorted(Path(args.scores).glob(f"{path.stem}_{method}_seed*.npy"))
    return [(int(f.stem.rsplit("_seed", 1)[1]), np.load(f).astype(float)) for f in files]


for method in args.methods:
    rows = []
    for path in smd_files(args.data):
        raw, data, label, train_len = load_series(path)
        test_label = label[train_len:].astype(bool)
        days = len(test_label) / 1440
        anomalies = segments(test_label)
        calib_start = int((1 - args.calib) * train_len)
        for seed, score in runs(method, path):
            threshold = np.nanquantile(score[calib_start:train_len], args.quantile)
            alarm = np.nan_to_num(score[train_len:], nan=-np.inf) > threshold
            events = segments(alarm, args.gap)
            found = [s for s, e in anomalies if alarm[s:e].any()]
            delays = [int(np.argmax(alarm[s:e])) for s, e in anomalies if alarm[s:e].any()]
            correct = sum(test_label[s:e].any() for s, e in events)
            hit_minutes = int((alarm & test_label).sum())
            rows.append({"server": path.name[:3], "method": method, "seed": seed, "train_len": train_len,
                         "threshold": threshold, "anomalies": len(anomalies), "found": len(found),
                         "median_delay": float(np.median(delays)) if delays else np.nan,
                         "events": len(events), "correct_events": correct, "false_events": len(events) - correct,
                         "false_per_day": round((len(events) - correct) / days, 2),
                         "alarm_share": round(alarm.mean(), 4),
                         "minute_precision": round(hit_minutes / alarm.sum(), 4) if alarm.any() else np.nan,
                         "minute_recall": round(hit_minutes / test_label.sum(), 4)})
    if not rows:
        print(f"{method}: no score files found", flush=True)
        continue
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"{method.lower()}.csv", index=False)
    print(f"{method}: servers={table['server'].nunique()} runs={len(table)} "
          f"time in alarm={table['alarm_share'].mean():.1%}, "
          f"found={table['found'].sum() / table['anomalies'].sum():.1%} of anomalies, "
          f"correct alarms={table['correct_events'].sum() / max(table['events'].sum(), 1):.1%}, "
          f"false alarms per day={table['false_per_day'].mean():.1f}, "
          f"minute precision={table['minute_precision'].mean():.1%}, "
          f"minute recall={table['minute_recall'].mean():.1%}, "
          f"median delay={table['median_delay'].median():.0f} min", flush=True)
