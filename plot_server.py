import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_series, score_runs, segments, smd_files

TRAINED, ZERO_SHOT, BASELINE = "#257de0", "#f47230", "#8a8a8a"
TEXT, GRID, ANOMALY, METRIC = "#191919", "#e5e5e5", "#f3d9d9", "#4a4a4a"
GROUP = {"LSTM": TRAINED, "GRU": TRAINED, "TiRex-2": ZERO_SHOT, "Toto": ZERO_SHOT,
         "TiRex-2-h1": ZERO_SHOT, "Toto-h1": ZERO_SHOT}
NAMES = {"Var": "Window variance", "Dist": "Distance from normal", "IForest": "Isolation Forest", "Toto": "Toto 2.0"}

parser = argparse.ArgumentParser()
parser.add_argument("--server", required=True)
parser.add_argument("--methods", nargs="+", default=["LSTM", "GRU", "TiRex-2", "Toto", "Var"])
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--metrics", type=int, default=3)
parser.add_argument("--days", nargs=2, type=float, default=None)
parser.add_argument("--quantile", type=float, default=0.99)
parser.add_argument("--calib", type=float, default=0.2)
parser.add_argument("--data", default="data/TSB-AD-M")
parser.add_argument("--scores", default="scores")
parser.add_argument("--results", default="results")
parser.add_argument("--out", default="docs/figures")
args = parser.parse_args()

plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False})

path = next(p for p in smd_files(args.data) if p.name.startswith(args.server))
raw, data, label, train_len = load_series(path)
columns = pd.read_csv(path, nrows=0).columns[:-1]
test = data[train_len:]
test_label = label[train_len:].astype(bool)
days = np.arange(len(test)) / 1440
view = slice(None) if args.days is None else (days >= args.days[0]) & (days <= args.days[1])

results = pd.concat([pd.read_csv(f, dtype={"server": str}) for f in Path(args.results).glob("*.csv")])
results["server"] = results["server"].str.zfill(3)

normal = test[~test_label]
shift = np.abs(test[test_label].mean(axis=0) - normal.mean(axis=0))
top = np.argsort(shift)[::-1][:args.metrics]

panels = [("metric", int(m)) for m in top]
calib_start = int((1 - args.calib) * train_len)
for method in args.methods:
    runs = dict(score_runs(method, path, args.scores))
    seed = args.seed if args.seed in runs else 0
    if seed not in runs:
        print(f"no scores for {method}, skipped", flush=True)
        continue
    panels.append((method, runs[seed], seed))

fig, axes = plt.subplots(len(panels), 1, figsize=(10, 1.25 * len(panels) + 0.6), sharex=True)
for ax, panel in zip(np.atleast_1d(axes), panels):
    for s, e in segments(test_label):
        ax.axvspan(days[s], days[e - 1] + 1 / 1440, color=ANOMALY, linewidth=0, zorder=0)
    if panel[0] == "metric":
        m = panel[1]
        ax.plot(days[view], test[view, m], color=METRIC, linewidth=0.8)
        ax.set_title(f"metric {columns[m]} in train std units, mean shift in anomalies {shift[m]:.1f}",
                     loc="left", fontsize=9, pad=3)
    else:
        method, score, seed = panel
        threshold = np.nanquantile(score[calib_start:train_len], args.quantile)
        s = np.asarray(score[train_len:], dtype=float)
        alarm_share = (np.nan_to_num(s, nan=-np.inf) > threshold).mean()
        row = results[(results["server"] == args.server) & (results["method"] == method)
                      & (results["seed"] == seed)]
        vus = f", VUS-PR {row['VUS-PR'].iloc[0]:.2f}" if len(row) else ""
        ax.plot(days[view], s[view], color=GROUP.get(method, BASELINE), linewidth=0.8)
        ax.axhline(threshold, color=TEXT, linewidth=1, linestyle="--")
        ax.set_yscale("log")
        ax.set_title(f"{NAMES.get(method, method)} score{vus}, above threshold {alarm_share:.0%} of the time",
                     loc="left", fontsize=9, pad=3)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.margins(x=0)
    if args.days is not None:
        ax.set_xlim(*args.days)

axes = np.atleast_1d(axes)
axes[-1].set_xlabel("Days since the start of the test part")
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ANOMALY, label="labeled anomaly"),
                    plt.Line2D([], [], color=TEXT, linestyle="--", label="label-free threshold")],
           frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1, 1))
fig.suptitle(f"Server {args.server}, test part", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97))
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
suffix = "" if args.days is None else f"_days{args.days[0]:g}-{args.days[1]:g}"
fig.savefig(out / f"server_{args.server}{suffix}.png", dpi=200)
print(f"saved {out / f'server_{args.server}{suffix}.png'}", flush=True)
