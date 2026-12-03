import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TRAINED, ZERO_SHOT, BASELINE = "#257de0", "#f47230", "#8a8a8a"
TEXT, GRID = "#191919", "#e5e5e5"
STYLE = {"LSTM": (TRAINED, "-", "o"), "GRU": (TRAINED, "--", "s"),
         "TiRex-2": (ZERO_SHOT, "-", "o"), "Toto": (ZERO_SHOT, "--", "s"),
         "Dist": (BASELINE, "-", "o"), "Var": (BASELINE, "--", "s")}
NAMES = {"Var": "Window variance", "Dist": "Distance from normal", "Toto": "Toto 2.0"}
HISTORY = ["250", "500", "1000", "2000", "full"]
TICKS = ["250\n(4 h)", "500\n(8 h)", "1,000\n(17 h)", "2,000\n(33 h)", "full\ntraining part"]

parser = argparse.ArgumentParser()
parser.add_argument("--min-train", type=int, default=2000)
parser.add_argument("--out", default="docs/figures/coldstart.png")
args = parser.parse_args()

plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False})

panels = [("results/coldstart-history-scaling", "Scaling from the first minutes only"),
          ("results/coldstart", "Scaling from the full training part")]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
servers = None
for ax, (folder, title) in zip(axes, panels):
    files = sorted(Path(folder).glob("*.csv"))
    table = pd.concat([pd.read_csv(f, dtype={"server": str, "history": str}) for f in files])
    table = table[(table["train_len"] >= args.min_train) & table["history"].isin(HISTORY)]
    servers = table["server"].nunique()
    mean = table.groupby(["method", "server", "history"])["VUS-PR"].mean().groupby(["method", "history"]).mean()
    for method, (color, line, marker) in STYLE.items():
        if method not in mean.index.get_level_values(0):
            continue
        values = mean[method].reindex(HISTORY)
        ax.plot(range(len(HISTORY)), values, color=color, linestyle=line, marker=marker, markersize=6,
                linewidth=2, markeredgecolor="white", label=NAMES.get(method, method))
    ax.set_xticks(range(len(HISTORY)), TICKS)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("Minutes of history")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
axes[0].set_ylabel(f"Mean VUS-PR on {servers} servers")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc="upper left", ncol=len(labels), bbox_to_anchor=(0.01, 0.95))
fig.suptitle(f"Cold start on the {servers} servers with at least {args.min_train:,} training minutes",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.89))
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200)
print(f"saved {out}")
