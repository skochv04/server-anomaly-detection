import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from common import ZERO_SHOT, evaluate, load_series, sliding_window, smd_files
from gru_ad import GRUAD
from TSB_AD.models.LSTMAD import LSTMAD
from TSB_AD.utils.dataset import ForecastDataset

TRAINED = {"LSTM": LSTMAD, "GRU": GRUAD}

parser = argparse.ArgumentParser()
parser.add_argument("--methods", nargs="+", required=True, choices=[*TRAINED, *ZERO_SHOT, "Var", "Dist"])
parser.add_argument("--history", nargs="+", default=["250", "500", "1000", "2000", "full"])
parser.add_argument("--seeds", type=int, default=3)
parser.add_argument("--index", type=int, default=None)
parser.add_argument("--scaling", choices=["train", "history"], default="train")
parser.add_argument("--data", default="data/TSB-AD-M")
parser.add_argument("--out", default=None)
args = parser.parse_args()
args.out = args.out or ("results/coldstart" if args.scaling == "train" else "results/coldstart-history-scaling")

files = smd_files(args.data)
if args.index is not None:
    files = [files[args.index]]
out_dir = Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)


def train(clf, data):
    cut = int((1 - clf.validation_size) * len(data))
    shape = (-1, clf.feats * clf.pred_len)
    train_loader = DataLoader(ForecastDataset(data[:cut], window_size=clf.window_size, pred_len=clf.pred_len),
                              batch_size=clf.batch_size, shuffle=True)
    valid_loader = DataLoader(ForecastDataset(data[max(0, cut - clf.window_size):], window_size=clf.window_size,
                                              pred_len=clf.pred_len),
                              batch_size=clf.batch_size, shuffle=False)
    for epoch in range(1, clf.epochs + 1):
        clf.model.train()
        for x, y in train_loader:
            x, y = x.to(clf.device), y.to(clf.device)
            clf.optimizer.zero_grad()
            loss = clf.loss(clf.model(x).view(shape), y.view(shape))
            loss.backward()
            clf.optimizer.step()
        clf.model.eval()
        total = 0.0
        with torch.no_grad():
            for x, y in valid_loader:
                x, y = x.to(clf.device), y.to(clf.device)
                total += clf.loss(clf.model(x).view(shape), y.view(shape)).item()
        clf.scheduler.step()
        clf.early_stopping(total / max(len(valid_loader), 1), clf.model)
        if clf.early_stopping.early_stop or epoch == clf.epochs - 1:
            return epoch
    return clf.epochs


def trained_score(method, data, history, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    clf = TRAINED[method](window_size=100, pred_len=1, lr=0.0008, feats=data.shape[1], batch_size=128)
    epochs = train(clf, data[:history]) if history else 0
    return clf.decision_function(data), epochs


def window_var(data, w):
    return pd.DataFrame(data).rolling(w, min_periods=1).var().fillna(0).values.mean(axis=1)


def zero_shot_score(method, path, raw, train_len, history):
    err = np.load(Path(ZERO_SHOT[method]) / f"{path.stem}.npy")
    full_scale = StandardScaler().fit(raw[:train_len]).scale_
    short_scale = StandardScaler().fit(raw[:history]).scale_
    return (err * (full_scale / short_scale) ** 2).mean(axis=1)


for method in args.methods:
    out = out_dir / f"{method.lower()}.csv"
    rows = pd.read_csv(out, dtype={"server": str, "history": str}).to_dict("records") if out.exists() else []
    done = {(r["server"], r["history"], r["seed"]) for r in rows}
    seeds = range(args.seeds) if method in TRAINED else [0]

    for path in files:
        if method in ZERO_SHOT and not (Path(ZERO_SHOT[method]) / f"{path.stem}.npy").exists():
            print(f"no scores for {method} {path.name}", flush=True)
            continue
        server = path.name[:3]
        raw, full_data, label, train_len = load_series(path)
        w = sliding_window(full_data)
        for h in args.history:
            history = train_len if h == "full" else int(h)
            if history > train_len or (history == 0 and method not in TRAINED):
                continue
            scale_len = history if args.scaling == "history" else train_len
            raw, data, label, train_len = load_series(path, fit_len=scale_len)
            for seed in seeds:
                if (server, h, seed) in done:
                    continue
                t0 = time.time()
                epochs = None
                if method in TRAINED:
                    score, epochs = trained_score(method, data, history, seed)
                elif method == "Var":
                    score = window_var(data, w)
                elif method == "Dist":
                    score = (data ** 2).mean(axis=1)
                else:
                    score = zero_shot_score(method, path, raw, train_len, scale_len)
                seconds = time.time() - t0
                vus, f1 = evaluate(score, label, train_len, w)
                rows.append({"server": server, "method": method, "history": h, "minutes": history,
                             "seed": seed, "train_len": train_len, "epochs": epochs,
                             "VUS-PR": round(vus, 4), "Standard-F1": round(f1, 4), "seconds": round(seconds, 1)})
                pd.DataFrame(rows).to_csv(out, index=False)
                print(f"{server} {method} history={h} seed={seed} epochs={epochs} VUS-PR={vus:.3f} "
                      f"seconds={seconds:.1f}", flush=True)

    table = pd.DataFrame(rows)
    if len(table):
        print(table.groupby("history", sort=False)["VUS-PR"].agg(["mean", "count"]).round(3).to_string())
