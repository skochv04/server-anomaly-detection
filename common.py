from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

np.Inf = np.inf

from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank


ZERO_SHOT = {"TiRex-2": "scores/tirex2", "Toto": "scores/toto",
             "TiRex-2-h1": "scores/tirex2_h1", "Toto-h1": "scores/toto_h1"}


def score_runs(method, path, score_dir="scores"):
    path = Path(path)
    if method in ZERO_SHOT:
        f = Path(ZERO_SHOT[method]) / f"{path.stem}.npy"
        return [(0, np.load(f).mean(axis=1))] if f.exists() else []
    files = sorted(Path(score_dir).glob(f"{path.stem}_{method}_seed*.npy"))
    return [(int(f.stem.rsplit("_seed", 1)[1]), np.load(f).astype(float)) for f in files]


def segments(mask, gap=0):
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask).astype(int), 0]))
    merged = []
    for s, e in zip(edges[::2], edges[1::2]):
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def smd_files(data_dir="data/TSB-AD-M"):
    return sorted(Path(data_dir).glob("*_SMD_*.csv"))


def load_series(path, fit_len=None):
    path = Path(path)
    train_len = int(path.name.split("_tr_")[1].split("_")[0])
    df = pd.read_csv(path).dropna()
    raw = df.iloc[:, :-1].values.astype(float)
    label = df["Label"].astype(int).values
    data = StandardScaler().fit(raw[:fit_len or train_len]).transform(raw)
    return raw, data, label, train_len


def sliding_window(data):
    return find_length_rank(data[:, 0:1], rank=1)


def evaluate(score, label, train_len, window):
    test_score = np.nan_to_num(np.asarray(score, dtype=float)[train_len:], nan=0.0)
    m = get_metrics(test_score, label[train_len:], slidingWindow=window)
    return m["VUS-PR"], m["Standard-F1"]
