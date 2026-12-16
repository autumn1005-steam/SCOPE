from pathlib import Path
from scipy.stats import binomtest
import numpy as np, pandas as pd

p = Path("results")
x = pd.read_csv(p / "cells.csv")
metrics = ["degree", "clustering", "spectral"]
methods = ["GraphRNN-S", "GDSS", "DiGress", "GruM", "Gnm", "ChungLu", "Switch"]
assert len(x) == 240
rows = []


def sign(d):
    w = int((d > 1e-7).sum())
    l = int((d < -1e-7).sum())
    return w, len(d) - w - l, l, binomtest(w, w + l).pvalue if w + l else 1.0


for method in methods:
    for met in metrics:
        allx = x.pivot(index=["dataset", "ratio", "seed"], columns="method", values=met)
        d = allx[method] - allx.Final
        b = d.groupby(level=0).mean()
        lo, hi = np.quantile(
            np.random.default_rng(314159).choice(b.values, (20000, 5)).mean(1), [0.025, 0.975]
        )
        rows.append([method, met, d.mean(), lo, hi, *sign(d), *sign(b)])
a = pd.DataFrame(
    rows,
    columns="method metric gap lo hi win tie loss p block_win block_tie block_loss block_p".split(),
).sort_values("p")
a["holm"] = np.minimum(1, np.maximum.accumulate(a.p * np.arange(21, 0, -1)))
a = a.sort_index()
a.to_csv(p / "tests.csv", index=False)
print(a.round(6).to_string(index=False))
x.groupby(["dataset", "ratio", "method"])[[*metrics, "connected"]].agg(["mean", "std"]).to_csv(
    p / "mean_sd.csv"
)
print(x.groupby("method").connected.sum())
print(x.groupby(["ratio", "method"])[[*metrics, "connected"]].mean().round(6))
