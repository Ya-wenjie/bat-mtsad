"""P0-4: pooled alarm numerators and denominators for both streams under the held-out calibration.

For each reportable comparison: total evaluation-half endpoints, the number of A alarms and M alarms on
those endpoints, and the difference of the two realised rates.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
sys.path.insert(0, str(ROOT / "experiments"))
from benchmark_adequacy_test import runs_of  # noqa: E402

CACHE = ROOT / "results" / "heldout_budget" / "scores"
WINDOW, STRIDE, MIN_LEN = 128, 8, 30
RATE = 0.01


def split_runs(runs, total):
    half, cal, ev, acc = total / 2.0, [], [], 0.0
    for a, b in runs:
        L = b - a
        if acc + L <= half:
            cal.append((a, b))
        elif acc >= half:
            ev.append((a, b))
        else:
            cut = int(round(half - acc))
            if cut >= MIN_LEN:
                cal.append((a, a + cut))
            if L - cut >= MIN_LEN:
                ev.append((a + cut, b))
        acc += L
    return cal, ev


def endpoints(runs, train_end):
    idx = [np.arange(a + train_end + WINDOW, b + train_end - WINDOW, STRIDE)
           for a, b in runs if b + train_end - WINDOW > a + train_end + WINDOW]
    return np.concatenate(idx) if idx else np.array([], dtype=int)


rows = []
for f in sorted(CACHE.glob("*.npz")):
    z = np.load(f)
    sS, sM = z["s_S"].astype(np.float64), z["s_M"].astype(np.float64)
    y, train_end = z["label"], int(z["train_end"])
    ben = runs_of(y[train_end:] == 0, MIN_LEN)
    if not ben:
        continue
    total = sum(b - a for a, b in ben)
    cal_runs, ev_runs = split_runs(ben, total)
    if not cal_runs or not ev_runs:
        continue
    cal_idx, ev_idx = endpoints(cal_runs, train_end), endpoints(ev_runs, train_end)
    if len(cal_idx) < 50 or len(ev_idx) < 50:
        continue
    tS = float(np.nanquantile(sS[cal_idx], 1 - RATE))
    tM = float(np.nanquantile(sM[cal_idx], 1 - RATE))
    aS = int(np.sum(np.nan_to_num(sS[ev_idx], nan=-1e9) > tS))
    aM = int(np.sum(np.nan_to_num(sM[ev_idx], nan=-1e9) > tM))
    rows.append(dict(dataset=f.stem.split("_")[1], file=f.stem,
                     eval_endpoints=len(ev_idx), A_alarms=aS, M_alarms=aM))

df = pd.DataFrame(rows)
agg = df.groupby("dataset")[["eval_endpoints", "A_alarms", "M_alarms"]].sum()
agg["A_rate"] = (agg.A_alarms / agg.eval_endpoints).round(4)
agg["M_rate"] = (agg.M_alarms / agg.eval_endpoints).round(4)
agg["rate_diff"] = (agg.A_rate - agg.M_rate).round(4)
agg = agg.reset_index()
agg.to_csv(ROOT / "results" / "heldout_budget" / "pooled_rates.csv", index=False)
print(agg.to_string(index=False))
