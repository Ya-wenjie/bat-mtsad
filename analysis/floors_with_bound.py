"""Floors with the confidence-bounded null (consistency with the inference actually used)."""
import pathlib
import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
cells = pd.read_csv(ROOT / "results" / "p10_inference" / "cells.csv")
var = cells[cells.family == "VAR-res"].copy()


def floor(m, p0, power=0.8, alpha=0.05):
    if m <= 0 or not np.isfinite(p0) or p0 >= 1:
        return np.nan
    k = None
    for kk in range(m + 1):
        if binom.sf(kk - 1, m, p0) <= alpha:
            k = kk
            break
    if k is None:
        return 0.0
    for p1 in np.arange(0.005, 1.0, 0.005):
        if binom.sf(k - 1, m, p1) >= power:
            return float(p1)
    return np.nan


rows = []
for _, r in var.iterrows():
    if r.m < 1:
        continue
    rows.append({
        "benchmark": r.dataset, "segments": int(r.m),
        "null_point": round(r["null"], 3), "p0_ucb": round(r.p0, 3),
        "floor_point": round(floor(int(r.m), r["null"]), 3),
        "floor_ucb": round(floor(int(r.m), r.p0), 3),
    })
df = pd.DataFrame(rows).sort_values("floor_ucb")
print(df.to_string(index=False))
out = ROOT / "results" / "p10_inference" / "floors_with_bound.csv"
df.to_csv(out, index=False)
print("wrote", out)
