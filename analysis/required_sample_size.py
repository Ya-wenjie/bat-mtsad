"""Required segment count for a benchmark to detect delta_min with 80% power, per cell.

This is the *adequacy* quantity, kept separate from the effect-size verdict on the gain: a cell can
show no gain (the detector is not helped) while the benchmark is perfectly able to resolve a gain of
that size, and vice versa.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
DELTA_MIN = 0.05
ALPHA = 0.05
POWER = 0.8


def floor_at(m: int, p0: float, p1: float = DELTA_MIN, alpha: float = ALPHA, power: float = POWER):
    """Power of the one-sided binomial test at (m, p0) against the alternative p0 + delta_min."""
    if m <= 0 or not np.isfinite(p0) or p0 >= 1:
        return 0.0
    k = None
    for kk in range(m + 1):
        if binom.sf(kk - 1, m, p0) <= alpha:
            k = kk
            break
    if k is None:
        return 0.0
    return float(binom.sf(k - 1, m, p1))


def required_m(p0: float, delta: float = DELTA_MIN) -> int | None:
    if not np.isfinite(p0) or p0 + delta >= 1:
        return None
    for m in range(20, 20001):
        if floor_at(m, p0, p0 + delta) >= POWER:
            return m
    return None


cells = pd.read_csv(ROOT / "results" / "p10_effectsize" / "effectsize_cells.csv")
rows = []
for _, r in cells.iterrows():
    p0 = float(r.pi_hat) if np.isfinite(r.pi_hat) else np.nan
    if not np.isfinite(p0):
        continue
    need = required_m(p0)
    rows.append({"family": r.family, "dataset": r.dataset, "m": int(r.m), "pi_hat": round(p0, 3),
                 "required_m": need, "adequate_power": (need is not None and int(r.m) >= need)})
df = pd.DataFrame(rows)
out = ROOT / "results" / "p10_effectsize" / "required_m.csv"
df.to_csv(out, index=False)
print(df.to_string(index=False))
rep = df[df.m >= 30]
print("\nreportable cells with enough segments to detect delta_min at 80% power:",
      int(rep.adequate_power.sum()), "of", len(rep))
