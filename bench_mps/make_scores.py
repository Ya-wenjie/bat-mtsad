"""Produce the pre-computed structural scores shipped with BENCH-MPS v1.

Two label-free structural detectors, both fitted per series on the training prefix only:
  s4    VAR(1)-residual coupling deviation (the statistic used throughout the paper)
  cond  conditional-residual dependency model (each variable regressed on all others)

Scores are stored as float16 to keep the package small; the verification thresholds are quantiles, so
float16 does not change a verdict.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
sys.path.insert(0, str(ROOT / "experiments"))
import structural_statistics_suite as suite  # noqa: E402
from benchmark_adequacy_test import conditional_residual  # noqa: E402

DATA = ROOT / "data" / "bench_mps_v1"
WINDOW = 128
STRIDE = 8

files = sorted((DATA / "series").glob("*.npz"))
print(f"{len(files)} series")
for det in ("s4", "cond"):
    (DATA / "scores" / det).mkdir(parents=True, exist_ok=True)

for i, f in enumerate(files):
    out4 = DATA / "scores" / "s4" / f"{f.stem}.npy"
    outc = DATA / "scores" / "cond" / f"{f.stem}.npy"
    if out4.exists() and outc.exists():
        continue
    z = np.load(f)
    X = z["X"].astype(np.float64)
    fit_end = int(z["fit_end"])
    if not out4.exists():
        s4 = suite.suite_scores(X, fit_end, WINDOW, STRIDE)["S4_varresid"]
        np.save(out4, np.nan_to_num(s4, nan=0.0).astype(np.float16))
    if not outc.exists():
        c = conditional_residual(X, fit_end, WINDOW, STRIDE)
        np.save(outc, np.nan_to_num(c, nan=0.0).astype(np.float16))
    if (i + 1) % 20 == 0:
        print(f"{i+1}/{len(files)}", flush=True)

print("done")
