"""Verification of BENCH-MPS v2 and a BAT-style evaluation of its structural segments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
import sys
sys.path.insert(0, str(ROOT / "experiments"))
import structural_statistics_suite as suite  # noqa: E402
from benchmark_adequacy_test import smooth_marginal, classify, runs_of  # noqa: E402

DATA = ROOT / "data" / "bench_mps_v2"
WINDOW, STRIDE, RATE = 128, 8, 0.01


def evaluate(detector="s4"):
    tot = dict(struct=0, struct_det=0, margin=0, margin_det=0, ben=0, ben_s=0)
    checks = []
    for f in sorted((DATA / "series").glob("*.npz")):
        z = np.load(f)
        X, y, segs, fit_end = z["X"].astype(np.float64), z["label"].astype(int), z["segments"], int(z["fit_end"])
        s_S = suite.suite_scores(X, fit_end, WINDOW, STRIDE)["S4_varresid"]
        s_M = smooth_marginal(X, fit_end)
        head = min(len(X), fit_end + 900)
        tS = float(np.nanquantile(s_S[fit_end:head], 1 - RATE))
        tM = float(np.nanquantile(s_M[fit_end:head], 1 - RATE))
        fS = np.zeros(len(X), dtype=bool); fM = np.zeros(len(X), dtype=bool)
        fS[fit_end:] = np.nan_to_num(s_S[fit_end:], nan=-1e9) > tS
        fM[fit_end:] = np.nan_to_num(s_M[fit_end:], nan=-1e9) > tM
        med = int(np.median(segs["end"] - segs["start"]))
        for s in segs:
            a, b = int(s["start"]), int(s["end"])
            hit = fS[a:b].any() and not fM[a:b].any()
            if s["kind"] == "struct":
                tot["struct"] += 1; tot["struct_det"] += int(hit)
            else:
                tot["margin"] += 1; tot["margin_det"] += int(hit)
        for a, b in runs_of(y[fit_end:] == 0):
            a2, b2 = a + fit_end + WINDOW, b + fit_end - WINDOW
            if b2 - a2 >= med:
                w = (a2, min(a2 + med, b2))
                tot["ben"] += 1
                tot["ben_s"] += int(fS[w[0]:w[1]].any() and not fM[w[0]:w[1]].any())
        # construction check on the first series only
        if not checks:
            idx = [i for i, s in enumerate(segs) if s["kind"] == "struct"][:3]
            for i in idx:
                a, b = int(segs["start"][i]), int(segs["end"][i])
                ben = np.concatenate([X[fit_end:fit_end + 500]])
                d_mean = np.abs(X[a:b].mean(0) - ben.mean(0)).max()
                d_var = np.abs(X[a:b].var(0) / (ben.var(0) + 1e-9) - 1).max()
                c_seg = np.corrcoef(X[a:b].T); c_ben = np.corrcoef(ben.T)
                d_corr = np.linalg.norm(c_seg - c_ben, "fro")
                checks.append({"mean_shift": float(d_mean), "var_ratio_dev": float(d_var),
                               "corr_change": float(d_corr)})
    return tot, checks


if __name__ == "__main__":
    tot, checks = evaluate()
    print(json.dumps(tot, indent=2))
    n, k = tot["ben"], tot["ben_s"]
    p0 = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    tail = float(binom.sf(tot["struct_det"] - 1, tot["struct"], p0))
    print(f"structural recall {tot['struct_det']}/{tot['struct']}, "
          f"null {k}/{n}, pi_U {p0:.3f}, p {tail:.3g}")
    print("construction check (first series):", json.dumps(checks, indent=2))
