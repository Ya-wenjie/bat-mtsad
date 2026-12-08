"""Effect-size sweep for BENCH-MPS v2: how strong must the joint-dependence intervention be before a
structural statistic can see it?

The intervention flips the sign of k cross-correlations in the innovation covariance, keeping the
diagonal, and scales them to magnitude rho. This script builds small benchmarks at several (k, rho) and
reports the structural recall and the benign rate of the VAR-residual statistic, so the released version
can use a setting that is detectable but not trivial.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "bench_mps"))
import structural_statistics_suite as suite  # noqa: E402
from benchmark_adequacy_test import smooth_marginal, runs_of  # noqa: E402

WINDOW, STRIDE, RATE = 128, 8, 0.01
D = 20
N_STEPS = 6470
SEG = 100
GUARD = 2 * WINDOW + SEG


def build(rng, k, rho, n_seg=8):
    a = rng.uniform(0.30, 0.70, size=D)
    A = np.diag(a)
    Q = rng.normal(size=(D, D))
    Q = Q @ Q.T / D + np.eye(D) * 0.5
    d = np.sqrt(np.diag(Q))
    S0 = (1 - rho) * np.eye(D) + rho * Q / np.outer(d, d)
    S1 = S0.copy()
    cols = rng.choice(D, size=k, replace=False)
    for i in cols:
        for j in cols:
            if i != j:
                S1[i, j] = -abs(S0[i, j])
    w, V = np.linalg.eigh(S1)
    w = np.clip(w, 1e-3, None)
    S1 = V @ np.diag(w) @ V.T
    dg = np.sqrt(np.diag(S1))
    S1 = S1 / np.outer(dg, dg) * np.outer(np.sqrt(np.diag(S0)), np.sqrt(np.diag(S0)))

    L0, L1 = np.linalg.cholesky(S0), np.linalg.cholesky(S1)
    e = rng.normal(size=(N_STEPS, D)) @ L0.T
    X = np.zeros((N_STEPS, D))
    X[0] = e[0]
    for t in range(1, N_STEPS):
        X[t] = A @ X[t - 1] + e[t]
    fit_end = int(N_STEPS * 0.30)
    pos, segs = fit_end + 1000, []
    for s in range(n_seg):
        if pos + SEG >= N_STEPS - 50:
            break
        if s % 2 == 0:
            ee = rng.normal(size=(SEG, D)) @ L1.T
            x = X[pos - 1].copy()
            for t in range(SEG):
                x = A @ x + ee[t]
                X[pos + t] = x
            segs.append((pos, pos + SEG, "struct"))
        else:
            cols = rng.choice(D, size=3, replace=False)
            X[pos:pos + SEG, cols] += rng.uniform(2.0, 4.0) * X[:, cols].std(0)
            segs.append((pos, pos + SEG, "margin"))
        pos += SEG + GUARD
    label = np.zeros(N_STEPS, dtype=np.int8)
    for a, b, _ in segs:
        label[a:b] = 1
    return X, label, segs, fit_end


def evaluate(k, rho, series=12, seed=1):
    rng = np.random.default_rng(seed)
    tot = dict(struct=0, det=0, ben=0, bs=0)
    for _ in range(series):
        X, y, segs, fit_end = build(rng, k, rho)
        sS = suite.suite_scores(X, fit_end, WINDOW, STRIDE)["S4_varresid"]
        sM = smooth_marginal(X, fit_end)
        head = min(len(X), fit_end + 900)
        tS = float(np.nanquantile(sS[fit_end:head], 1 - RATE))
        tM = float(np.nanquantile(sM[fit_end:head], 1 - RATE))
        fS = np.zeros(len(X), bool); fM = np.zeros(len(X), bool)
        fS[fit_end:] = np.nan_to_num(sS[fit_end:], nan=-1e9) > tS
        fM[fit_end:] = np.nan_to_num(sM[fit_end:], nan=-1e9) > tM
        med = SEG
        for a, b, kind in segs:
            if kind == "struct":
                tot["struct"] += 1
                tot["det"] += int(fS[a:b].any() and not fM[a:b].any())
        for a, b in runs_of(y[fit_end:] == 0):
            a2, b2 = a + fit_end + WINDOW, b + fit_end - WINDOW
            if b2 - a2 >= med:
                w = (a2, min(a2 + med, b2))
                tot["ben"] += 1
                tot["bs"] += int(fS[w[0]:w[1]].any() and not fM[w[0]:w[1]].any())
    return tot


if __name__ == "__main__":
    print(" k  rho   struct_recall   null_rate")
    for k in (3, 5):
        for rho in (0.30, 0.50, 0.70, 0.90):
            t = evaluate(k, rho)
            sr = t["det"] / max(1, t["struct"])
            nr = t["bs"] / max(1, t["ben"])
            print(f"{k:2d}  {rho:.2f}   {sr:.3f} ({t['det']}/{t['struct']})   {nr:.3f} ({t['bs']}/{t['ben']})", flush=True)
