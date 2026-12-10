"""File-level bootstrap on the recalibrated per-event records (P0-2 of the consistency gate).

For each reportable recalibrated comparison:
  - resample the files that contribute labelled segments and benign windows with replacement;
  - recompute Delta = X/m - K/n from the resampled files;
  - the 2.5/97.5 percentiles give the primary interval;
  - a degenerate interval (all draws identical, which happens when both streams have zero events)
    falls back to the Newcombe interval and is flagged, because a point mass carries no information;
  - the Newcombe interval on the pooled counts is otherwise reported as an independent-sample reference;
  - the verdict uses the reported interval at delta_min = 0.05;
  - planning power is recomputed from the pooled planning null rate.

Reliability rule: fewer than 10 independent files, or a degenerate interval -> provisional.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import beta, norm

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
PER = ROOT / "results" / "heldout_budget" / "per_file.csv"
OUT = ROOT / "results" / "heldout_budget"
DELTA_MIN, ALPHA, POWER = 0.05, 0.05, 0.8
RNG = np.random.default_rng(20261210)
REPS = 4000


def newcombe(x1, n1, x2, n2):
    z = norm.ppf(0.975)
    if n1 == 0 or n2 == 0:
        return (np.nan, np.nan)
    p1, p2 = x1 / n1, x2 / n2

    def lim(p, n):
        lo = (2 * n * p + z * z - 1 - z * np.sqrt(z * z - 2 - 1 / n + 4 * p * (n * (1 - p) + 1))) / (2 * (n + z * z))
        hi = (2 * n * p + z * z + 1 + z * np.sqrt(z * z + 2 - 1 / n + 4 * p * (n * (1 - p) - 1))) / (2 * (n + z * z))
        return lo, hi

    l1, u1 = lim(p1, n1)
    l2, u2 = lim(p2, n2)
    d = p1 - p2
    return d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def pi_plan(K, n, conf=0.95):
    if n == 0:
        return np.nan
    if K >= n:
        return 1.0
    return float(beta.ppf(conf, K + 1, n - K))


def power_max(pi, n, delta=DELTA_MIN, alpha=ALPHA):
    if n <= 0 or not np.isfinite(pi) or pi >= 1:
        return np.nan
    se = np.sqrt(max(pi * (1 - pi), 1e-12) / n)
    return float(norm.cdf(delta / se - norm.ppf(1 - alpha)))


def m_star(pi, n, delta=DELTA_MIN, alpha=ALPHA, power=POWER):
    if n <= 0 or not np.isfinite(pi):
        return None
    if power_max(pi, n, delta, alpha) < power:
        return None
    p = pi + delta
    za, zb = norm.ppf(1 - alpha), norm.ppf(power)
    for mm in range(20, 200001):
        se0 = np.sqrt(pi * (1 - pi) * (1 / mm + 1 / n))
        se1 = np.sqrt(p * (1 - p) / mm + pi * (1 - pi) / n)
        if (delta - za * se0) / se1 >= zb:
            return mm
    return None


def fisher_p(X, m, K, n):
    if m == 0 or n == 0:
        return np.nan
    from scipy.stats import fisher_exact
    return float(fisher_exact([[X, m - X], [K, n - K]], alternative="greater")[1])


df = pd.read_csv(PER)
rows = []
for ds, g in df.groupby("dataset"):
    if g.segments.sum() < 30:
        continue
    files = sorted(set(g.file))
    G = len(files)
    agg = g.groupby("file")[["segments", "A_only_seg", "windows", "A_only_win"]].sum()
    agg = agg.reindex(files).to_numpy(float)
    m, n = int(g.segments.sum()), int(g.windows.sum())
    X, K = int(g.A_only_seg.sum()), int(g.A_only_win.sum())
    delta = X / m - K / n

    draws = []
    if G >= 2:
        for _ in range(REPS):
            idx = RNG.integers(0, G, G)
            s = agg[idx].sum(0)
            if s[0] > 0 and s[2] > 0:
                draws.append(s[1] / s[0] - s[3] / s[2])
    nlo, nhi = newcombe(X, m, K, n)
    degenerate = (len(draws) == 0) or (len(set(np.round(draws, 12))) == 1)
    if degenerate:
        flo, fhi = nlo, nhi
        interval_type = "newcombe (degenerate)"
    else:
        flo, fhi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
        interval_type = "file"

    q = pi_plan(K, n)
    verdict = ("supported" if np.isfinite(flo) and flo > DELTA_MIN else
               "excluded" if np.isfinite(fhi) and fhi < DELTA_MIN else "undecided")
    provisional = (G < 10) or degenerate
    rows.append(dict(dataset=ds, files=G, m=m, n=n, X=X, K=K, delta=round(delta, 4),
                     ci_lo=round(flo, 4), ci_hi=round(fhi, 4),
                     interval_type=interval_type,
                     nc_lo=round(nlo, 4), nc_hi=round(nhi, 4),
                     verdict=verdict, provisional=provisional,
                     p_fisher=round(fisher_p(X, m, K, n), 4),
                     pi_plan=round(q, 4) if np.isfinite(q) else None,
                     m_star=m_star(q, n)))

res = pd.DataFrame(rows).sort_values("delta")
res.to_csv(OUT / "file_bootstrap.csv", index=False)
print(res[["dataset", "files", "m", "n", "X", "K", "delta", "ci_lo", "ci_hi", "interval_type",
           "verdict", "provisional", "m_star"]].to_string(index=False))
