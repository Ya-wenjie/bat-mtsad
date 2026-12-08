"""Majors 3, 4 and 6 of the referee report: effect-size decision rule, file-level clustering, net gain.

For every benchmark x detector cell the script computes

  p_hat   = X / m                      detector-exclusive rate on labelled segments
  pi_hat  = K / n                      detector-exclusive rate on benign windows
  Delta   = p_hat - pi_hat             structural gain
  CI      = Newcombe hybrid-score 95% interval for the difference of two independent proportions
  verdict = adequate       if the lower bound exceeds delta_min
            insufficient   if the upper bound is below delta_min
            inconclusive   if the interval straddles delta_min
  D_net   = E[D | segment] - E[D | benign],  D = 1{A hits} - 1{M hits}
  McNemar = exact binomial test on the discordant pairs (b = S_only, c = M_only)

The file-level cluster bootstrap resamples files with replacement within a dataset, so it measures how
much of the apparent precision comes from treating segments from the same file as independent. It is
available for the families whose per-file counts were saved (VAR-residual and GDN); for the others we
fall back to the i.i.d. interval and say so.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
OUT = ROOT / "results" / "p10_effectsize"
DELTA_MIN = 0.05

SOURCES = {
    "VAR-res": (ROOT / "results" / "p10_bat" / "bat_s4.csv",
                ROOT / "results" / "p10_bat" / "per_file_s4.csv"),
    "Cond-res": (ROOT / "results" / "p10_bat" / "bat_cond.csv",
                 ROOT / "results" / "p10_bat" / "per_file_cond.csv"),
    "GDN": (ROOT / "results" / "p10_bat_gdn" / "bat_gdn.csv",
            ROOT / "results" / "p10_bat_gdn" / "per_file.csv"),
    "CATCH": (ROOT / "results" / "p10_e2" / "bat_catch.csv", None),
    "GDformer": (ROOT / "results" / "p10_e2c" / "bat_gdformer.csv", None),
}


def newcombe(x1, n1, x2, n2, level=0.95):
    """Newcombe hybrid score interval for p1 - p2 (independent binomials)."""
    z = norm.ppf(1 - (1 - level) / 2)
    if n1 == 0 or n2 == 0:
        return (np.nan, np.nan)
    p1, p2 = x1 / n1, x2 / n2
    l1 = (2 * n1 * p1 + z * z - 1 - z * np.sqrt(z * z - 2 - 1 / n1 + 4 * p1 * (n1 * (1 - p1) + 1))) / (2 * (n1 + z * z))
    u1 = (2 * n1 * p1 + z * z + 1 + z * np.sqrt(z * z + 2 - 1 / n1 + 4 * p1 * (n1 * (1 - p1) - 1))) / (2 * (n1 + z * z))
    l2 = (2 * n2 * p2 + z * z - 1 - z * np.sqrt(z * z - 2 - 1 / n2 + 4 * p2 * (n2 * (1 - p2) + 1))) / (2 * (n2 + z * z))
    u2 = (2 * n2 * p2 + z * z + 1 + z * np.sqrt(z * z + 2 - 1 / n2 + 4 * p2 * (n2 * (1 - p2) - 1))) / (2 * (n2 + z * z))
    d = p1 - p2
    lo = d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (max(-1.0, lo), min(1.0, hi))


def verdict_from_ci(lo, hi, dmin=DELTA_MIN):
    if not np.isfinite(lo):
        return "INCONCLUSIVE"
    if lo > dmin:
        return "ADEQUATE"
    if hi < dmin:
        return "INSUFFICIENT"
    return "INCONCLUSIVE"


def cluster_bootstrap(df, clusters="file", reps=4000, seed=0):
    """Resample files with replacement; return (lo, hi) for Delta = p - pi."""
    rng = np.random.default_rng(seed)
    files = df[clusters].unique()
    if len(files) < 2:
        return (np.nan, np.nan)
    seg = "n_segments" if "n_segments" in df.columns else "segments"
    ben = "n_benign_runs" if "n_benign_runs" in df.columns else "benign_runs"
    cols = ["seg_S_only", seg, "ben_S_only", ben]
    arr = df.groupby(clusters)[cols].sum()
    arr = arr.reindex(files).to_numpy().astype(float)
    out = []
    for _ in range(reps):
        idx = rng.integers(0, len(files), len(files))
        s = arr[idx].sum(0)
        m, n, k, nb = s[1], s[3], s[2], s[3]
        if s[1] <= 0 or s[3] <= 0:
            continue
        out.append(s[0] / s[1] - s[2] / s[3])
    if not out:
        return (np.nan, np.nan)
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


rows = []
for family, (bat_path, per_path) in SOURCES.items():
    if not bat_path.exists():
        continue
    bat = pd.read_csv(bat_path)
    per = pd.read_csv(per_path) if per_path and per_path.exists() else None
    for _, r in bat.iterrows():
        m, x = int(r.segments), int(r.S_only)
        nb = int(r.benign_runs) if "benign_runs" in r and pd.notna(r.benign_runs) else np.nan
        k = int(r.ben_s_only) if "ben_s_only" in r and pd.notna(r.ben_s_only) else (
            int(round(float(r.null_rate) * nb)) if pd.notna(r.get("null_rate", np.nan)) and pd.notna(nb) else np.nan)
        if m == 0 or not np.isfinite(nb):
            continue
        p_hat = x / m
        pi_hat = k / nb if nb else np.nan
        lo, hi = newcombe(x, m, k, nb)
        delta = p_hat - pi_hat
        s_only, m_only = int(r.S_only), int(r.M_only)
        b, c = s_only, m_only
        mcn = float(binom.sf(min(b, c) - 1, b + c, 0.5) * 2) if (b + c) > 0 else 1.0
        ben_s = k
        ben_m = int(r.ben_M_only) if "ben_M_only" in r and pd.notna(r.ben_M_only) else np.nan
        d_net = (delta if np.isfinite(ben_m) else np.nan) if False else np.nan
        if np.isfinite(ben_m):
            d_net = (s_only - m_only) / m - (ben_s - ben_m) / nb
        blo = bhi = np.nan
        if per is not None and "dataset" in per:
            sub = per[per.dataset == r.dataset]
            if len(sub) >= 2:
                blo, bhi = cluster_bootstrap(sub)
        rows.append({
            "family": family, "dataset": r.dataset, "m": m, "X": x, "n": nb, "K": k,
            "p_hat": round(p_hat, 3), "pi_hat": round(pi_hat, 3), "delta": round(delta, 3),
            "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
            "verdict_es": verdict_from_ci(lo, hi),
            "ci_lo_cluster": round(blo, 3) if np.isfinite(blo) else None,
            "ci_hi_cluster": round(bhi, 3) if np.isfinite(bhi) else None,
            "S_only": s_only, "M_only": m_only, "both": int(r.both), "neither": int(r.neither),
            "mcnemar_p": mcn, "d_net": round(d_net, 3) if np.isfinite(d_net) else None,
            "reportable": m >= 30,
        })

df = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "effectsize_cells.csv", index=False)
rep = df[df.reportable]
print(df.sort_values("delta").to_string(index=False))
print("\nreportable cells:", len(rep))
print("effect-size verdicts (reportable):", rep.verdict_es.value_counts().to_dict())
print("McNemar p < 0.05 among reportable:", int((rep.mcnemar_p < 0.05).sum()))
for dmin in (0.02, 0.05, 0.10):
    v = [verdict_from_ci(a, b, dmin) for a, b in zip(df.ci_lo, df.ci_hi)]
    r = pd.Series(v)[df.reportable.to_numpy()]
    print(f"delta_min={dmin}: reportable verdicts {r.value_counts().to_dict()}")
