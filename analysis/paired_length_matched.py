"""Major 5 of the referee report: per-segment length-matched benign windows.

The audit matches every segment to a benign window of the *median* segment length. Segments differ in
length, and the probability that a rolling alarm falls inside a window grows with the window length, so
the null rate estimated at the median is not the right comparator for a long or a short segment. This
script builds the comparator the referee asked for: every labelled segment is paired with a benign
stretch of the *same* length, placed with the guard band, and the paired indicator

    d_j = 1{A hits S_j, M misses it} - 1{A hits W_j, M misses it}

is computed for each pair. The structural gain is mean(d_j), with a bootstrap interval over pairs;
because the two members of a pair are matched on length and position within the same file, the paired
design removes the length effect by construction.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
sys.path.insert(0, str(ROOT / "experiments"))
import structural_statistics_suite as suite  # noqa: E402
from benchmark_adequacy_test import smooth_marginal, runs_of, classify  # noqa: E402

DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
OUT = ROOT / "results" / "p10_lengthmatch"
WINDOW = 128
STRIDE = 8
RATE = 0.01
DELTA_MIN = 0.05


def analyse(path: Path):
    df = pd.read_csv(path)
    y = df.pop("Label").to_numpy().astype(int)
    X = np.nan_to_num(df.to_numpy(np.float64), nan=0.0)
    train_end = int(path.stem.split("_tr_")[1].split("_")[0])
    if train_end < 3 * WINDOW or train_end >= len(X) - WINDOW:
        return None
    s_S = suite.suite_scores(X, train_end, WINDOW, STRIDE)["S4_varresid"]
    s_M = smooth_marginal(X, train_end)
    fit = np.arange(WINDOW, train_end)
    tS = float(np.nanquantile(s_S[fit], 1 - RATE))
    tM = float(np.nanquantile(s_M[fit], 1 - RATE))
    fS = np.zeros(len(X), dtype=bool)
    fM = np.zeros(len(X), dtype=bool)
    fS[train_end:] = np.nan_to_num(s_S[train_end:], nan=-1e9) > tS
    fM[train_end:] = np.nan_to_num(s_M[train_end:], nan=-1e9) > tM

    segs = [(a + train_end, b + train_end) for a, b in runs_of(y[train_end:] == 1)]
    benign_runs = [(a + train_end + WINDOW, b + train_end - WINDOW) for a, b in runs_of(y[train_end:] == 0)]
    pairs = []
    for a, b in segs:
        L = b - a
        cands = [(u, min(u + L, v)) for u, v in benign_runs if v - u >= L]
        if not cands:
            continue
        # nearest benign window of the same length, to keep the local regime comparable
        u, v = min(cands, key=lambda t: abs(t[0] - a))
        seg_hit = (fS[a:b].any() and not fM[a:b].any())
        ben_hit = (fS[u:v].any() and not fM[u:v].any())
        pairs.append((int(seg_hit), int(ben_hit), L))
    if not pairs:
        return None
    arr = np.array(pairs, dtype=float)
    return {"file": path.name, "dataset": path.stem.split("_")[1],
            "pairs": len(arr), "seg_only": int(arr[:, 0].sum()), "ben_only": int(arr[:, 1].sum()),
            "d": float((arr[:, 0] - arr[:, 1]).mean()),
            "len_mean": float(arr[:, 2].mean())}


def boot(d, reps=4000, seed=0):
    rng = np.random.default_rng(seed)
    if len(d) < 2:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(d), (reps, len(d)))
    means = d[idx].mean(1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def main() -> int:
    rows = []
    for path in sorted(DATA.glob("*.csv")):
        try:
            r = analyse(path)
        except Exception as e:  # noqa: BLE001
            print("skip", path.name, e, flush=True)
            continue
        if r:
            rows.append(r)
            print(f"{r['file'][:40]:40s} pairs={r['pairs']:4d} seg={r['seg_only']:3d} ben={r['ben_only']:3d} d={r['d']:+.3f}", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "per_file.csv", index=False)

    out = []
    for ds, g in df.groupby("dataset"):
        d = g["d"].to_numpy()
        lo, hi = boot(d)
        out.append({"dataset": ds, "pairs": int(g.pairs.sum()),
                    "seg_only": int(g.seg_only.sum()), "ben_only": int(g.ben_only.sum()),
                    "delta": round(float(d.mean()), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                    "verdict": ("ADEQUATE" if lo > DELTA_MIN else
                                "INSUFFICIENT" if hi < DELTA_MIN else "INCONCLUSIVE")})
    res = pd.DataFrame(out).sort_values("delta")
    res.to_csv(OUT / "by_dataset.csv", index=False)
    print("\n" + res.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
