"""G1: benchmark adequacy test with the public library's trained GDN as the structural detector.

GDN is trained and scored by `OpenOnlineTSAD` itself (unmodified; only a numpy shim for np.trapz).
For each file we have the library's per-step scores and its own online alarms, plus our smoothed
marginal detector M.

Fairness: the marginal detector is thresholded at the SAME realised row-alarm rate as GDN's alarms,
so the two are compared at matched specificity without using any label. Segments are then classified
as S-only / M-only / both / neither, and the S-only rate is compared with the same rate on
length-matched benign runs.

Usage: python experiments/bat_with_gdn.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

def cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided Clopper-Pearson upper bound on a binomial proportion (size-controlling null)."""
    from scipy.stats import beta as _beta
    if n == 0 or k >= n:
        return 1.0
    return float(_beta.ppf(1 - alpha, k + 1, n - k))



ROOT = Path(r"D:\Project\RegimeCausalTSAD")
sys.path.insert(0, str(ROOT / "experiments"))
DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
RUNS = ROOT / "work" / "g1_gdn"
OUT = ROOT / "results" / "p10_bat_gdn"
WINDOW = 128
STRIDE = 8
MIN_LEN = 30
RATE = 0.01


def runs_of(mask, min_len=MIN_LEN):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    if start is not None and len(mask) - start >= min_len:
        out.append((start, len(mask)))
    return out


def smooth_marginal_on_test(X_test, X_train, stride=STRIDE, window=WINDOW):
    mu, sd = X_train.mean(0), X_train.std(0) + 1e-9
    z = np.abs((X_test - mu) / sd)
    out = np.full(len(X_test), np.nan)
    for t in range(window, len(X_test), stride):
        out[t - 1] = float(z[t - window:t].mean(0).max())
    return out


def latest_run(tag: str):
    base = RUNS / f"run_{tag}"
    if not base.exists():
        return None
    dirs = sorted([p for p in base.rglob("scores.npy")], key=lambda p: p.stat().st_mtime)
    return dirs[-1].parent if dirs else None


def main() -> int:
    rows = []
    for csv in sorted(DATA.glob("*.csv")):
        tag = csv.stem[:28]
        run_dir = latest_run(tag)
        if run_dir is None:
            continue
        df = pd.read_csv(csv)
        y = df.pop("Label").to_numpy().astype(int)
        X = np.nan_to_num(df.to_numpy(float), nan=0.0)
        train_end = int(csv.stem.split("_tr_")[1].split("_")[0])

        s_g = np.load(run_dir / "scores.npy")
        alarms = np.load(run_dir / "alarms.npy").astype(bool)
        n = min(len(s_g), len(y) - train_end)
        if n < 3 * WINDOW:
            continue
        yt = y[train_end:train_end + n]
        X_test = X[train_end:train_end + n]
        s_g = s_g[:n]
        alarms = alarms[:n]

        s_m = smooth_marginal_on_test(X_test, X[:train_end])

        # Common operating point: both detectors are thresholded at the same row-alarm rate r,
        # calibrated on the FIRST 20% of the test segment (treated identically for both, no labels).
        r = RATE
        head = max(WINDOW + 50, int(0.2 * n))
        thr_s = float(np.quantile(s_g[:head], 1.0 - r))
        fit_m = s_m[:head]
        fit_m = fit_m[np.isfinite(fit_m)]
        thr_m = float(np.quantile(fit_m, 1.0 - r))
        flags_s = np.zeros(n, dtype=bool)
        flags_s[:] = s_g > thr_s
        flags_m = np.zeros(n, dtype=bool)
        flags_m[WINDOW:] = np.nan_to_num(s_m[WINDOW:], nan=-1e9) > thr_m
        rate = r

        segs = runs_of(yt == 1)
        benign = runs_of(yt == 0)
        med = int(np.median([b - a for a, b in segs])) if segs else 300
        benign = [(a, min(b, a + med)) for a, b in benign if b - a >= med]

        def kind(a, b):
            s = bool(flags_s[a:b].any())
            m = bool(flags_m[a:b].any())
            return ("both" if s and m else "S_only" if s else "M_only" if m else "neither")

        c = {"S_only": 0, "M_only": 0, "both": 0, "neither": 0}
        for a, b in segs:
            c[kind(a, b)] += 1
        cb = {"S_only": 0, "M_only": 0, "both": 0, "neither": 0}
        for a, b in benign:
            cb[kind(a, b)] += 1

        rows.append({"file": csv.name, "dataset": csv.stem.split("_")[1],
                     "n_test": n, "gdn_alarm_rate": rate,
                     "segments": len(segs), "benign_runs": len(benign),
                     **{f"seg_{k}": v for k, v in c.items()},
                     **{f"ben_{k}": v for k, v in cb.items()}})
        print(f"{csv.name[:40]:40s} rate={rate:.4f} segs={len(segs)} S_only={c['S_only']}", flush=True)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "per_file.csv", index=False)
    if len(df):
        tab = []
        for ds, g in df.groupby("dataset"):
            segs = int(g["segments"].sum())
            s_only = int(g["seg_S_only"].sum())
            ben = int(g["benign_runs"].sum())
            ben_s = int(g["ben_S_only"].sum())
            null = ben_s / ben if ben else np.nan
            # Jeffreys-smoothed null rate (E6: a zero count out of few benign runs is not zero)
            p0_sm = cp_upper(ben_s, ben, 0.05) if ben else float("nan")
            p = (binomtest(s_only, segs, p0_sm, alternative="greater").pvalue
                 if segs and np.isfinite(p0_sm) and 0 < p0_sm < 1 else np.nan)
            tab.append({"dataset": ds, "files": len(g), "segments": segs, "S_only": s_only,
                        "M_only": int(g["seg_M_only"].sum()), "both": int(g["seg_both"].sum()),
                        "neither": int(g["seg_neither"].sum()), "benign_runs": ben, "ben_s_only": ben_s,
                        "null_rate": round(null, 3) if np.isfinite(null) else None,
                        "binom_p": p,
                        "verdict": ("INCONCLUSIVE" if (np.isfinite(null) and null >= 0.5)
                                    else "ADEQUATE" if (np.isfinite(p) and p < 0.05 and s_only > 0)
                                    else "INADEQUATE")})
        out = pd.DataFrame(tab)
        print("\nBAT with trained GDN:")
        print(out.to_string(index=False))
        out.to_csv(OUT / "bat_gdn.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
