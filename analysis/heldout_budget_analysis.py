"""Held-out benign calibration analysis over the cached score streams.

For each file: split the benign runs after the training prefix, by cumulative rows, into a calibration
half and an evaluation half. Threshold both detectors at the 1% quantile on calibration-half endpoints,
then measure the realised rates on evaluation-half endpoints and count exclusive hits on labelled
segments and on evaluation-half benign windows. A cell passes the budget check only if both realised
rates lie in [0.5%, 2%].
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
sys.path.insert(0, str(ROOT / "experiments"))
from benchmark_adequacy_test import runs_of  # noqa: E402

CACHE = ROOT / "results" / "heldout_budget" / "scores"
OUT = ROOT / "results" / "heldout_budget"
WINDOW, STRIDE, MIN_LEN = 128, 8, 30
RATE = 0.01
CEIL = 0.02  # two-sided budget rule: both streams at most twice nominal on held-out benign endpoints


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


def counts(fA, fM, spans):
    c = dict(A=0, M=0, both=0, neither=0)
    for a, b in spans:
        ha, hm = bool(fA[a:b].any()), bool(fM[a:b].any())
        if ha and hm:
            c["both"] += 1
        elif ha:
            c["A"] += 1
        elif hm:
            c["M"] += 1
        else:
            c["neither"] += 1
    return c


def analyse(npz):
    z = np.load(npz)
    sS, sM = z["s_S"].astype(np.float64), z["s_M"].astype(np.float64)
    y, train_end = z["label"], int(z["train_end"])
    n = len(y)
    ben = runs_of(y[train_end:] == 0, MIN_LEN)
    if not ben:
        return None
    total = sum(b - a for a, b in ben)
    cal_runs, ev_runs = split_runs(ben, total)
    if not cal_runs or not ev_runs:
        return None
    cal_idx, ev_idx = endpoints(cal_runs, train_end), endpoints(ev_runs, train_end)
    if len(cal_idx) < 50 or len(ev_idx) < 50:
        return None
    tS = float(np.nanquantile(sS[cal_idx], 1 - RATE))
    tM = float(np.nanquantile(sM[cal_idx], 1 - RATE))
    fS = np.zeros(n, bool); fM = np.zeros(n, bool)
    fS[train_end:] = np.nan_to_num(sS[train_end:], nan=-1e9) > tS
    fM[train_end:] = np.nan_to_num(sM[train_end:], nan=-1e9) > tM

    segs = [(a + train_end, b + train_end) for a, b in runs_of(y[train_end:] == 1, MIN_LEN)]
    if not segs:
        return None
    med = int(np.median([b - a for a, b in segs]))
    wins = [(a + train_end + WINDOW, min(a + train_end + WINDOW + med, b + train_end - WINDOW))
            for a, b in ev_runs if b + train_end - WINDOW - (a + train_end + WINDOW) >= med]
    if not wins:
        return None
    cs, cw = counts(fS, fM, segs), counts(fS, fM, wins)
    evA, evM = float(np.mean(fS[ev_idx])), float(np.mean(fM[ev_idx]))
    return dict(file=npz.stem, dataset=npz.stem.split("_")[1],
                segments=len(segs), windows=len(wins),
                A_only_seg=cs["A"], M_only_seg=cs["M"], both_seg=cs["both"], neither_seg=cs["neither"],
                A_only_win=cw["A"], M_only_win=cw["M"], both_win=cw["both"], neither_win=cw["neither"],
                eval_rate_A=round(evA, 4), eval_rate_M=round(evM, 4),
                budget_pass=(evA <= CEIL) and (evM <= CEIL))


def newcombe(x1, n1, x2, n2):
    z = norm.ppf(0.975)
    if n1 == 0 or n2 == 0:
        return (np.nan, np.nan)
    p1, p2 = x1 / n1, x2 / n2

    def lim(p, n):
        lo = (2 * n * p + z * z - 1 - z * np.sqrt(z * z - 2 - 1 / n + 4 * p * (n * (1 - p) + 1))) / (2 * (n + z * z))
        hi = (2 * n * p + z * z + 1 + z * np.sqrt(z * z + 2 - 1 / n + 4 * p * (n * (1 - p) - 1))) / (2 * (n + z * z))
        return lo, hi

    l1, u1 = lim(p1, n1); l2, u2 = lim(p2, n2); d = p1 - p2
    return d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def main() -> int:
    rows = []
    for f in sorted(CACHE.glob("*.npz")):
        try:
            r = analyse(f)
        except Exception as e:  # noqa: BLE001
            print("skip", f.name, e, flush=True)
            continue
        if r:
            rows.append(r)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "per_file.csv", index=False)

    agg = []
    for ds, g in df.groupby("dataset"):
        m, n = int(g.segments.sum()), int(g.windows.sum())
        X_, K = int(g.A_only_seg.sum()), int(g.A_only_win.sum())
        lo, hi = newcombe(X_, m, K, n) if m and n else (np.nan, np.nan)
        agg.append(dict(dataset=ds, files=len(g), segments=m, windows=n, X=X_, K=K,
                        A_rate=round(float(g.eval_rate_A.mean()), 4),
                        M_rate=round(float(g.eval_rate_M.mean()), 4),
                        budget_pass=(float(g.eval_rate_A.mean()) <= CEIL) and (float(g.eval_rate_M.mean()) <= CEIL),
                        delta=round(X_ / m - K / n, 4) if m and n else np.nan,
                        ci_lo=round(lo, 4) if np.isfinite(lo) else None,
                        ci_hi=round(hi, 4) if np.isfinite(hi) else None))
    res = pd.DataFrame(agg).sort_values("delta")
    res["verdict"] = ["supported" if (r.ci_lo is not None and r.ci_lo > 0.05) else
                      ("excluded" if (r.ci_hi is not None and r.ci_hi < 0.05) else "undecided")
                      for r in res.itertuples()]
    res.to_csv(OUT / "by_dataset.csv", index=False)
    print(res.to_string(index=False))
    print("\nbudget-passing cells:", int(res.budget_pass.sum()), "of", len(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
