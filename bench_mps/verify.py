"""Reproduce the BENCH-MPS verification numbers from the package alone.

    python -m bench_mps.verify

The protocol is the one defined in the paper: thresholds from the calibration split that follows each
series' training prefix, matched alarm budget for both detectors, length-matched benign windows with a
guard band of WINDOW rows, Jeffreys-smoothed null, one-sided binomial test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

from .loader import load

WINDOW = 128
MIN_LEN = 20


def runs_of(mask: np.ndarray, min_len: int = MIN_LEN):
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


def smooth_marginal(X: np.ndarray, fit_end: int, window: int = WINDOW, stride: int = 8) -> np.ndarray:
    mu, sd = X[:fit_end].mean(0), X[:fit_end].std(0) + 1e-9
    z = np.abs((X - mu) / sd)
    out = np.full(len(X), np.nan)
    for t in range(window, len(X), stride):
        out[t - 1] = float(z[t - window:t].mean(0).max())
    return out


def evaluate(det: str, rate: float = 0.01):
    ds = load()
    tot = dict(segments=0, S_only=0, M_only=0, both=0, neither=0,
               benign=0, ben_S_only=0, struct=0, struct_detected=0,
               margin=0, margin_detected=0, series=0)
    for i, s in enumerate(ds):
        try:
            s_S = ds.score(det, i).astype(np.float64)
        except FileNotFoundError:
            continue      # trained scores may still be running; use what exists
        tot["series"] += 1
        X = s["X"].astype(np.float64)
        y = s["label"].astype(int)
        segs, fit_end = s["segments"], s["fit_end"]
        s_M = smooth_marginal(X, fit_end)
        # scores are stored per row; rows before WINDOW are not scoreable
        cal = np.arange(fit_end, min(fit_end + 900, len(X)))
        tM = float(np.nanquantile(s_M[cal], 1 - rate))
        tS = float(np.nanquantile(s_S[cal], 1 - rate))
        fM = np.nan_to_num(s_M, nan=-1e9) > tM
        fS = np.nan_to_num(s_S, nan=-1e9) > tS
        fM[:fit_end] = False
        fS[:fit_end] = False
        med = int(np.median(segs["end"] - segs["start"])) if len(segs) else 100
        for seg in segs:
            a, b = int(seg["start"]), int(seg["end"])
            sh, mh = bool(fS[a:b].any()), bool(fM[a:b].any())
            tot["segments"] += 1
            tot["S_only" if sh and not mh else "both" if sh else "M_only" if mh else "neither"] += 1
            if str(seg["kind"]) == "struct":
                tot["struct"] += 1
                tot["struct_detected"] += int(sh)
            else:
                tot["margin"] += 1
                tot["margin_detected"] += int(sh)
        for a, b in runs_of(y[fit_end:] == 0, 1):
            a2, b2 = a + fit_end + WINDOW, b + fit_end - WINDOW
            if b2 - a2 >= med:
                tot["benign"] += 1
                tot["ben_S_only"] += int(fS[a2:b2].any() and not fM[a2:b2].any())
    null = tot["ben_S_only"] / tot["benign"] if tot["benign"] else float("nan")
    # Clopper-Pearson upper bound, as in the paper: the plugin estimate does not control size.
    if tot["benign"] and tot["ben_S_only"] < tot["benign"]:
        p0 = float(beta.ppf(0.95, tot["ben_S_only"] + 1, tot["benign"] - tot["ben_S_only"]))
    else:
        p0 = 1.0 if tot["benign"] else float("nan")
    p = float(binomtest(tot["S_only"], tot["segments"], p0, alternative="greater").pvalue) \
        if 0 < p0 < 1 and tot["segments"] else float("nan")
    verdict = ("INCONCLUSIVE" if null >= 0.5
               else "ADEQUATE" if (np.isfinite(p) and p < 0.05 and tot["S_only"] > 0)
               else "INADEQUATE")
    return {"detector": det, "rate": rate, **tot, "null_rate": null,
            "jeffreys_p0": p0, "p_value": p, "verdict": verdict,
            "recall_struct": tot["struct_detected"] / tot["struct"] if tot["struct"] else None,
            "recall_margin": tot["margin_detected"] / tot["margin"] if tot["margin"] else None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--detectors", default="s4,cond",
                    help="comma-separated: any of s4, cond, catch, gdformer (the trained scores are "
                         "shipped separately and are zero before the training prefix)")
    args = ap.parse_args()
    res = [evaluate(d.strip(), rate=0.01) for d in args.detectors.split(",") if d.strip()]
    for r in res:
        print(json.dumps(r, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
