"""Build BENCH-MPS v1: a benchmark that CAN test relational (structure-aware) claims.

Design target (from the power analysis in docs/P10_POWER_ANALYSIS.md): a benchmark only has the power to
detect a structural advantage if it carries roughly 10^3 labelled segments at a low benign null rate.
Existing benchmarks have ~10^2 segments and ~2% marginal-preserving anomalies, i.e. 4-20x below their own
detection floor. This generator produces the missing data.

Construction of every series:
  * background  : one contiguous benign run from data/synth_struct (stationary, real autocorrelation)
  * segments    : fixed length, spaced so that a WINDOW-wide guard band fits between them (else no benign
                  comparison window exists)
  * STRUCTURAL  : inside the segment, 3 columns have their values permuted among themselves, so each
                  column's multiset - hence every per-channel marginal statistic - is unchanged while the
                  coupling to the other columns is destroyed
  * MARGINAL    : 2-4 sigma shift on 3 columns (the ordinary kind of fault)
  * NUISANCE    : unlabelled iid noise bursts in benign gaps, which a structural detector flags and the
                  labels call benign - this is what makes the null rate non-degenerate (a benchmark with
                  p0 = 0 is trivially adequate and proves nothing)

Outputs (per series) under data/bench_mps_v1/series/:
  X        float32  (n, d)
  label    int8     (n,)   1 inside a labelled segment
  segments structured array (start, end, kind)

Usage:
  python experiments/bench_mps/build_bench_mps.py --series 120 --segs 9 --p1 0.4 --out data/bench_mps_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

SEG = 100
WINDOW = 128
GUARD = 2 * WINDOW + SEG          # 356 rows of clear space needed between segments


def synthetic_background(rng, n=6470, d=20, phi=0.6):
    """Stationary VAR(1) background.

    Using the labelled-benign run of the source data as background was wrong: it still contains
    UNLABELLED regime switches, so the correlation reference no longer describes the whole series and the
    structural detector fires on benign windows (measured null rate 0.44). A stationary VAR gives a valid
    reference; the only benign perturbations are then the explicit nuisance bursts.
    """
    A = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            if i != j and rng.random() < 0.25:
                A[i, j] = rng.normal(0, 0.35)
        A[i, i] = phi
    # keep spectral radius below 0.95
    # spectral radius 0.7: persistent enough to have real dynamics, ergodic enough that a training prefix
    # still describes the whole series (0.95 made the residuals drift and lit up benign windows)
    eig = max(abs(np.linalg.eigvals(A)))
    if eig > 0:
        A *= 0.70 / eig
    noise = rng.normal(0, 1.0, size=(n, d))
    X = np.zeros((n, d))
    for t in range(1, n):
        X[t] = A @ X[t - 1] + noise[t]
    return X


def build_series(bg, rng, n_segs, p1, n_nuis, nuis_sigma=0.35):
    n, d = bg.shape
    X = bg.copy()
    fit_end = int(n * 0.30)
    step = SEG + GUARD
    pos = fit_end + 1000   # calibration period: benign rows used to set thresholds
    spans = []
    for _ in range(n_segs):
        if pos + SEG >= n - 50:
            break
        spans.append((pos, pos + SEG))
        pos += step
    n_struct = 0 if p1 <= 0 else max(1, int(round(p1 * len(spans))))
    order = rng.permutation(len(spans))
    struct_idx = set(order[:n_struct].tolist())

    label = np.zeros(n, dtype=np.int8)
    segs = []
    for j, (a, b) in enumerate(spans):
        cols = rng.choice(d, size=3, replace=False)
        if j in struct_idx:
            for c in cols:
                X[a:b, c] = X[a:b, c][rng.permutation(b - a)]
            segs.append((a, b, "struct"))
        else:
            X[a:b, cols] += rng.uniform(2.0, 4.0) * X[:, cols].std(0)
            segs.append((a, b, "margin"))
        label[a:b] = 1

    used = np.zeros(n, dtype=bool)
    for a, b in spans:
        used[max(0, a - WINDOW):min(n, b + WINDOW)] = True
    placed = 0
    while placed < n_nuis:
        cand = [t for t in range(fit_end + 120, n - SEG - 40, SEG)
                if not used[t:t + SEG].any()]
        if not cand:
            break
        a = int(rng.choice(cand))
        cols = rng.choice(d, size=3, replace=False)
        X[a:a + SEG, cols] += rng.normal(0, nuis_sigma, size=(SEG, 3)) * X[:, cols].std(0)
        used[a:a + SEG] = True
        placed += 1
    return X.astype(np.float32), label, np.array(segs, dtype=[("start", "i4"), ("end", "i4"),
                                                             ("kind", "U8")]), fit_end, placed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="BENCH-MPS v1")
    ap.add_argument("--series", type=int, default=120)
    ap.add_argument("--segs", type=int, default=9)
    ap.add_argument("--p1", type=float, default=0.4)
    ap.add_argument("--nuisance", type=int, default=2)
    ap.add_argument("--nuisance-prob", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--out", default="data/bench_mps_v1")
    args = ap.parse_args()

    out = ROOT / args.out
    (out / "series").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    bg = synthetic_background(rng)

    total_seg = total_struct = total_nuis = 0
    for s in range(args.series):
        n_nuis = args.nuisance if rng.random() < args.nuisance_prob else 0
        X, label, segs, fit_end, placed = build_series(bg, rng, args.segs, args.p1, n_nuis)
        np.savez_compressed(out / "series" / f"series_{s:04d}.npz",
                            X=X, label=label, segments=segs, fit_end=np.int32(fit_end))
        total_seg += len(segs)
        total_struct += int((segs["kind"] == "struct").sum())
        total_nuis += placed
        if (s + 1) % 20 == 0:
            print(f"built {s+1}/{args.series} series, segments={total_seg}", flush=True)

    manifest = {
        "name": args.name,
        "purpose": ("a benchmark with enough marginal-preserving structural anomalies to test relational / "
                    "structure-aware claims, which the 12 mainstream benchmarks cannot do"),
        "generator": "experiments/bench_mps/build_bench_mps.py",
        "source_background": "stationary VAR(1), d=20, phi=0.6, random sparse off-diagonal coupling",
        "n_series": args.series, "segments_per_series": args.segs,
        "segment_length": SEG, "window_for_detection": WINDOW, "guard_between_segments": GUARD,
        "structural_prevalence_p1": args.p1,
        "n_rows_per_series": 6470,
        "nuisance_bursts_per_series": args.nuisance,
        "nuisance_series_probability": args.nuisance_prob, "nuisance_sigma": 0.35,
        "seed": args.seed,
        "totals": {"segments": total_seg, "structural": total_struct,
                   "marginal": total_seg - total_struct, "nuisance_bursts": total_nuis},
        "labels": "label=1 inside labelled segments; nuisance bursts are NOT labelled (they set the null)",
        "construction_note": ("structural segment = 3 columns permuted among themselves (each column's "
                              "multiset unchanged -> all per-channel marginal statistics are blind); "
                              "marginal segment = 2-4 sigma shift on 3 columns"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["totals"], indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
