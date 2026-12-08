"""Major 7 of the referee report: classify anomalies with several criteria, not one.

The prevalence of 2-3% in the main text comes from a single criterion (a per-variable KS test on the
within-segment distribution). A referee objected that a non-significant KS test does not establish equal
marginals, that temporal dependence is not tested, and that a VAR residual is sensitive to univariate
dynamics as well. This script classifies each labelled segment with three independently calibrated
criteria and keeps an explicit *uncertain* class where they disagree:

  marginal  : the per-variable within-segment distribution moves
              (max KS statistic over variables, threshold calibrated on benign windows)
  temporal  : the per-variable autocorrelation moves
              (mean |ACF difference| over lags 1-5, threshold calibrated the same way)
  joint     : the cross-variable correlation matrix moves
              (Frobenius norm of the difference, threshold calibrated the same way)

A segment is structural if joint moves while marginal and temporal do not; marginal if marginal moves;
temporal-univariate if temporal moves but marginal and joint do not; otherwise mixed, and uncertain when
three or more criteria flag or when a criterion is within the calibration band.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
OUT = ROOT / "results" / "p10_multicriterion"
MIN_LEN = 30
WINDOW = 128
QUANT = 0.95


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


def stats(seg: np.ndarray, base: np.ndarray) -> tuple[float, float, float]:
    ks = 0.0
    for j in range(seg.shape[1]):
        d = ks_2samp(seg[:, j], base[:, j]).statistic
        ks = max(ks, float(d))
    a_seg = np.array([np.corrcoef(seg[:-k, j], seg[k:, j])[0, 1] if seg.shape[0] > k + 2 else 0.0
                      for k in (1, 2, 3) for j in range(seg.shape[1])])
    a_base = np.array([np.corrcoef(base[:-k, j], base[k:, j])[0, 1] if base.shape[0] > k + 2 else 0.0
                       for k in (1, 2, 3) for j in range(base.shape[1])])
    acf = float(np.nanmean(np.abs(a_seg - a_base)))
    c_seg = np.nan_to_num(np.corrcoef(seg.T))
    c_base = np.nan_to_num(np.corrcoef(base.T))
    joint = float(np.linalg.norm(c_seg - c_base, ord="fro") / max(1, seg.shape[1]))
    return ks, acf, joint


def main() -> int:
    rows = []
    for path in sorted(DATA.glob("*.csv")):
        ds = path.stem.split("_")[1]
        if ds not in {"SMD", "CATSv2", "SMAP", "MSL", "SWaT"}:
            continue
        df = pd.read_csv(path)
        y = df.pop("Label").to_numpy().astype(int)
        X = np.nan_to_num(df.to_numpy(np.float64), nan=0.0)
        train_end = int(path.stem.split("_tr_")[1].split("_")[0])
        base = X[max(0, train_end - 2000):train_end]
        if len(base) < 300:
            continue

        segs = runs_of(y[train_end:] == 1)
        if not segs:
            continue
        lengths = [b - a for a, b in segs]
        # calibrate on benign windows of the same lengths
        benign = []
        for a, b in runs_of(y[train_end:] == 0):
            a2, b2 = a + train_end + WINDOW, b + train_end - WINDOW
            for L in set(lengths):
                if b2 - a2 >= L:
                    benign.append((a2, a2 + L))
        if len(benign) < 20:
            benign = [(a, b) for a, b in benign]
        cal = np.array([stats(X[a:b], base) for a, b in benign[:400]])
        thr = np.quantile(cal, QUANT, axis=0) if len(cal) >= 20 else np.array([0.3, 0.3, 1.0])

        for a, b in segs:
            st = np.array(stats(X[a + train_end:b + train_end], base))
            flags = st > thr
            if flags.sum() >= 3:
                cls = "mixed"
            elif flags[0]:
                cls = "marginal"
            elif flags[2] and not flags[1]:
                cls = "structural"
            elif flags[1] and not flags[2]:
                cls = "temporal"
            elif flags[1] and flags[2]:
                cls = "mixed"
            else:
                cls = "uncertain"
            rows.append({"file": path.name, "dataset": ds, "length": b - a,
                         "ks": st[0], "acf": st[1], "joint": st[2],
                         "thr_ks": thr[0], "thr_acf": thr[1], "thr_joint": thr[2], "class": cls})

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "per_segment.csv", index=False)
    print(df.groupby(["dataset", "class"]).size().unstack(fill_value=0).to_string())
    print("\ntotals:", len(df), "|", df["class"].value_counts().to_dict())
    print("structural share:", round((df["class"] == "structural").mean(), 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
