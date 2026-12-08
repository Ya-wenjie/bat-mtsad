"""Option A: is the "coupling is at chance" result a data fact or a weak statistic?

Four structural statistics, all fitted on the training prefix, all diagonal-free where it matters:

  S1 corr      mean of the 5 largest |R_window - R_ref| / sd_edge        (off-diagonal)
  S2 partial   the same on PARTIAL correlations (ridge precision matrix), i.e. direct edges
  S3 spectral  distance between the window's eigenvalue spectrum and the reference spectrum
  S4 varresid  S1 computed on VAR(1) residuals (temporal structure removed first)

Positive control first: on synthetic marginal-preserving structural injections every statistic that
claims to see structure must be high (the earlier study: 0.84). Then the same code is applied to the
real benchmarks. If all four are at chance on real data while working on the control, the "no
structural faults in these benchmarks" reading is supported.

Usage:
  python experiments/structural_statistics_suite.py --mode control
  python experiments/structural_statistics_suite.py --mode real --datasets Exathlon,SMD,SMAP,SWaT,GHL,CATSv2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
sys.path.insert(0, str(ROOT / "experiments"))
DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
OUT = ROOT / "results" / "p10_statistics_suite"
WINDOW = 128
MAX_DIM = 30


def auc_score(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    keep = np.isfinite(s)
    y, s = y[keep], s[keep]
    npos = int((y == 1).sum())
    nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def corr_of(blk):
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(blk, rowvar=False)
    return np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)


def partial_of(blk, lam=1e-2):
    c = corr_of(blk)
    d = c.shape[0]
    reg = c + lam * np.eye(d)
    try:
        prec = np.linalg.inv(reg)
    except np.linalg.LinAlgError:
        return np.zeros_like(c)
    dg = np.sqrt(np.clip(np.diag(prec), 1e-12, None))
    p = -prec / np.outer(dg, dg)
    np.fill_diagonal(p, 1.0)
    return np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)


def var_residuals(X, train_end, lam=1e-1):
    """VAR(1) residuals fitted on the training prefix (temporal structure removed)."""
    A = X[:-1]
    B = X[1:]
    fitA, fitB = A[: train_end - 1], B[: train_end - 1]
    G = fitA.T @ fitA + lam * np.eye(fitA.shape[1])
    coef = np.linalg.solve(G, fitA.T @ fitB)
    return B - A @ coef


def suite_scores(X, train_end, window, stride):
    ref = corr_of(X[:train_end])
    ref_p = partial_of(X[:train_end])
    eig_ref = np.sort(np.linalg.eigvalsh(ref))[::-1]
    off = ~np.eye(X.shape[1], dtype=bool)

    # per-edge sampling variability on benign training blocks
    blocks, blocks_p = [], []
    for t in range(window, train_end, window):
        blk = X[t - window:t]
        blocks.append(corr_of(blk))
        blocks_p.append(partial_of(blk))
    sd_e = np.maximum(np.std(np.stack(blocks), axis=0), 0.02)
    sd_p = np.maximum(np.std(np.stack(blocks_p), axis=0), 0.02)

    Xr = var_residuals(X, train_end)
    ref_r = corr_of(Xr[: train_end - 1])
    sd_r = np.maximum(np.std(np.stack([
        corr_of(Xr[max(0, t - window):t]) for t in range(window, train_end, window)]), axis=0), 0.02)

    n = len(X)
    s1 = np.full(n, np.nan)
    s2 = np.full(n, np.nan)
    s3 = np.full(n, np.nan)
    s4 = np.full(n, np.nan)
    for t in range(window, n, stride):
        blk = X[t - window:t]
        c = corr_of(blk)
        s1[t - 1] = float(np.sort((np.abs(c - ref) / sd_e)[off])[::-1][:5].mean())

        p = partial_of(blk)
        s2[t - 1] = float(np.sort((np.abs(p - ref_p) / sd_p)[off])[::-1][:5].mean())

        eig = np.sort(np.linalg.eigvalsh(c))[::-1]
        scale = np.maximum(np.abs(eig_ref), 1e-3)
        s3[t - 1] = float(np.max(np.abs(eig[:len(scale)] - eig_ref) / scale))

        if t <= len(Xr) - 1:
            cr = corr_of(Xr[t - window:t])
            s4[t - 1] = float(np.sort((np.abs(cr - ref_r) / sd_r)[off])[::-1][:5].mean())
    return {"S1_corr": s1, "S2_partial": s2, "S3_spectral": s3, "S4_varresid": s4}


def normalise(s, lag=30 * 8):
    out = s.copy()
    for t in range(len(s)):
        lo = max(0, t - lag)
        past = s[lo:t]
        past = past[np.isfinite(past)]
        if len(past) >= 10 and np.isfinite(s[t]):
            out[t] = s[t] - float(np.median(past))
    return out   # keep NaN: the AUC filters them out of both classes


def run_control(reps: int = 3):
    """Positive control: marginal-preserving structural injection must be visible."""
    import marginal_preserving_injection as mpi
    bg = mpi.load_benign_rows(mpi.SRC)
    rows = []
    for rep in range(reps):
        rng = np.random.default_rng(7000 + rep)
        X, truth = mpi.build_stream(bg, rng)
        benign = np.ones(len(X), dtype=bool)
        for t in truth:
            benign[t["start"]:t["end"]] = False
        train_end = int(len(X) * mpi.FIT_FRACTION)
        scores = suite_scores(X, train_end, WINDOW, 8)
        ev = slice(train_end, len(X))
        for name, s in scores.items():
            v = normalise(s)
            row = {"rep": rep, "stat": name}
            for kind in ("struct", "margin"):
                mk = np.zeros(len(X), dtype=bool)
                for t in truth:
                    if t["kind"] == kind:
                        mk[t["start"]:t["end"]] = True
                mk = mk & np.pad(np.ones(len(X) - train_end, dtype=bool), (train_end, 0))
                base = benign & np.pad(np.ones(len(X) - train_end, dtype=bool), (train_end, 0))
                if mk.any() and base.any():
                    y = np.r_[np.ones(int(mk.sum()), dtype=int), np.zeros(int(base.sum()), dtype=int)]
                    vals = np.r_[v[mk], v[base]]
                    row[f"auc_{kind}"] = auc_score(y, vals)
            rows.append(row)
        print(f"control rep {rep}: " + "  ".join(
            f"{r['stat']} struct={r.get('auc_struct', float('nan')):.2f}" for r in rows[-4:]), flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "control.csv", index=False)
    print("\n控制组中位（struct 应显著 >0.5）：")
    print(df.groupby("stat")[["auc_struct", "auc_margin"]].median().round(3).to_string())


def run_real(datasets, stride=16, limit=6):
    rows = []
    for ds in datasets:
        files = sorted(DATA.glob(f"*_{ds}_id_*.csv"))[:limit]
        for p in files:
            df = pd.read_csv(p)
            if "Label" not in df.columns:
                continue
            y = df.pop("Label").to_numpy().astype(int)
            X = df.to_numpy(float)
            train_end = int(p.stem.split("_tr_")[1].split("_")[0])
            if train_end < 3 * WINDOW or train_end >= len(X) - WINDOW:
                continue
            if X.shape[1] > MAX_DIM:
                v = np.nanvar(X[:train_end], axis=0)
                X = X[:, np.sort(np.argsort(v)[::-1][:MAX_DIM])]
            X = np.nan_to_num(X, nan=0.0)
            try:
                scores = suite_scores(X, train_end, WINDOW, stride)
            except Exception as exc:  # noqa: BLE001
                print(f"  skip {p.name}: {exc}")
                continue
            yt = y[train_end:]
            for name, s in scores.items():
                rows.append({"dataset": ds, "file": p.name, "stat": name,
                             "auc": auc_score(yt, s[train_end:])})
            print(f"{p.name[:40]:40s} " + "  ".join(
                f"{n}={auc_score(yt, s[train_end:]):.3f}" for n, s in scores.items()), flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "real.csv", index=False)
    print("\n真实数据中位 AUC：")
    print(df.groupby(["dataset", "stat"])["auc"].median().unstack().round(3).to_string())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("control", "real"), default="control")
    ap.add_argument("--datasets", default="Exathlon,SMD,SMAP,SWaT,GHL,CATSv2")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args()
    if args.mode == "control":
        run_control(args.reps)
    else:
        run_real([d.strip() for d in args.datasets.split(",") if d.strip()], limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
