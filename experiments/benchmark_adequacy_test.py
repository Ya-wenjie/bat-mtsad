"""Collect exclusive-hit counts using disjoint post-training calibration and evaluation rows.
The per-file CSV supplies the master-table admission, intervals and planning calculations.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest


def cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Clopper-Pearson one-sided upper confidence bound on a binomial proportion.

    Used in place of the plug-in Jeffreys estimate so that the test size is controlled: the plug-in
    version rejects up to 39% of the time under H0 when the benign sample is small (see
    experiments/cp_size_and_cells.py)."""
    if n == 0 or k >= n:
        return 1.0
    return float(beta.ppf(1 - alpha, k + 1, n - k))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import structural_statistics_suite as suite  # noqa: E402

DATA = suite.DATA
OUT = ROOT / "results/master/per_file"
WINDOW = 128
STRIDE = 8
MIN_LEN = 30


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


def smooth_marginal(X, train_end, window=WINDOW, stride=STRIDE):
    mu, sd = X[:train_end].mean(0), X[:train_end].std(0) + 1e-9
    z = (X - mu) / sd
    out = np.full(len(X), np.nan)
    for t in range(window, len(X), stride):
        out[t - 1] = float(np.abs(z[t - window:t].mean(0)).max())
    return out


def conditional_residual(X, train_end, window=WINDOW, stride=STRIDE, lam=1.0):
    """Strong label-free structural baseline: regress each channel on ALL the others (ridge, fitted
    on the training prefix) and score the standardised residual, aggregated per window.

    Unlike the correlation-deviation statistic, this is a dependency model: it asks "is this
    channel's value predictable from the rest of the plant?", which is the standard formulation of a
    structure-aware detector. If even this finds no S-only segment, the benchmark lacks the signal.
    """
    d = X.shape[1]
    A = np.c_[X[:train_end], np.ones(train_end)]
    resid = np.zeros((len(X), d))
    for c in range(d):
        others = [j for j in range(d) if j != c]
        Fc = X[:, others]
        Ac = np.c_[Fc[:train_end], np.ones(train_end)]
        G = Ac.T @ Ac + lam * np.eye(Ac.shape[1])
        coef = np.linalg.solve(G, Ac.T @ X[:train_end, c])
        pred = np.c_[Fc, np.ones(len(X))] @ coef
        resid[:, c] = np.abs(X[:, c] - pred)
    sd = resid[:train_end].std(0) + 1e-9
    z = resid / sd
    out = np.full(len(X), np.nan)
    for t in range(window, len(X), stride):
        out[t - 1] = float(np.max(z[t - window:t].mean(0)))
    return out


def classify(flags_S, flags_M, a, b):
    s = bool(flags_S[a:b].any())
    m = bool(flags_M[a:b].any())
    if s and m:
        return "both"
    if s:
        return "S_only"
    if m:
        return "M_only"
    return "neither"


def var_residual_score(X, train_end, window=WINDOW, stride=STRIDE, needed=None):
    """Compute S4 only, placing each score on the last observed residual row."""
    try:
        residuals = suite.var_residuals(X, train_end)
    except np.linalg.LinAlgError:
        # A large raw scale can round the ridge term out of the Gram matrix.
        fit = X[:train_end-1]
        target = X[1:train_end]
        penalty = np.sqrt(0.1) * np.eye(X.shape[1])
        coef = np.linalg.lstsq(np.vstack([fit, penalty]),
                               np.vstack([target, np.zeros_like(penalty)]), rcond=None)[0]
        residuals = X[1:] - X[:-1] @ coef
    ref = suite.corr_of(residuals[:train_end-1])
    blocks = [suite.corr_of(residuals[t-window:t]) for t in range(window, train_end, window)]
    scale = np.maximum(np.std(blocks, axis=0), 0.02)
    off = ~np.eye(X.shape[1], dtype=bool)
    out = np.full(len(X), np.nan)
    endpoints = np.arange(window, len(residuals)+1, stride)
    if needed is not None:
        endpoints = endpoints[needed[endpoints]]
    for t in endpoints:
        correlation = suite.corr_of(residuals[t-window:t])
        deviations = (np.abs(correlation-ref) / scale)[off]
        out[t] = np.sort(deviations)[-5:].mean()
    return out


CAL_ROWS = 900


def audit_windows(y, start):
    segs = [(a, b) for a, b in runs_of(y == 1) if a >= start]
    med = int(np.median([b-a for a,b in segs])) if segs else 300
    benign = [(a+start+WINDOW, a+start+WINDOW+med)
              for a,b in runs_of(y[start:] == 0) if b-a >= 2*WINDOW+med]
    return segs, benign


def audit_scores(y, structural, marginal, train_end, rate, *, lookahead=0, history=WINDOW, record_budget=False):
    """Fit on the declared calibration block and evaluate outside its receptive-field boundary."""
    end = train_end + CAL_ROWS
    start = min(end + history, len(y))
    fit = slice(train_end + history, end - lookahead)
    evaluation = slice(start, len(y))
    assert fit.stop <= end
    assert min(fit.stop, len(y)) <= evaluation.start
    fits = [score[fit][np.isfinite(score[fit])] for score in (structural, marginal)]
    assert len(y) == len(structural) == len(marginal)
    usable = len(y) > start and all(len(values) for values in fits)
    # Public calibration can contain known anomalies. Audit purity after thresholding;
    # labels never select the calibration rows or the threshold.
    clean = len(y) >= end and not np.any(y[train_end:end])
    counts = [{k: 0 for k in ("S_only", "M_only", "both", "neither")} for _ in range(2)]
    segs, benign = [], []
    score_rows = point_alarms = 0
    budget = {}
    if record_budget:
        budget = dict(calibration_score_rows=0, calibration_point_alarms=0)
    if usable:
        flags = [np.isfinite(score) & (score > np.quantile(values, 1 - rate))
                 for score, values in zip((structural, marginal), fits)]
        if record_budget:
            budget = dict(calibration_score_rows=len(fits[0]), calibration_point_alarms=int(flags[0][fit].sum()))
        benign_rows = (y[evaluation] == 0) & np.isfinite(structural[evaluation])
        score_rows = int(benign_rows.sum())
        point_alarms = int(flags[0][evaluation][benign_rows].sum())
        segs, benign = audit_windows(y, start)
        for windows, tally in zip((segs, benign), counts):
            for a, b in windows:
                assert start <= a < b <= len(y)
                tally[classify(*flags, a, b)] += 1
    return dict(segments=len(segs), benign_runs=len(benign), calibration_end=end,
                evaluation_start=start, calibration_ok=bool(usable), calibration_clean=bool(clean),
                **budget, alignment_ok=True, benign_score_rows=score_rows, benign_point_alarms=point_alarms, **{f"seg_{k}": v for k, v in counts[0].items()},
                **{f"ben_{k}": v for k, v in counts[1].items()})


def analyse_file(path: Path, rate: float, structural: str = "s4"):
    df = pd.read_csv(path)
    if "Label" not in df.columns:
        return None
    y = df.pop("Label").to_numpy().astype(int)
    X = np.nan_to_num(df.to_numpy(float), nan=0.0)
    train_end = int(path.stem.split("_tr_")[1].split("_")[0])
    if train_end < 3 * WINDOW or train_end >= len(X) - WINDOW:
        return None
    if X.shape[1] > suite.MAX_DIM:
        v = np.nanvar(X[:train_end], axis=0)
        X = X[:, np.sort(np.argsort(v)[::-1][:suite.MAX_DIM])]

    s_M = smooth_marginal(X, train_end)
    if structural == "cond":
        s_S = conditional_residual(X, train_end)
    else:
        end = train_end + CAL_ROWS
        needed = np.zeros(len(y), dtype=bool)
        needed[train_end+WINDOW:end] = True
        for windows in audit_windows(y, end+WINDOW):
            for a,b in windows:
                needed[a:b] = True
        s_S = var_residual_score(X, train_end, needed=needed)

    counts = audit_scores(y, s_S, s_M, train_end, rate)
    if structural == "s4":
        # S4 is evaluated only at calibration and comparison endpoints.
        counts.pop("benign_score_rows")
        counts.pop("benign_point_alarms")
    return {"file": path.name, "dataset": path.stem.split("_")[1], **counts,
            "n_segments": counts["segments"], "n_benign_runs": counts["benign_runs"]}


def contaminated_files() -> set[str]:
    """Files whose declared training prefix already contains labelled anomalies (see
    experiments/contamination_audit.py). Used for the robustness rerun."""
    import pandas as pd
    p = ROOT / "results" / "p10_contamination" / "per_file.csv"
    if not p.exists():
        return set()
    df = pd.read_csv(p)
    return set(df.loc[df["train_anomaly_rows"] > 0, "file"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop-contaminated", action="store_true")
    ap.add_argument("--rate", type=float, default=0.01)
    ap.add_argument("--datasets", default="")
    ap.add_argument("--structural", default="s4", choices=("s4", "cond"))
    ap.add_argument("--file-list", type=Path, help="CSV containing an explicit file column")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    if args.file_list:
        filenames = pd.read_csv(args.file_list).file
        assert filenames.is_unique
        paths = [DATA / name for name in filenames]
    else:
        paths = sorted(DATA.glob("*_id_*.csv"))
    datasets = set(args.datasets.split(",")) if args.datasets else None
    contaminated = contaminated_files() if args.drop_contaminated else set()

    rows = []
    for p in paths:
        if datasets and p.stem.split("_")[1] not in datasets:
            continue
        if p.name in contaminated:
            print(f"Drop contaminated: {p.name}", flush=True)
            continue
        r = analyse_file(p, args.rate, args.structural)
        if r is None:
            print(f"Unavailable: {p.name}", flush=True)
            continue
        rows.append(r)

    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_nocontam" if args.drop_contaminated else ""
    df.to_csv(args.out / f"per_file_{args.structural}{suffix}.csv", index=False)

    table = []
    for ds, g in df.groupby("dataset"):
        segs = int(g["n_segments"].sum())
        s_only = int(g["seg_S_only"].sum())
        m_only = int(g["seg_M_only"].sum())
        both = int(g["seg_both"].sum())
        neither = int(g["seg_neither"].sum())
        ben = int(g["n_benign_runs"].sum())
        ben_s_only = int(g["ben_S_only"].sum())
        null = ben_s_only / ben if ben else float("nan")
        # Inference on the structural prevalence uses a CLOPPER-PEARSON upper confidence bound for the
        # benign null rate rather than the plug-in estimate: the plug-in version rejects up to 39% of the
        # time under H0 when the benign sample is small (experiments/cp_size_and_cells.py), whereas the
        # bound controls size by construction at the cost of being conservative.
        p0_ucb = cp_upper(ben_s_only, ben, 0.05) if ben else float("nan")
        if segs and np.isfinite(p0_ucb) and 0 < p0_ucb < 1:
            p = float(binomtest(s_only, segs, p0_ucb, alternative="greater").pvalue)
        else:
            p = float("nan")
        verdict = ("INCONCLUSIVE" if (np.isfinite(null) and null >= 0.5)
                   else "ADEQUATE" if (np.isfinite(p) and p < 0.05 and s_only > 0)
                   else "INADEQUATE")
        table.append({"dataset": ds, "files": len(g), "segments": segs,
                      "S_only": s_only, "M_only": m_only, "both": both, "neither": neither,
                      "benign_runs": ben, "ben_s_only": ben_s_only,
                      "S_only_null_rate": round(null, 3), "p0_ucb": round(p0_ucb, 4) if np.isfinite(p0_ucb) else None,
                      "binom_p": p, "verdict": verdict})

    out = pd.DataFrame(table).sort_values("segments", ascending=False)
    print(f"\nBAT（匹配行级报警率 {args.rate}）")
    print(out.to_string(index=False))
    out.to_csv(args.out / f"bat_{args.structural}{suffix}.csv", index=False)
    (args.out / f"bat_{args.structural}.json").write_text(out.to_json(orient="records", indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
