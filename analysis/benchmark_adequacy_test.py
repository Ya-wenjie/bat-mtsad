"""Benchmark adequacy test (BAT): can this benchmark in principle separate a STRUCTURE-aware claim
from a MARGINAL one?

Definition used here (fixed before looking at the counts):
  * detectors: S = VAR(1)-residual coupling deviation; M = window-smoothed per-channel z-score
    (the marginal floor established in P10 - it beats S on every real benchmark, so it is the
    honest marginal reference);
  * both are fitted on the training prefix; thresholds are the training-prefix quantile matching a
    common row alarm rate r, so specificity is matched by construction;
  * every labelled anomaly segment is classified by which detector fires inside it:
        S-only  |  M-only  |  both  |  neither
  * a benchmark is ADEQUATE for structure-aware claims iff the S-only rate among labelled segments
    is significantly above the S-only rate measured on length-matched BENIGN runs (binomial test).

Rationale: if no labelled segment is flagged by structure and missed by marginals, then a paper
claiming a structural/physical advantage on that benchmark is reporting something the benchmark
cannot distinguish from ordinary marginal deviation.

Usage: python experiments/benchmark_adequacy_test.py [--rate 0.01]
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

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
sys.path.insert(0, str(ROOT / "experiments"))
import structural_statistics_suite as suite  # noqa: E402

DATA = suite.DATA
OUT = ROOT / "results" / "p10_bat"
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
        s_S = suite.suite_scores(X, train_end, WINDOW, STRIDE)["S4_varresid"]

    fit = np.arange(WINDOW, train_end)
    def thr(s):
        v = s[fit]
        v = v[np.isfinite(v)]
        return float(np.quantile(v, 1.0 - rate))
    tM, tS = thr(s_M), thr(s_S)

    flags_M = np.zeros(len(y), dtype=bool)
    flags_S = np.zeros(len(y), dtype=bool)
    flags_M[train_end:] = np.nan_to_num(s_M[train_end:], nan=-1e9) > tM
    flags_S[train_end:] = np.nan_to_num(s_S[train_end:], nan=-1e9) > tS

    segs = [(a + train_end, b + train_end) for a, b in runs_of(y[train_end:] == 1)]
    med_len = int(np.median([b - a for a, b in segs])) if segs else 300
    # GUARD BAND: a rolling window of length WINDOW that ends inside a benign stretch can still
    # contain rows of the neighbouring labelled segment, so a usable benign window must stay WINDOW
    # rows clear of every segment. Without this the null rate is inflated and tracks the number of
    # injected anomalies (found via the E1 synthetic benchmark).
    benign = []
    for a, b in runs_of(y[train_end:] == 0):
        a2, b2 = a + train_end + WINDOW, b + train_end - WINDOW
        if b2 - a2 >= med_len:
            benign.append((a2, min(a2 + med_len, b2)))


    seg_counts = {"S_only": 0, "M_only": 0, "both": 0, "neither": 0}
    for a, b in segs:
        seg_counts[classify(flags_S, flags_M, a, b)] += 1
    ben_counts = {"S_only": 0, "M_only": 0, "both": 0, "neither": 0}
    for a, b in benign:
        ben_counts[classify(flags_S, flags_M, a, b)] += 1

    return {"file": path.name, "dataset": path.stem.split("_")[1],
            "n_segments": len(segs), "n_benign_runs": len(benign),
            **{f"seg_{k}": v for k, v in seg_counts.items()},
            **{f"ben_{k}": v for k, v in ben_counts.items()}}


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
    args = ap.parse_args()

    if args.datasets:
        datasets = [d.strip() for d in args.datasets.split(",")]
    else:
        datasets = sorted({p.stem.split("_")[1] for p in DATA.glob("*_id_*.csv")})

    rows = []
    for ds in datasets:
        for p in sorted(DATA.glob(f"*_{ds}_id_*.csv")):
            if args.drop_contaminated and p.name in contaminated_files():
                print(f"  drop (contaminated): {p.name}", flush=True)
                continue
            try:
                r = analyse_file(p, args.rate, args.structural)
            except Exception as exc:  # noqa: BLE001
                print(f"  skip {p.name}: {exc}")
                continue
            if r:
                rows.append(r)
        print(f"{ds}: {sum(1 for r in rows if r['dataset'] == ds)} files", flush=True)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "_nocontam" if args.drop_contaminated else ""
    df.to_csv(OUT / f"per_file_{args.structural}{suffix}.csv", index=False)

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
    out.to_csv(OUT / f"bat_{args.structural}{suffix}.csv", index=False)
    (OUT / f"bat_{args.structural}.json").write_text(out.to_json(orient="records", indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
