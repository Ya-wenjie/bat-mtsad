"""E2c: benchmark adequacy test with GDformer (2025, official code) as the structure-aware detector.

GDformer models cross-variable dependencies (graph/prototype attention), so it is the most relevant
recent SOTA for a structural claim. Scores come from the vendor's own results CSV (column
test_criterion); they cover test rows [0, n_test - win_size + 1).

Same BAT protocol: thresholds at a common alarm rate from the head of the test segment, null from
length-matched benign runs with a WINDOW guard band.

Usage: python experiments/e2_sota/bat_with_gdformer.py [--win 100]
"""
from __future__ import annotations

import argparse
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
from benchmark_adequacy_test import smooth_marginal, runs_of  # noqa: E402

DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
SCORES = ROOT / "results" / "p10_e2c"
WINDOW = 128
MIN_LEN = 30
RATE = 0.01


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=int, default=100)
    args = ap.parse_args()

    rows = []
    for sp in sorted(SCORES.glob("*_scores.npy")):
        tag = sp.name.replace("_scores.npy", "")
        mp = SCORES / f"{tag}_meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        name = meta["file"]
        df = pd.read_csv(DATA / name)
        y = df.pop("Label").to_numpy().astype(int)
        X = np.nan_to_num(df.to_numpy(np.float64), nan=0.0)
        train_end = int(meta["train_end"])

        s_s = np.load(sp)
        lab = np.load(SCORES / f"{tag}_labels.npy")
        n_s = min(len(s_s), len(lab), len(X) - train_end)
        s_s, lab = s_s[:n_s], lab[:n_s]

        s_m = smooth_marginal(X, train_end)          # length = full rows
        m = s_m[train_end:train_end + n_s]

        head = min(n_s, max(WINDOW + 200, int(0.2 * n_s)))
        thr_s = float(np.quantile(s_s[:head], 1 - RATE))
        mv = m[:head][np.isfinite(m[:head])]
        thr_m = float(np.quantile(mv, 1 - RATE))
        fS = s_s > thr_s
        fM = np.nan_to_num(m, nan=-1e9) > thr_m

        segs = runs_of(lab == 1, MIN_LEN)
        med = int(np.median([b - a for a, b in segs])) if segs else 300
        ben = []
        for a, b in runs_of(lab == 0, MIN_LEN):
            a2, b2 = a + WINDOW, b - WINDOW
            if b2 - a2 >= med:
                ben.append((a2, min(a2 + med, b2)))

        def kind(a, b):
            s = bool(fS[a:b].any())
            mm = bool(fM[a:b].any())
            return "both" if s and mm else "S_only" if s else "M_only" if mm else "neither"

        c = {"S_only": 0, "M_only": 0, "both": 0, "neither": 0}
        for a, b in segs:
            c[kind(a, b)] += 1
        cb = {"S_only": 0, "M_only": 0, "both": 0, "neither": 0}
        for a, b in ben:
            cb[kind(a, b)] += 1

        rows.append({"file": name, "dataset": name.split("_")[1], "segments": len(segs),
                     "benign_runs": len(ben), **{f"seg_{k}": v for k, v in c.items()},
                     **{f"ben_{k}": v for k, v in cb.items()}})
        print(f"{name[:40]:40s} segs={len(segs):3d} S_only={c['S_only']:2d} both={c['both']:2d} "
              f"neither={c['neither']:2d} ben={len(ben):3d} ben_S_only={cb['S_only']}", flush=True)

    dfo = pd.DataFrame(rows)
    SCORES.mkdir(parents=True, exist_ok=True)
    dfo.to_csv(SCORES / "bat_gdformer_per_file.csv", index=False)
    tab = []
    for ds, g in dfo.groupby("dataset"):
        segs = int(g.segments.sum())
        s_only = int(g.seg_S_only.sum())
        ben = int(g.benign_runs.sum())
        ben_s = int(g.ben_S_only.sum())
        null = ben_s / ben if ben else float("nan")
        # Jeffreys estimate: a zero count out of n benign runs is not zero (E6 caught this artefact).
        p0_sm = cp_upper(ben_s, ben, 0.05) if ben else float("nan")
        if segs and np.isfinite(p0_sm) and 0 < p0_sm < 1:
            p = float(binomtest(s_only, segs, p0_sm, alternative="greater").pvalue)
        else:
            p = float("nan")
        tab.append({"dataset": ds, "files": len(g), "segments": segs, "S_only": s_only,
                    "M_only": int(g.seg_M_only.sum()), "both": int(g.seg_both.sum()),
                    "neither": int(g.seg_neither.sum()), "benign_runs": ben, "ben_s_only": ben_s, "null_rate": round(null, 3),
                    "binom_p": p,
                    "verdict": ("INCONCLUSIVE" if (np.isfinite(null) and null >= 0.5)
                                else "ADEQUATE" if (np.isfinite(p) and p < 0.05 and s_only > 0)
                                else "INADEQUATE")})
    out = pd.DataFrame(tab)
    print("\nBAT with GDformer (2025):")
    print(out.to_string(index=False))
    out.to_csv(SCORES / "bat_gdformer.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
