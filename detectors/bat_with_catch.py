"""E2: benchmark adequacy test with CATCH (AAAI 2024, official code) as the structure-aware detector.

CATCH is channel-aware - it models inter-variable dependencies - so it is the kind of recent SOTA model a
structure/relational claim would be evaluated with. Scores were produced by e2_sota/catch_tsbad.py using
the vendored official implementation unmodified.

Same BAT protocol as everywhere else (thresholds from the training prefix at a common alarm rate, the
NULL from length-matched benign runs with a WINDOW guard band).

Usage: python experiments/e2_sota/bat_with_catch.py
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
from benchmark_adequacy_test import smooth_marginal, runs_of  # noqa: E402

DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
SCORES = ROOT / "results" / "p10_e2"
OUT = ROOT / "results" / "p10_e2"
WINDOW = 128
STRIDE = 8
MIN_LEN = 30
RATE = 0.01


def main() -> int:
    rows = []
    for sp in sorted(SCORES.glob("*_scores.npy")):
        tag = sp.name.replace("_scores.npy", "")
        meta_p = SCORES / f"{tag}_meta.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        name = meta["file"]
        df = pd.read_csv(DATA / name)
        y = df.pop("Label").to_numpy().astype(int)
        X = np.nan_to_num(df.to_numpy(np.float64), nan=0.0)
        train_end = int(meta["train_end"])

        s_c = np.load(sp)
        s_c = np.nan_to_num(s_c, nan=np.nanmax(s_c[np.isfinite(s_c)]) if np.isfinite(s_c).any() else 0.0)
        n = min(len(s_c), len(X))
        s_c, y_t, X = s_c[:n], y[:n], X[:n]
        if n - train_end < 3 * WINDOW:
            continue

        s_m = smooth_marginal(X, train_end)
        head = min(n, max(train_end + WINDOW + 200, int(0.2 * n)))
        cut = slice(train_end, n)
        thr_c = float(np.quantile(s_c[train_end:head], 1 - RATE))
        m_head = s_m[train_end:head]
        m_head = m_head[np.isfinite(m_head)]
        thr_m = float(np.quantile(m_head, 1 - RATE))
        fC = np.zeros(n, dtype=bool)
        fM = np.zeros(n, dtype=bool)
        fC[train_end:] = s_c[train_end:] > thr_c
        fM[train_end:] = np.nan_to_num(s_m[train_end:], nan=-1e9) > thr_m

        yt = y_t[train_end:]
        segs = runs_of(yt == 1, MIN_LEN)
        med = int(np.median([b - a for a, b in segs])) if segs else 300
        ben = []
        for a, b in runs_of(yt == 0, MIN_LEN):
            a2, b2 = a + train_end + WINDOW, b + train_end - WINDOW
            if b2 - a2 >= med:
                ben.append((a2, min(a2 + med, b2)))

        def classify(a, b):
            s = bool(fC[a:b].any())
            m = bool(fM[a:b].any())
            return "both" if s and m else "S_only" if s else "M_only" if m else "neither"

        c = {"S_only": 0, "M_only": 0, "both": 0, "neither": 0}
        for a, b in [(x + train_end, y2 + train_end) for x, y2 in segs]:
            c[classify(a, b)] += 1
        cb = {"S_only": 0, "M_only": 0, "both": 0, "neither": 0}
        for a, b in ben:
            cb[classify(a, b)] += 1

        rows.append({"file": name, "dataset": name.split("_")[1], "segments": len(segs),
                     "benign_runs": len(ben), **{f"seg_{k}": v for k, v in c.items()},
                     **{f"ben_{k}": v for k, v in cb.items()}})
        print(f"{name[:40]:40s} segs={len(segs):3d} S_only={c['S_only']:2d} "
              f"both={c['both']:2d} benign={len(ben):3d} ben_S_only={cb['S_only']}", flush=True)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "bat_catch_per_file.csv", index=False)
    tab = []
    for ds, g in df.groupby("dataset"):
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
    print("\nBAT with CATCH (AAAI 2024):")
    print(out.to_string(index=False))
    out.to_csv(OUT / "bat_catch.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
