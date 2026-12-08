"""Answer to referee point 1: does the plug-in test control size, and what changes under a
Clopper-Pearson upper confidence bound?

Two things are computed.

A. Size simulation under H0. Draw the benign null count k ~ Bin(n, pi), form the Jeffreys estimate,
   form the plug-in p-value, and record the rejection rate. Repeat for rho in a grid of pi values and
   n in a grid, and compare with the nominal 5%. Also try the Clopper-Pearson upper bound at level
   1-alpha and with a Bonferroni-style split, which controls size by construction.

B. Re-derive every BAT cell's p-value with the Clopper-Pearson bound, using the counts already stored
   in the result CSVs (no detectors re-run), and report which verdicts change.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
ALPHA = 0.05
RNG = np.random.default_rng(0)


def jeffreys(k: int, n: int) -> float:
    return (k + 0.5) / (n + 1.0)


def cp_upper(k: int, n: int, alpha: float = ALPHA) -> float:
    """One-sided Clopper-Pearson upper bound for a binomial proportion."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1 - alpha, k + 1, n - k))


def plug_p(k_ben: int, n_ben: int, hits: int, m: int) -> float:
    p0 = jeffreys(k_ben, n_ben)
    return float(binom.sf(hits - 1, m, p0))


def cp_p(k_ben: int, n_ben: int, hits: int, m: int, alpha: float = ALPHA) -> float:
    p0 = cp_upper(k_ben, n_ben, alpha)
    return float(binom.sf(hits - 1, m, p0))


def size_simulation(reps: int = 4000) -> pd.DataFrame:
    rows = []
    for pi_true in (0.02, 0.05, 0.10, 0.20, 0.30):
        for n_ben in (20, 50, 200):
            for m in (20, 100, 1000):
                rej_plug = rej_cp = 0
                for _ in range(reps):
                    k = RNG.binomial(n_ben, pi_true)
                    hits = RNG.binomial(m, pi_true)          # H0: segments are as likely as windows
                    if plug_p(k, n_ben, hits, m) <= ALPHA:
                        rej_plug += 1
                    if cp_p(k, n_ben, hits, m) <= ALPHA:
                        rej_cp += 1
                rows.append({"pi": pi_true, "n_windows": n_ben, "m_segments": m,
                             "size_plugin": rej_plug / reps, "size_cp": rej_cp / reps})
    return pd.DataFrame(rows)


def recompute_cells() -> pd.DataFrame:
    sources = {
        "VAR_residual": ROOT / "results" / "p10_bat" / "table2_bat_12datasets.csv",
        "conditional": ROOT / "results" / "p10_bat" / "bat_cond.csv",
        "GDN": ROOT / "results" / "p10_bat_gdn" / "bat_gdn.csv",
        "CATCH": ROOT / "results" / "p10_e2" / "bat_catch.csv",
        "GDformer": ROOT / "results" / "p10_e2c" / "bat_gdformer.csv",
    }
    rows = []
    for family, path in sources.items():
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            m = r.get("segments")
            hits = r.get("S_only")
            n_ben = r.get("benign_runs", r.get("n_benign_runs"))
            k_ben = r.get("ben_S_only")
            if pd.isna(k_ben) and pd.notna(n_ben) and pd.notna(r.get("S_only_null_rate")):
                k_ben = int(round(float(r["S_only_null_rate"]) * float(n_ben)))
            if pd.isna(n_ben) or pd.isna(k_ben):
                continue
            if pd.isna(m) or pd.isna(hits) or pd.isna(n_ben) or pd.isna(k_ben) or m == 0:
                continue
            m, hits, n_ben, k_ben = int(m), int(hits), int(n_ben), int(k_ben)
            null = k_ben / n_ben if n_ben else float("nan")
            p_plug = plug_p(k_ben, n_ben, hits, m) if n_ben else float("nan")
            p_cp = cp_p(k_ben, n_ben, hits, m) if n_ben else float("nan")

            def verdict(p):
                if null >= 0.5:
                    return "INCONCLUSIVE"
                return "ADEQUATE" if (np.isfinite(p) and p < ALPHA and hits > 0) else "INADEQUATE"

            rows.append({"family": family, "dataset": r["dataset"], "m": m,
                         "benign": n_ben, "ben_s_only": k_ben, "null": round(null, 3),
                         "p_plugin": p_plug, "p_cp": p_cp,
                         "v_plugin": verdict(p_plug), "v_cp": verdict(p_cp)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = ROOT / "results" / "p10_inference"
    out.mkdir(parents=True, exist_ok=True)

    sim = size_simulation()
    sim.to_csv(out / "size_simulation.csv", index=False)
    print("== A. size under H0 (nominal 5%) ==")
    print(sim.groupby("pi")[["size_plugin", "size_cp"]].max().round(4).to_string())
    print("\nmax plug-in size over the grid:", round(sim.size_plugin.max(), 4),
          "| max CP size:", round(sim.size_cp.max(), 4))

    cells = recompute_cells()
    cells.to_csv(out / "cell_pvalues_cp.csv", index=False)
    print("\n== B. cells whose verdict changes under the CP bound ==")
    changed = cells[cells.v_plugin != cells.v_cp]
    print(changed.to_string(index=False) if len(changed) else "none")
    print(f"\n{len(cells)} cells recomputed; adequate/inadequate/inconclusive under plug-in:",
          cells.v_plugin.value_counts().to_dict())
    print("under CP:", cells.v_cp.value_counts().to_dict())
