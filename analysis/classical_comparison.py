"""P2 of the referee report: how does BAT compare with the classical tests it could be replaced by?

Four procedures are compared on the same binomial model:

  two-prop   pooled two-proportion z-test on (X, K)
  fisher     one-sided Fisher exact test on the 2x2 table
  bat        the split-budget test of Definition 6 (gamma = alpha/2 bound, second stage alpha - gamma)
  plugin     the plug-in Jeffreys test used in the earlier version

For each (m, n, pi, delta) the script reports the rejection rate, so at delta = 0 it reports the size
and at delta > 0 the power. The real-cell comparison then applies all four to the counts of the audit.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, fisher_exact, norm

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
ALPHA = 0.05
GAMMA = ALPHA / 2
RNG = np.random.default_rng(7)


def p_twoprop(X, m, K, n):
    p1, p2 = X / m, K / n
    p = (X + K) / (m + n)
    se = np.sqrt(p * (1 - p) * (1 / m + 1 / n))
    if se == 0:
        return 1.0
    return float(1 - norm.cdf((p1 - p2) / se))


def p_fisher(X, m, K, n):
    table = [[X, m - X], [K, n - K]]
    return float(fisher_exact(table, alternative="greater")[1])


def p_bat(X, m, K, n):
    if n == 0 or K >= n:
        return 1.0
    p0 = float(beta.ppf(1 - GAMMA, K + 1, n - K))
    tail = float(binom.sf(X - 1, m, p0)) if 0 < p0 < 1 else 1.0
    return min(1.0, GAMMA + tail)


def p_plugin(X, m, K, n):
    p0 = (K + 0.5) / (n + 1.0)
    return float(binom.sf(X - 1, m, p0)) if 0 < p0 < 1 else 1.0


METHODS = {"two-prop": p_twoprop, "fisher": p_fisher, "bat": p_bat, "plugin": p_plugin}
THRESH = {"bat": ALPHA - GAMMA}


def simulate(reps=3000):
    rows = []
    for m in (30, 100, 1000):
        for n in (30, 100, 1000):
            for pi in (0.05, 0.15, 0.30):
                for delta in (0.0, 0.05, 0.10, 0.20):
                    p1 = pi + delta
                    if p1 >= 1:
                        continue
                    rej = {k: 0 for k in METHODS}
                    for _ in range(reps):
                        K = RNG.binomial(n, pi)
                        X = RNG.binomial(m, p1)
                        for name, fn in METHODS.items():
                            if fn(X, m, K, n) <= THRESH.get(name, ALPHA):
                                rej[name] += 1
                    rows.append({"m": m, "n": n, "pi": pi, "delta": delta,
                                 **{f"{k}": v / reps for k, v in rej.items()}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sim = simulate()
    out = ROOT / "results" / "p10_classical"
    out.mkdir(parents=True, exist_ok=True)
    sim.to_csv(out / "simulation.csv", index=False)

    size = sim[sim.delta == 0]
    print("== size at delta = 0 (nominal 0.05) ==")
    print(size.groupby(["m", "n"])[list(METHODS)].max().round(3).to_string())
    print("\nmax size over the grid:", size[list(METHODS)].max().round(3).to_dict())

    power = sim[sim.delta > 0]
    print("\n== mean power over the grid ==")
    print(power[list(METHODS)].mean().round(3).to_dict())

    # real cells
    cells = pd.read_csv(ROOT / "results" / "p10_effectsize" / "effectsize_cells.csv")
    rows = []
    for _, r in cells.iterrows():
        X, m, K, n = int(r.X), int(r.m), int(r.K), int(r.n)
        if m == 0 or n == 0 or pd.isna(K):
            continue
        rec = {"family": r.family, "dataset": r.dataset, "m": m, "n": n, "X": X, "K": K}
        for name, fn in METHODS.items():
            rec[name] = round(fn(X, m, K, n), 4)
            rec[f"{name}_rej"] = bool(fn(X, m, K, n) <= THRESH.get(name, ALPHA))
        rows.append(rec)
    rc = pd.DataFrame(rows)
    rc.to_csv(out / "cells.csv", index=False)
    print("\n== real cells: number rejecting ==")
    print({k: int(rc[f"{k}_rej"].sum()) for k in METHODS}, "of", len(rc))
