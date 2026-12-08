"""BENCH-MPS v2: structural anomalies that change the joint law only.

Referee Major 8. In v1 a structural segment permutes three variables within the segment. That leaves each
variable's marginal distribution intact but destroys its temporal structure, so a per-channel temporal
model can see it; the construction is marginal-preserving in the distributional sense only.

v2 builds the structural anomaly the way the referee suggests, as an intervention on the innovation
covariance of a VAR(1) process:

    x_t = A x_{t-1} + e_t,     e_t ~ N(0, Sigma_0)   in benign stretches
                               e_t ~ N(0, Sigma_1)   inside a structural segment

with diag(Sigma_1) = diag(Sigma_0) and Sigma_1 != Sigma_0. Because A is unchanged and the innovation
variances are unchanged, each variable's own law --- marginal distribution and autocorrelation function
--- is identical in both segments; only the cross-variable dependence moves. A test that looks at one
channel at a time has the same distribution under both, so its power is its size; a test that uses the
joint law can detect the change.

Marginal segments remain as in v1 (additive shifts on a few variables), so the benchmark still contains
both anomaly types.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
OUT = ROOT / "data" / "bench_mps_v2"
SEGMENTS = 8
SEG_LEN = 100
GUARD = 2 * 128 + SEG_LEN
N_STEPS = 6470
D = 20
PHI = 0.70


def var_matrix(rng, d=D, phi=PHI, density=0.15):
    # Diagonal A on purpose. With a coupled A the stationary covariance solves
    # Sigma_x = A Sigma_x A^T + Sigma, so changing the off-diagonals of Sigma moves the variances
    # of x and the marginal law would change too. A diagonal A keeps Sigma_x = Sigma / (1 - a_i^2),
    # so preserving diag(Sigma) preserves every variable's marginal law exactly: the intervention
    # then changes only the instantaneous cross-variable dependence.
    a = rng.uniform(0.30, phi, size=d)
    return np.diag(a)


def sigma_pair(rng, d=D):
    """Two covariance matrices with identical diagonal and different off-diagonals."""
    Q = rng.normal(size=(d, d))
    Q = Q @ Q.T / d + np.eye(d) * 0.5
    rho = 0.5
    S0 = (1 - rho) * np.eye(d) + rho * Q / np.sqrt(np.outer(np.diag(Q), np.diag(Q)))
    S1 = S0.copy()
    cols = rng.choice(d, size=3, replace=False)
    # flip the sign of three cross-correlations while keeping the diagonal fixed
    for i in cols:
        for j in cols:
            if i != j:
                S1[i, j] = -S0[i, j]
    # project back to a positive definite matrix with the same diagonal
    w, V = np.linalg.eigh(S1)
    w = np.clip(w, 1e-3, None)
    S1 = V @ np.diag(w) @ V.T
    dg = np.sqrt(np.diag(S1))
    S1 = S1 / np.outer(dg, dg)
    S1 = S1 * np.outer(np.sqrt(np.diag(S0)), np.sqrt(np.diag(S0)))
    return S0, S1


def draw(rng, n, A, Sigma):
    d = A.shape[0]
    L = np.linalg.cholesky(Sigma)
    e = rng.normal(size=(n, d)) @ L.T
    x = np.zeros((n, d))
    x[0] = e[0]
    for t in range(1, n):
        x[t] = A @ x[t - 1] + e[t]
    return x


def build_series(rng):
    A = var_matrix(rng)
    S0, S1 = sigma_pair(rng)
    X = np.zeros((N_STEPS, D))
    label = np.zeros(N_STEPS, dtype=np.int8)
    segs = []
    pos = int(N_STEPS * 0.30) + 1000
    fit_end = int(N_STEPS * 0.30)
    # benign body first, then overwrite structural stretches by resimulating with Sigma_1
    X[:] = draw(rng, N_STEPS, A, S0)
    kinds = []
    for k in range(SEGMENTS):
        if pos + SEG_LEN >= N_STEPS - 50:
            break
        if k % 2 == 0:
            # structural: continue the same chain from the state at pos-1, but draw innovations from
            # Sigma_1. Starting from the existing state (rather than a fresh draw) keeps the level and
            # the marginal law of every variable intact; only the cross-variable dependence changes.
            L = np.linalg.cholesky(S1)
            e = rng.normal(size=(SEG_LEN, D)) @ L.T
            x_prev = X[pos - 1].copy()
            seg = np.zeros((SEG_LEN, D))
            for t in range(SEG_LEN):
                x_prev = A @ x_prev + e[t]
                seg[t] = x_prev
            X[pos:pos + SEG_LEN] = seg
            segs.append((pos, pos + SEG_LEN, "struct"))
        else:
            cols = rng.choice(D, size=3, replace=False)
            X[pos:pos + SEG_LEN, cols] += rng.uniform(2.0, 4.0) * X[:, cols].std(0)
            segs.append((pos, pos + SEG_LEN, "margin"))
        label[pos:pos + SEG_LEN] = 1
        pos += SEG_LEN + GUARD
    return X, label, np.array(segs, dtype=[("start", "i4"), ("end", "i4"), ("kind", "U8")]), fit_end, A, S0, S1


def main(n_series: int = 120) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "series").mkdir(exist_ok=True)
    rng = np.random.default_rng(20261208)
    meta = []
    n_struct = n_marg = 0
    for i in range(n_series):
        X, label, segs, fit_end, A, S0, S1 = build_series(rng)
        n_struct += int((segs["kind"] == "struct").sum())
        n_marg += int((segs["kind"] == "margin").sum())
        np.savez_compressed(OUT / "series" / f"series_{i:04d}.npz", X=X.astype(np.float32),
                            label=label, segments=segs, fit_end=fit_end)
        meta.append({"series": i, "fit_end": int(fit_end), "segments": int(len(segs))})
    (OUT / "manifest.json").write_text(json.dumps({
        "version": "bench_mps_v2",
        "construction": "VAR(1); structural segments resimulated with Sigma_1 sharing the diagonal of Sigma_0",
        "series": n_series, "segments": int(n_struct + n_marg),
        "structural": int(n_struct), "marginal": int(n_marg),
        "diagonal_preserved": True,
        "note": "each variable's marginal law and autocorrelation are unchanged inside a structural segment"},
        indent=2), encoding="utf-8")
    print(f"built {n_series} series, {n_struct} structural / {n_marg} marginal segments")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
