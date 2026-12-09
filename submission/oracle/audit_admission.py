"""Reconcile frozen trajectory records and percentile intervals without rescoring."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
manifest = pd.read_csv(HERE / "independent_trajectory_manifest.csv")
results = pd.read_csv(HERE / "confirmatory_bat_results.csv")
v2 = manifest.query("role == 'oracle_test'").sort_values("series")
np.testing.assert_array_equal(v2.series, np.arange(120))
for j, key in enumerate(("parameter_seed", "train_seed", "cal_seed", "seed", "intervention_seed")):
    np.testing.assert_array_equal(v2[key], 810000 + j*1000 + np.arange(120))
for key in ("background_innovations_sha256", "train_sha256", "cal_sha256", "observed_sha256"):
    assert v2[key].str.fullmatch("[0-9a-f]{64}").all() and v2[key].is_unique
assert set(manifest.openonlinetsad_commit) == set(results.openonlinetsad_commit)
routes = ["v3 conditional vs BAT marginal", "v2 oracle vs BAT marginal",
          "fixed channel 0 vs BAT marginal", "v2 oracle vs fixed channel 0"]
assert results.route.tolist() == routes
for j, row in results.iterrows():
    df = (manifest.query("role == 'confirmation'") if j == 0 else
          v2.filter(regex=f"^pair{j-1}_").rename(columns=lambda c: c[6:]))
    assert len(df) == row.series
    for suffix in ("A", "M", "both", "exclusive", "n"):
        for total, part1, part2 in (("labelled","struct","margin"), ("benign","pure","nuisance")):
            cols = [f"{g}_{suffix}" for g in (total, part1, part2)]
            np.testing.assert_array_equal(df[cols[0]], df[cols[1]] + df[cols[2]])
            for key in cols:
                assert df[key].sum() == row[key]
    for group in ("labelled","struct","margin","benign","pure","nuisance"):
        g = df.filter(regex=f"^{group}_").rename(columns=lambda c: c[len(group)+1:])
        assert (g.A-g.both == g.exclusive).all()
        parts = np.array([g.exclusive, g.M-g.both, g.both, g.n-g.A-g.M+g.both])
        assert (parts >= 0).all()
        np.testing.assert_array_equal(parts.sum(axis=0), g.n)
    assert (df.labelled_n == 8).all() and (df.benign_n == 7).all()
    pi = row.benign_exclusive/row.benign_n
    gain = (df.labelled_exclusive/8 - df.benign_exclusive/7).to_numpy()
    indices = np.random.default_rng(17209).integers(len(df), size=(4000,len(df)))
    lo, hi = np.quantile(gain[indices].mean(axis=1), [.025,.975])
    np.testing.assert_allclose([gain.mean(),lo,hi], [row.gain,row.lo,row.hi], rtol=0, atol=1e-14)
    status = ("INVALID_COMPARISON" if pi > .30 else "SUPPORTED_ON_INDEPENDENT_TEST"
              if lo > .05 else "VALID_BUT_EXCLUDED" if hi < .05 else "VALID_BUT_UNDECIDED")
    assert row.status == status and row.labelled_n >= 30
    print(row.route, row.labelled_n, row.benign_n, pi, status)
