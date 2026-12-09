"""Operating characteristics of the independent-sample BAT interval rule."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261209
REPLICATES = 2000


def wilson(rate, size):
    z = norm.ppf(.975)
    scale = 1 + z*z/size
    center = (rate + z*z/(2*size)) / scale
    radius = z*np.sqrt(rate*(1-rate)/size + z*z/(4*size**2)) / scale
    return center-radius, center+radius


def main():
    master = ROOT / "results/master"
    cells = pd.read_csv(master / "cells.csv")
    rng = np.random.default_rng(SEED)
    rows = []
    for cell in cells[cells.reportable].itertuples():
        for truth in (0, .05, .10):
            a = rng.binomial(cell.m, cell.pi_hat+truth, REPLICATES)/cell.m
            b = rng.binomial(cell.n, cell.pi_hat, REPLICATES)/cell.n
            al, au = wilson(a, cell.m)
            bl, bu = wilson(b, cell.n)
            low = a-b-np.hypot(a-al, bu-b)
            high = a-b+np.hypot(au-a, b-bl)
            supported = np.count_nonzero(low > .05)
            excluded = np.count_nonzero(high < .05)
            counts = dict(supported=supported, excluded=excluded,
                          undecided=REPLICATES-supported-excluded)
            rows.append(dict(family=cell.family, dataset=cell.dataset, m=cell.m,
                             n=cell.n, pi=cell.pi_hat, truth=truth, seed=SEED,
                             replicates=REPLICATES, **counts,
                             **{k+"_rate": v/REPLICATES for k,v in counts.items()},
                             openonlinetsad_commit=cell.openonlinetsad_commit))
    result = pd.DataFrame(rows)
    result.to_csv(master / "rule_simulation.csv", index=False)
    print(result.groupby("truth")[["supported","excluded","undecided"]].sum())


if __name__ == "__main__":
    main()
