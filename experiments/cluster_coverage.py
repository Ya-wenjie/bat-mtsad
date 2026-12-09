"""Coverage of the audit's paired-file percentile interval under balanced sampling."""
import csv
import subprocess
from pathlib import Path

import numpy as np

MASTER = Path(__file__).resolve().parents[1] / "results/master"
SEED, K, REPS, DRAWS = 20261209, 20, 2000, 4000


def file_counts(rng, mean, rho, files):
    probability = mean
    if rho:
        concentration = 1 / rho - 1
        probability = rng.beta(mean * concentration, (1 - mean) * concentration, files)
    return rng.binomial(K, probability, size=files)


def simulate():
    library = MASTER.parents[2] / "OpenOnlineTSAD"
    revision = subprocess.run(["git", "-C", str(library), "rev-parse", "HEAD"],
                              capture_output=True, text=True)
    provenance = revision.stdout.strip() if revision.returncode == 0 else "Git revision unavailable"
    for files in (3, 5, 10, 20, 50):
        for rho in (0, .1, .3):
            rng = np.random.default_rng([SEED, files, round(10 * rho)])
            covered = 0
            for _ in range(REPS):
                labelled = file_counts(rng, .15, rho, files)
                benign = file_counts(rng, .10, rho, files)
                ids = rng.integers(files, size=(DRAWS, files))
                # Equal denominators: resampling both counts by file is equivalent
                # to resampling their difference, with fixed denominator files*K.
                gains = (labelled - benign)[ids].sum(axis=1)
                lo, hi = np.percentile(gains, [2.5, 97.5])
                covered += int(lo <= files * K / 20 <= hi)
            yield dict(files=files, rho=rho, segments_per_file=K, p=.15, pi=.10,
                       replicates=REPS, draws=DRAWS, seed=SEED, covered=covered,
                       coverage=covered / REPS, openonlinetsad_commit=provenance)


if __name__ == "__main__":
    rows = list(simulate())
    with (MASTER / "cluster_coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
