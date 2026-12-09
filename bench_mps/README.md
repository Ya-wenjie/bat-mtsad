# BENCH-MPS v1

A synthetic benchmark for testing **relational (structure-aware) claims** in multivariate
time-series anomaly detection. It exists because the twelve mainstream benchmarks cannot test such a
claim: their detection floors (8–43%) are four to twenty times above the prevalence of
marginal-preserving structural anomalies (2.0–3.2%). See the paper for the adequacy test that makes
this statement precise.

## Quick start

```python
from bench_mps import load

ds = load()                     # reads data/bench_mps_v1
print(len(ds), ds.manifest["totals"])
for s in ds:                    # or ds[i]
    print(s["name"], s["X"].shape, s["segments"].dtype.names, s["fit_end"])
    break

# pre-computed structural scores for the two label-free detectors (see make_scores.py)
scores_var = ds.score("s4", 0)      # VAR(1)-residual coupling deviation
scores_cond = ds.score("cond", 0)   # conditional-residual dependency model
```

The series files are not stored in git. Regenerate them exactly as published:

```bash
python -m bench_mps.build --out data/bench_mps_v1     # seed and all parameters in manifest.json
python -m bench_mps.make_scores                        # rebuilds the shipped score arrays
```

Reproduce the current five-detector table from the repository root:

```bash
python experiments/bench_mps/validity_v1.py
```

## Design

| | |
|---|---|
| Series | 120, each 6470 observations |
| Background | stationary VAR(1), 20 variables, spectral radius 0.70 |
| Labelled segments | 960 × 100 observations; 360 structural, 600 marginal |
| Structural segment | three variables permuted among themselves inside the segment, so every per-variable marginal statistic is blind and only the coupling breaks |
| Marginal segment | 2–4 standard deviations added to three variables |
| Unlabelled nuisance | 15% of series receive two noise bursts in benign stretches, which a structural detector flags and the labels call benign |
| Training prefix | first 30% of each series; a 900-observation benign **calibration split** follows it and sets the thresholds |

## Historical verification (reproducible with `python -m bench_mps.verify`)

| Detector | structure-only | null | p | verdict | structural recall |
|---|---|---|---|---|---|
| VAR-residual coupling (hand-built) | 54 / 960 | 0 / 960 | 2.9e-48 | adequate | 15.0% |
| Conditional residual (hand-built) | 217 / 960 | 120 / 960 | 7.1e-12 | adequate | 60.3% |
| CATCH 2024 (official code, 1 epoch) | 200 / 960 | 240 / 960 | 1.0 | inadequate | 55.6% |
| GDformer 2025 (official code, 1 epoch) | 258 / 960 | 603 / 960 | 1.0 | inconclusive | 71.7% |

## What this benchmark is not

It is not a substitute for plant data. Its dynamics are a VAR process, which is more regular than an
industrial process. Its purpose is to make the structural contrast *measurable* at a controlled
prevalence; a method that performs well here is not thereby shown to work on a real plant, but a
claim of structural advantage **can be tested** here and cannot be tested on the mainstream
benchmarks.

## Licence and citation

Generated data: CC BY 4.0. Code: MIT. Cite the paper (see `datacard.md` for the full citation
template and the limitations statement required for reuse).
