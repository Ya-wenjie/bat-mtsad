# Datacard — BENCH-MPS v1

## Motivation

Benchmarks for time-series anomaly detection (TSAD) are used to support claims that a detector
exploits *relationships* between variables rather than the level of each variable. We measured, on
twelve widely used benchmarks, that marginal-preserving structural anomalies make up 2.0–3.2% of
labelled segments while the detection floors implied by those benchmarks' own segment counts and
null rates are 8–43%. A claim of structural advantage therefore cannot be tested on them. BENCH-MPS
was built to the specification implied by that measurement: roughly one thousand labelled segments,
a controlled prevalence of marginal-preserving structural anomalies, and a non-degenerate null rate.

## Composition

- 120 independent series, 6470 observations each, 20 variables.
- 960 labelled segments of 100 observations: 360 structural (37.5%), 600 marginal (62.5%).
- Structural segments permute the values of three variables among themselves: each variable's
  multiset is unchanged, so every per-variable marginal statistic (z-score, quantile, KS test,
  per-channel reconstruction error) is blind by construction, while the coupling to the other
  variables is destroyed.
- Marginal segments add 2–4 standard deviations to three variables.
- 15% of series receive two **unlabelled** noise bursts in benign stretches. They are not anomalies:
  they raise the null rate so that the benchmark is not trivially adequate.
- Training prefix: first 30% of each series. A 900-observation benign calibration split follows it.

## Splits and labelling

Each series has `label[t] = 1` inside a labelled segment and 0 elsewhere; `segments` lists
`(start, end, kind)` with `kind ∈ {struct, margin}`. The calibration split is `[fit_end, fit_end+900)`
and is always benign. There is no official train/test partition beyond the training prefix: the
benchmark is meant for evaluating adequacy under a user-chosen alarm budget, not for leaderboard
ranking.

## Intended use

- Testing whether an evaluation protocol can separate a structure-aware detector from a marginal
  reference on data where such a separation provably exists.
- Calibrating and comparing structural detectors at a controlled prevalence.
- Not intended: claiming real-world industrial performance, or reporting leaderboard numbers.

## Known limitations

1. **Synthetic dynamics.** A VAR(1) background is more regular than an industrial process. The
   benchmark tests the evaluation protocol, not the physics of a plant.
2. **Unsaturated recall.** With a matched 1% budget and calibration-split thresholds the two
   shipped detectors recover 15% and 60% of structural segments. This is deliberate — a benchmark on
   which everything is detected has no discriminating power — but it means low recall here is not by
   itself evidence that a method is poor.
3. **Prevalence is a design parameter, not an empirical fact.** BENCH-MPS fixes a prevalence; it
   does not estimate the prevalence of structural faults in any real system.
4. **One background family.** Only one VAR setting (20 variables, spectral radius 0.70) is shipped.
   Robustness to other backgrounds is not established.

## Verification

`python -m bench_mps.verify` reproduces: VAR-residual detector 54/960 structure-only segments
against a null of 0/960 (p = 2.9e-48); conditional-residual detector 217/960 against 120/960
(p = 7.1e-12). Both verdicts are *adequate* under the adequacy test of the paper.

## Licence

Data: CC BY 4.0. Code (`bench_mps/*.py`): MIT. The generator records its seed and every parameter in
`data/bench_mps_v1/manifest.json`; regeneration is deterministic.

## Citation

Cite the accompanying paper, *Can a Benchmark Test a Structural Claim? A Statistical Adequacy
Framework for Multivariate Time-Series Anomaly Detection* (Information Sciences, under review), and
the benchmark version: BENCH-MPS v1.
