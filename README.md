# Can a Benchmark Test a Structural Claim?

Code, generated scores and result tables for the paper *Can a Benchmark Test a Structural Claim? A
Statistical Adequacy Framework for Multivariate Time-Series Anomaly Detection*.

The paper asks a question that is usually left implicit: when a structure-aware detector is reported to
beat a marginal baseline, **could the benchmark on which the claim was made have resolved the
difference at all?** This repository contains the analysis code, the benchmark built to answer that
question, and every table in the paper.

## What is here

```
bench_mps/          the benchmark package: build, loader, scoring, verification
analysis/           the audit, the effect-size and adequacy computations, the length-matched and
                    multi-criterion analyses, the classical-test comparison
detectors/          adapters that run GDN, CATCH and GDformer through their official code
prototypes/         BENCH-MPS v2, the provably marginal-preserving variant (documented, not released
                    as a benchmark -- see below)
data/bench_mps_v1/  manifest and the four precomputed score sets (float16)
results/            the CSV tables the paper's numbers come from
```

## Quick start

```bash
pip install -r requirements.txt

# regenerate the 120 series (deterministic, ~2 min) and reproduce the benchmark verification
python -m bench_mps.build
python -m bench_mps.verify --detectors s4,cond
```

`bench_mps.verify` reports, for each detector, the number of detector-exclusive segments, the benign
null rate, the confidence-bounded null, the $p$-value and the verdict. The numbers should match
`data/bench_mps_v1/verification.json`.

The trained-detector scores (CATCH 2024, GDformer 2025) ship with the repository as float16 arrays;
`python -m bench_mps.verify --detectors catch,gdformer` evaluates them without retraining. Retraining
requires the official code of those two models, cloned into `external/`; `detectors/README` describes
the layout.

## Reproducing the paper's tables

The tables are generated from CSVs in `results/`, each produced by one script:

| Paper table | Script |
|---|---|
| Audit (Appendix C) | `analysis/make_audit_table.py` |
| Effect-size verdicts and net gain | `analysis/effectsize_and_netgain.py`, `analysis/net_gain.py` |
| Adequacy ($m$ vs $m^\ast$) | `analysis/required_sample_size.py` |
| Per-segment length matching | `analysis/paired_length_matched.py` |
| Multi-criterion prevalence | `analysis/multicriterion_prevalence.py` |
| Classical-test comparison | `analysis/classical_comparison.py` |
| Detection floors | `analysis/floors_with_bound.py`, `analysis/size_simulation.py` |

The audit itself (`analysis/benchmark_adequacy_test.py` and the three detector adapters) needs the
twelve public benchmarks in the TSB-AD layout; `detectors/README` and the paper's Section 6 give the
protocol, the file layout and the per-cell counts that the tables report.

## BENCH-MPS

120 independent series of 6470 observations (20 variables, stationary VAR(1), spectral radius 0.70),
960 labelled segments of 100 observations: 360 structural and 600 marginal, plus 20 unlabelled nuisance
bursts. A structural segment permutes three variables inside the segment, which preserves each
variable's marginal distribution but destroys the cross-variable coupling. Fifteen percent of the series
also carry two unlabelled noise bursts, which give the benchmark a non-degenerate null rate.

The data card (`bench_mps/datacard.md`) documents the construction, the seeds and the verification.

**v2 prototype.** `prototypes/` contains a second construction that intervenes on the innovation
covariance ($\Sigma_0\neq\Sigma_1$ with identical diagonals) and a diagonal transition matrix, which
preserves every variable's *stationary law* exactly. It is documented rather than released: the
VAR-residual statistic does not separate the injected segments at any effect size we tried (recall
0.15--0.33 against a benign rate of 0.12--0.22). Releasing a benchmark that its own statistic cannot
see would repeat the failure the paper documents.

## Results at a glance

* 28 benchmark $\times$ detector cells, 14 admitted to the formal test after the admission rules
  (at least 30 segments, a realised benign rate below 0.30, a disjoint calibration split and verified
  score alignment).
* No admitted cell supports a structural gain of five percentage points; 7 exclude it and 7 are
  undecided.
* Only one admitted cell (VAR-residual on SVDB) reaches the 80% planning power target; for the rest the
  benign sample alone caps the attainable power below 0.8.
* Measured prevalence of structural anomalies: 2% (single criterion) to 9% (three criteria, 57%
  undecided).
* Detection floors implied by each benchmark's own size: 22--86%.
* BENCH-MPS: the conditional statistic supports the contrast, the VAR-residual statistic is undecided,
  and both trained detectors are excluded.

## Licence and citation

MIT for the code; the benchmark data are released under CC BY 4.0. See `LICENSE` and `CITATION.cff`.
