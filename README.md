# BAT-MTSAD: benchmark adequacy testing for multivariate time-series anomaly detection

Code, generated scores and result tables for *Can a Benchmark Test a Structural Claim? A Statistical
Adequacy Framework for Multivariate Time-Series Anomaly Detection*.

**Authors.** Wenjie Yang (corresponding, yangwenjie@cafuc.edu.cn) and Xin Wang
(wangxin@cafuc.edu.cn), School of Computer Science and Artificial Intelligence, Civil Aviation Flight
University of China.

**Version.** 1.2.0 (10 December 2026). Cite via `CITATION.cff`.

The paper asks a question that is usually left implicit: when a structure-aware detector is reported to
beat a marginal baseline, **could the benchmark on which the claim was made have resolved the
difference at all?** This repository contains the analysis code, the benchmark built to answer that
question, and every table in the paper.

## Frozen release BAT 1.2 (9 December 2026)

The original protocol admitted 14/28 public cells. The post-hoc two-sided point-budget screen verifies **0/28**: 12 reference rates exceed 30%, and two remaining joint rates are unavailable. An exclusive window ceiling does not verify budget transfer. See [final audit](work/codex_report_final_audit.md) for all rates. Oracle/marginal: adding the oracle gains 13.3 points; replacing the reference gives a benign-adjusted net of -16.6 points. **Submit only `submission/main_blind.pdf`; the named manuscript awaits author details.**

The [reproduction guide](submission/REPRODUCE.md) maps all thirteen manuscript tables to their data and renderer. Six of the 14 original verdicts are provisional because fewer than ten independent files contribute. Nominal 95% file-bootstrap coverage is reported in the [simulation grid](results/master/cluster_coverage.csv). The package includes the rule simulation, trajectory-level oracle audit, benchmark builder and four score archives. The [manuscript](manuscripts/is/main.pdf) and [blind copy](submission/main_blind.pdf) build from the same TeX source. Run the guide from the submission directory to reproduce the final numbers.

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

# Build v1 if the series are absent, then reproduce the six-row verification.
python -m bench_mps.build
python experiments/bench_mps/validity_v1.py
```

The verifier writes the six detector rows and their per-series counts under
`results/master/`. It computes Rank-LR and VAR-res from the series and reads the
archived conditional-residual, CATCH and GDformer scores. The earlier
`bench_mps.verify` command and its JSON describe the historical analysis.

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

120 intervention draws on one shared background trajectory of 6470 observations (20 variables, stationary VAR(1), spectral radius 0.70),
960 labelled segments of 100 observations: 360 structural and 600 marginal, plus 20 unlabelled nuisance
bursts. A structural segment permutes three variables inside the segment, which preserves each
variable's marginal distribution but destroys the cross-variable coupling. Each series has a 15% chance of receiving two unlabelled noise bursts, which give the benchmark a non-degenerate null rate.

The data card (`bench_mps/datacard.md`) documents the construction, the seeds and the verification.

**v2 prototype.** `prototypes/` contains a second construction that intervenes on the innovation
covariance ($\Sigma_0\neq\Sigma_1$ with identical diagonals) and a diagonal transition matrix, which
preserves every variable's *stationary law* exactly. The original VAR-residual statistic showed limited separation on this prototype. The independent-trajectory confirmation below evaluates a known-parameter oracle on the v2 construction. The released benchmark remains v1.

## Results at a glance

* 28 benchmark $\times$ detector cells, 14 originally admitted to the formal test after the admission rules
  (at least 30 segments, a realised exclusive benign-window rate at most 0.30, a disjoint calibration split and verified
  score alignment).
* No admitted public-benchmark cell supports a structural gain of five percentage points; 7 exclude it and 7 are
  undecided.
* Only one admitted cell (VAR-residual on SVDB) reaches the 80% planning power target; for the rest the
  benign sample alone caps the attainable power below 0.8.
* Measured prevalence of structural anomalies: 2% (single criterion) to 9% (three criteria, 57%
  undecided).
* Detection floors implied by each benchmark's own size: 22--86%.
* On BENCH-MPS v1, no detector supports the five-point gain. VAR-res and CATCH
  exclude it. Cond-res is undecided at +6.1 points (95% interval +4.7 to +7.7).
  GDformer and Rank-LR are diagnostic. Rank-LR detects 360/360 structural segments
  and alarms exclusively on 361/840 matched benign windows.
* Window Rank-LR set both thresholds on guard-banded benign calibration windows.
  Its joint-exclusive rate rose from 548/65,400 (0.84%) in calibration to
  240/840 (28.6%) on evaluation. It detected 178/360 structural segments and
  had 133/960 exclusive labelled hits. The gain was -14.7 points (descriptive
  95% series-bootstrap interval -16.4 to -13.1). This budget failure is diagnostic.
  The calibration audit and held-out counts are in the two
  `results/master/bench_mps_window_*.csv` files.

## Fixed-size BENCH-MPS v3 replication

The v1 planning minimum was 65 labelled segments. To place a gain near 6.1 points above five points at a negligible benign rate, the confidence-width calculation suggested about 1,800 segments. We fixed v3 at 240 intervention draws on one fresh VAR trajectory before scoring. Reproduce the two hand-built controls from the release root:

```sh
python experiments/bench_mps/build_bench_mps.py --series 240 --seed 20261209 --name "BENCH-MPS v3" --out data/bench_mps_v3
python experiments/bench_mps/validity_v1.py --version v3
```

The conditional residual detected 428/720 structural segments and alarmed exclusively on 428/1,920 labelled segments and 702/1,680 benign windows. Its gain was -19.49 points (descriptive 95% series-bootstrap interval -20.75 to -18.20). Its 41.79% benign-exclusive rate makes it diagnostic. VAR-res excluded five points, with a gain of +0.47 points (95% interval +0.16 to +0.89). The per-series counts and sizing calculation are in `results/master/bench_mps_v3_*.csv`. Each interval conditions on the shared trajectory.

The v1-format calibration replay verified the float16 zero placeholders on all 240 v3 conditional score arrays. Each cutoff used 97 scored endpoints in rows [2069, 2841) after masking 675 placeholders. All 240 cutoffs matched the earlier direct-score calculation, which represented missing endpoints as NaN. The per-series thresholds for both paths and the zero-inclusive comparison are in `results/master/bench_mps_v3_calibration.csv`. The 702 benign-exclusive hits occurred at the second, fourth and sixth of the seven benign windows (236, 233 and 233 series, respectively). The 30% ceiling precludes a formal gain verdict for this detector.

Removing all injections preserved all 702 exclusive benign hits at those same three positions. Changing only the calibration source removed all 702. The historical conditional-residual cutoff was exceeded by 10.37% of independent benign calibration endpoints at a nominal 1% budget.

## Independent-trajectory confirmation

The frozen results are in [the confirmation CSV](results/master/confirmatory_bat_results.csv). Gain is the detector-exclusive labelled rate minus the detector-exclusive benign rate. Intervals resample whole independent trajectories. Counts below use the comparator named in each row.

| Detector versus comparator | Trajectories | Exclusive labelled | Exclusive benign | Gain in percentage points (95% interval) | Five-point verdict |
|---|---:|---:|---:|---|---|
| v3 conditional residual vs BAT marginal | 240 | 91/1920 | 61/1680 | +1.1 [-0.2, +2.3] | Excluded |
| v2 fixed single channel vs BAT marginal | 120 | 74/960 | 120/840 | -6.6 [-9.5, -3.6] | Excluded |
| v2 oracle vs BAT marginal | 120 | 281/960 | 134/840 | +13.3 [+9.7, +16.8] | Supported |
| v2 oracle vs fixed single channel | 120 | 352/960 | 130/840 | +21.2 [+17.2, +25.0] | Supported |

The v2 oracle uses the generating parameters to detect a purely cross-variable covariance intervention. It serves as a theoretical positive control for the test.

## Licence and citation

MIT for the code; the benchmark data are released under CC BY 4.0. See `LICENSE` and `CITATION.cff`.

## Held-out benign calibration (added after the final audit)

The frozen thresholds put the marginal reference above 70% of held-out benign endpoints on two
benchmarks, which invalidates a matched-budget comparison. 
esults/heldout_calibration.csv reports the
re-run with each file's benign runs split into a calibration half and an evaluation half: both streams
return to 0.000-0.025, thirteen of fourteen benchmarks satisfy the two-sided budget rule, and the
conclusion is unchanged (no benchmark supports a five-point gain; SVDB comes closest at 0.074
[0.047, 0.098]). The analysis is nalysis/heldout_budget_analysis.py.

## Consistency gate (10 December 2026)


esults/file_bootstrap.csv holds the file-level bootstrap of the recalibrated comparisons, and

esults/pooled_rates.csv the pooled alarm numerators and denominators behind the realised rates.
nalysis/heldout_bootstrap.py, nalysis/heldout_pooled_rates.py and nalysis/calibration_figure.py
regenerate them and the before/after figure; nalysis/cache_scores.py rebuilds the score cache. The
appendix table is nalysis/heldout_table.py.
