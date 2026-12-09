# BAT manuscript and figure release 1.1

The starting research commit was `d51fc3c`. The public release uses the existing `master` branch of `Ya-wenjie/regimecausal-tsad`; its previous head was `97d292e`. The versioned manuscript and its blind copy each compile to **28 pages** with TeX Live 2026, pdfLaTeX, BibTeX and latexmk. Final logs have no undefined references or overfull boxes. BibTeX retains 13 existing empty-pages warnings. The author placeholders in the identified manuscript remain as supplied.

## Public comparisons

All 14 admitted comparisons are below. Adjusted net subtracts the benign A-only minus M-only rate from the corresponding labelled rate. Benign budget gives the number of native sampled windows hit by A and M, each out of n and including joint hits. Opportunity counts sum scored rows inside labelled segments and sampled benign windows separately. Triples are A / M / intersection. VAR and conditional counts come from the frozen endpoint placement and source labels; CATCH counts use finite archived values. Units in this table are rows, windows and percentage points as indicated.

| Detector | Dataset | Contributing files | Adjusted net (pp) | Benign A, M / n | Labelled endpoints | Benign endpoints |
|---|---|---:|---:|---|---|---|
| VAR-res | CATSv2 | 6 | +6.76 | 25, 40 / 67 | 6,475 / 6,477 / 0 | 4,918 / 4,921 / 0 |
| VAR-res | Exathlon | 26 | +10.65 | 68, 71 / 99 | 19,372 / 19,368 / 0 | 18,481 / 18,492 / 0 |
| VAR-res | GHL | 25 | -63.90 | 24, 36 / 53 | 6,755 / 6,751 / 0 | 6,800 / 6,807 / 0 |
| VAR-res | MITDB | 13 | -8.77 | 86, 63 / 179 | 13,907 / 13,913 / 0 | 13,972 / 13,970 / 0 |
| VAR-res | SMAP | 27 | -4.28 | 17, 22 / 58 | 779 / 769 / 0 | 1,467 / 1,472 / 0 |
| VAR-res | SMD | 22 | +0.43 | 48, 90 / 167 | 2,284 / 2,291 / 0 | 3,170 / 3,175 / 0 |
| VAR-res | SVDB | 31 | -3.03 | 283, 333 / 1662 | 39,965 / 39,945 / 0 | 28,129 / 28,155 / 0 |
| VAR-res | SWaT | 2 | -0.28 | 19, 21 / 22 | 6,427 / 6,425 / 0 | 1,195 / 1,194 / 0 |
| Cond-res | CATSv2 | 6 | -3.19 | 39, 40 / 67 | 6,477 / 6,477 / 6,477 | 4,921 / 4,921 / 4,921 |
| Cond-res | SMAP | 27 | +6.67 | 20, 22 / 58 | 769 / 769 / 769 | 1,472 / 1,472 / 1,472 |
| Cond-res | SMD | 22 | -5.17 | 93, 90 / 167 | 2,291 / 2,291 / 2,291 | 3,175 / 3,175 / 3,175 |
| Cond-res | SWaT | 2 | +0.00 | 21, 21 / 22 | 6,425 / 6,425 / 6,425 | 1,194 / 1,194 / 1,194 |
| CATCH | CATSv2 | 5 | -16.89 | 49, 38 / 59 | 47,800 / 5,976 / 5,976 | 35,350 / 4,421 / 4,421 |
| CATCH | SWaT | 2 | -3.41 | 18, 20 / 22 | 15,483 / 6,425 / 1,935 | 8,219 / 1,194 / 1,025 |

SVDB illustrates the difference between the two estimands. VAR-residual has 377 exclusive labelled hits and the marginal reference has 502. Exclusive gain is +4.67 points, while adjusted net gain is ?3.03 points. Of 251 events, 143 were uncertain under the three-criterion classification. The approximately 2?9% range compares classification rules and leaves the true proportion partially identified.

### Sensitivity to the number of files

Eight cells have at least ten contributing files. VAR-residual on GHL and SMD and conditional residual on SMAP exclude five points. VAR-residual on Exathlon, MITDB, SMAP and SVDB and conditional residual on SMD remain undecided. Across all 14 the split remains seven excluded and seven undecided.

### Post-hoc common-endpoint sensitivity

The marginal grid starts at row 127 and advances by eight. Conditional residual uses the same grid. VAR-residual starts at row 128 and advances by eight, so a strict intersection yields zero opportunities and no common-row estimate for these eight cells. Public residual aggregate archives do not supply full point-alarm streams for deriving native held-out point budgets. Window budgets are reported above.

CATCH uses 64-row windows at stride 16, with overlap-aggregated row scores wherever available. The post-hoc comparison holds native cutoffs fixed. CATSv2 contributes 57 labelled and 59 benign windows with shared scores. CATCH-only hits change from 5 and 14 to 3 and 8, giving ?8.30 points compared with ?14.96 on the native grids. SWaT contributes 30 of 32 labelled and 21 of 22 benign windows on the common grid. Its common-grid exclusive gain is zero, compared with ?4.55 points on the native grids. The common benign evaluation point budgets were 960 / 131,990 for CATCH and 92,917 / 131,990 for the marginal reference on CATSv2. On SWaT they were 3,940 / 35,209 and 35,008 / 35,209.

The independent v2 archive stores seeds, trajectory hashes, thresholds and hit counts. Deterministic replay reconstructed the scores at those thresholds and verified all 120 observed trajectory hashes and native oracle-exclusive counts. On the stride-eight common grid the oracle gained 269/960 ? 108/840 = 15.16 points over BAT (95% paired trajectory percentile interval 11.79?18.65, 4,000 draws, seed 17209). Here the benign point budget refers to sampled benign windows: 593/10,080 oracle and 378/10,080 reference alarms. The confirmatory oracle versus marginal, oracle versus fixed channel and fixed channel versus marginal gains remain +13.3, +21.2 and ?6.6 points. These comparisons keep the original test intensities.

## Figures and source records

| Fig. | Content | Source |
|---:|---|---|
| 1 | Marginal shift and pure covariance switch on shared amplitude axes, with all 20 model marginal variances | Independent v2 trajectory 0, frozen manifest seeds and checked observed hash. Population marginal laws coincide in the structural case. |
| 2 | BAT temporal audit on SWaT file 171 | Original TSB-AD-M channel 0, archived base CATCH scores, calibration split, eligible segments and guarded benign windows. |
| 3 | Seven nuisance-control settings | Released positive_control_fisher.csv. |
| 4 | Minimum detectable gain against zero as labelled count varies | All 14 admitted cells in master/cells.csv. Cell-specific benign count and planning rate held fixed; exact one-sided Fisher power 80% at alpha 0.05. |
| 5 | Joint-power contours and observed cell sizes | Released joint_power_surface.csv and admitted counts. |
| 6 | Independent confirmation forest plot | Released confirmatory_bat_results.csv, including both oracle references and the fixed versus marginal control. |
| 7 | Exclusive structural hit, missed structural segment and benign false alarm | Frozen independent v2 trajectory 0; the first example of each specified outcome on the first eligible path. Source arrays include both innovation covariances, both score streams and cutoffs. |

The manuscript gives the verdict-bar information in its tables and the ten-file sensitivity paragraph. The new figures and the retained figures each have a native PowerPoint master, SVG, vector PDF and 600 dpi PNG. Python figure generators reside in `manuscripts/is/figures/` and `experiments/`. The anonymous reproduction entry point is `submission/REPRODUCE.md`. Figure inputs are in `manuscripts/is/figures/source/`. The public-cell extraction requires the original TSB-AD-M files. Plotting uses the released extracts.

## Provenance

OpenOnlineTSAD commit `4c8714d1871c88bca12fd377a065416ee9823730`. Only existing paper-specific comparisons and scores were audited. The public library received no edits or external training invocation. No detector or test-intensity search was conducted.

Release head for this snapshot: the commit containing this report on `origin/master`.
