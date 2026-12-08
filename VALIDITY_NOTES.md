# Scientific validity pass

Both PDFs compiled with TeX Live and latexmk at 24 pages, down from 28 pages each. The corrected master retains 28 cells. The formal audit admits 14, down from 17 under the earlier segment-count rule. The claim verdicts changed from 0 supported, 9 excluded and 8 undecided to 0 supported, 7 excluded and 7 undecided. VAR-residual SVDB is the only admitted cell reaching 80% planning power.

## Duplicate counts and P0.1

Both SOTA BAT scripts select base score arrays and assert unique benchmark file identities from metadata before evaluation. I replayed the original calibration and evaluation protocol with only that change before running the revised protocol. The archived GDformer aggregate and the other CATCH datasets already agreed with the base-score replay. Historical BAT outputs were preserved.

| Detector | Dataset | Files before ? after | Segments before ? after | Benign windows before ? after |
|---|---|---:|---:|---:|
| CATCH | CATSv2 | 5 ? 5 | 62 ? 62 | 59 ? 59 |
| CATCH | MSL | 6 ? 6 | 7 ? 7 | 7 ? 7 |
| CATCH | SMAP | 7 ? 7 | 9 ? 9 | 15 ? 15 |
| CATCH | SMD | 6 ? 6 | 26 ? 26 | 65 ? 65 |
| CATCH | SWaT | 3 ? 2 | 39 ? 33 | 24 ? 22 |
| GDformer | CATSv2 | 5 ? 5 | 62 ? 62 | 59 ? 59 |
| GDformer | MSL | 6 ? 6 | 7 ? 7 | 7 ? 7 |
| GDformer | SMAP | 7 ? 7 | 9 ? 9 | 15 ? 15 |
| GDformer | SMD | 6 ? 6 | 26 ? 26 | 65 ? 65 |
| GDformer | SWaT | 2 ? 2 | 33 ? 33 | 22 ? 22 |

The CATCH SWaT row also changed from 2 to 1 marginal-only hits and from 10 to 5 joint hits. Its exclusive counts stayed at zero. The duplicate-only master totals changed from 3,341 to 3,335 labelled segments and from 3,124 to 3,122 benign windows.

## P0.2 and P0.3. GDN and split separation

- The saved GDN SMD/GDN results contain one score per post-training row for all four files, and saved labels match source test labels element for element. The earlier BAT cut thresholds from a prefix it also evaluated and omitted the benign guard band.
- After separation and guard-banding, GDN SWaT changes from (m,n,X,K) = (33,27,21,15) to (32,22,0,0). CATSv2 changes from (13,12,0,0) to (11,12,0,0). The held-out benign point-alarm rates remain 98.0% and 67.7%, respectively, at the nominal 1% calibration budget. Both cells are diagnostic. A zero exclusive rate can coexist with frequent shared hits.
- VAR and conditional residuals previously used training-prefix quantiles. The archived CATCH, GDformer and GDN thresholds used an overlapping evaluation prefix. All five now use eligible scores from the fixed 900-row post-training block, with a shared assertion that calibration and evaluation row ranges are disjoint. CATCH trims endpoints with overlapping receptive fields. GDformer alignment follows successive nonoverlapping vendor windows, with the terminal partial window dropped. GDformer's archived checkpoints were selected with test reconstruction loss, so all five GDformer rows remain diagnostic.
- Some fixed public calibration blocks include labelled events. Labels audit the blocks after calibration and never determine the thresholds or the block. The master records the affected file counts. Some MSL files lack an eligible evaluation region. CATCH SWaT still has a 10.9% held-out benign point-alarm rate and is admitted under the specified exclusive-window criterion.
- VAR residual score indices now align with the last observation in the residual window. Full and endpoint-only calculations agreed on exclusive counts for every file. The formal audit preserves the archived file cohort. Exathlon file 194 was outside that cohort after a singular fit. A broad-glob trial reproduced the failure, and the final run used the explicit archived file list. The implementation also handles numerically singular normal equations through a least-squares ridge fallback.

## P0.4. Admission and counts

| Detector | Cells | Admitted |
|---|---:|---:|
| VAR-res | 11 | 8 |
| Cond-res | 5 | 4 |
| GDN | 2 | 0 |
| CATCH | 5 | 2 |
| GDformer | 5 | 0 |

The paper gives every cell's admission decision, file count and reason. Eligibility requires at least 30 labelled segments, an exclusive benign-window rate no higher than 0.30, a usable disjoint calibration block, aligned scores and unique file identities. Evaluation-based checkpoint selection and GDN's severe budget failure are additional diagnostic flags. The final master has 3,187 labelled segments and 3,059 benign windows across all cells, or 2,945 and 2,702 across admitted cells. Totals can count the same benchmark events across detector families.

Tuples give segments, benign windows, exclusive segment hits and exclusive benign hits.

| Detector | Dataset | Files after | Before | After | Admission |
|---|---|---:|---|---|---|
| VAR-res | CATSv2 | 6 | (69, 67, 3, 6) | (64, 67, 6, 6) | Yes |
| VAR-res | Exathlon | 26 | (113, 109, 0, 13) | (105, 99, 8, 0) | Yes |
| VAR-res | GHL | 25 | (54, 53, 1, 6) | (52, 53, 0, 3) | Yes |
| VAR-res | MITDB | 13 | (197, 179, 55, 39) | (196, 179, 44, 47) | Yes |
| VAR-res | MSL | 16 | (17, 27, 0, 6) | (8, 18, 0, 3) | No, m<30, calibration |
| VAR-res | OPPORTUNITY | 8 | (11, 11, 1, 2) | (5, 12, 2, 3) | No, m<30 |
| VAR-res | PSM | 1 | (25, 33, 9, 2) | (25, 33, 4, 3) | No, m<30 |
| VAR-res | SMAP | 27 | (34, 59, 0, 13) | (31, 58, 2, 6) | Yes |
| VAR-res | SMD | 22 | (98, 172, 5, 14) | (89, 167, 5, 10) | Yes |
| VAR-res | SVDB | 31 | (2113, 1668, 420, 412) | (2071, 1662, 377, 225) | Yes |
| VAR-res | SWaT | 2 | (33, 22, 0, 0) | (32, 22, 0, 0) | Yes |
| Cond-res | CATSv2 | 6 | (69, 67, 7, 17) | (64, 67, 3, 4) | Yes |
| Cond-res | MSL | 16 | (17, 27, 0, 2) | (8, 18, 0, 0) | No, m<30, calibration |
| Cond-res | SMAP | 27 | (34, 59, 0, 8) | (31, 58, 1, 7) | Yes |
| Cond-res | SMD | 22 | (98, 172, 3, 12) | (89, 167, 5, 9) | Yes |
| Cond-res | SWaT | 2 | (33, 22, 1, 2) | (32, 22, 0, 1) | Yes |
| GDN | CATSv2 | 2 | (13, 12, 0, 0) | (11, 12, 0, 0) | No, m<30, GDN budget failure |
| GDN | SWaT | 2 | (33, 27, 21, 15) | (32, 22, 0, 0) | No, GDN budget failure |
| CATCH | CATSv2 | 5 | (62, 59, 27, 31) | (57, 59, 5, 14) | Yes |
| CATCH | MSL | 6 | (7, 7, 3, 3) | (1, 3, 0, 1) | No, m<30, K/n>0.30, calibration |
| CATCH | SMAP | 7 | (9, 15, 0, 1) | (7, 14, 0, 4) | No, m<30 |
| CATCH | SMD | 6 | (26, 65, 8, 17) | (24, 64, 4, 13) | No, m<30 |
| CATCH | SWaT | 2 | (39, 24, 0, 0) | (32, 22, 0, 1) | Yes |
| GDformer | CATSv2 | 5 | (62, 59, 39, 46) | (57, 59, 10, 22) | No, K/n>0.30, test-based checkpoint |
| GDformer | MSL | 6 | (7, 7, 5, 3) | (1, 3, 0, 1) | No, m<30, K/n>0.30, calibration, test-based checkpoint |
| GDformer | SMAP | 7 | (9, 15, 1, 5) | (7, 13, 0, 5) | No, m<30, K/n>0.30, test-based checkpoint |
| GDformer | SMD | 6 | (26, 65, 9, 28) | (24, 64, 2, 17) | No, m<30, test-based checkpoint |
| GDformer | SWaT | 2 | (33, 22, 25, 19) | (32, 22, 0, 2) | No, test-based checkpoint |

## P0.5?P0.8. Planning, oracle selection and uncertainty

- Proposition 2 states the independent Bernoulli sampling assumptions, the specified or upper-bound-derived planning null, the fixed alternative and the one-sided test level. The floor describes rejection probability, and the first crossing gives a planning sample size. Figure 5 uses exact Fisher power at its stated common planning rate and 14 admitted observations at nine distinct coordinate pairs. The earlier figure used 17 observations. The three updated quantitative figures use the existing PowerPoint template layout and have editable PowerPoint, PDF, SVG and 600-dpi PNG outputs.
- The oracle-selected 107-series subset was removed from the manuscript. The unconditional oracle result covers all 120 series and reproduces 313/480 structural hits.
- The Newcombe intervals were withdrawn because labelled and benign observations share files or series. BENCH-MPS v1 was recomputed with series bootstrap intervals, evaluation-side endpoints and 100-row benign windows. The denominators changed from 960 labelled segments and 960 benign windows to 960 and 840. The conditional gain is +0.174, 95% interval [0.155, 0.193]. VAR-residual and CATCH intervals exclude five points, and GDformer is diagnostic. The public length-matching analysis resamples paired differences. Five rows with fewer than 30 pairs and two constant-bootstrap rows carry no interval verdict. PSM's prior 25-pair positive verdict was withdrawn.
- Detection adequacy is planning power. Claim verdicts use the observed interval. SVDB has 0.990 planning power at (2071,1662), but its +0.047 gain has an interval of [?0.020, 0.125] and remains undecided.

## P1.1?P1.3. Independent units, training and matched rates

- The primary public intervals resample files 4,000 times while retaining the same pooled point estimate. Every admitted cell has per-file evidence. None falls back to an i.i.d. interval. VAR-residual SWaT has a constant bootstrap distribution and stays undecided. All three admitted SWaT comparisons have just two files. Fisher and McNemar checks remain descriptive where events cluster.
- CATCH ran for three epochs on 25 public files and one epoch on one SWaT file, without early stopping. Its final epoch loss spans 0.029871?0.659935. GDformer ran for three epochs on 25 files and two epochs on one SWaT file. The patience-three mechanism selected checkpoints using test reconstruction loss, and its budget did not allow patience to terminate the run early. The original GDformer final training losses are unavailable because the wrapper discarded successful training stdout. These short runs do not establish convergence. The per-file budget and loss evidence is in results/master/training.csv.
- The nine CATCH individual runs match the corresponding mixed runs on epochs, learning rate (0.0001) and seed (0), so no configuration mismatch required a rerun. The source shows that individual=1 changes the readout heads while retaining cross-channel mixing. The manuscript describes a readout comparison and withdraws its use as a channel-independent control.
- On 120 BENCH-MPS v2 series, the oracle and fixed-channel control had nominal-calibration benign rates of 181/840 (21.5%) and 194/840 (23.1%). Matched at 181/840 each, recall is 313/480 (65.2%) and 101/480 (21.0%), respectively. The control cutoff uses held-out benign scores. This is a descriptive operating-point comparison.

## P2.1?P2.3. Submission checks

- The abstract, public tables, paired table, simulation table and synthetic results table are generated by experiments/tables_from_master.py from the master and relevant experiment records. The inventory and simulation retain their separate evidence sources. The introduction states formulation, audit design and benchmark construction in one paragraph.
- The blind PDF has no author block, affiliation, acknowledgements, repository link or author metadata. Both logs are free of undefined citations and references. Bibliography records were checked against publisher and DOI records, official proceedings or arXiv. Removed a duplicate Anomaly Transformer entry and corrected reference metadata.
- Verified the contents of the [public repository](https://github.com/Ya-wenjie/regimecausal-tsad) at ced3d7ebf3283d29689a00ba626ef4a5c607b063. Its source archive contains the builder, verifier, audit script, archived tables and 120 arrays in each of the four score sets. The public tables reflect the earlier audit. Revised tables and scripts are local, and the data statement distinguishes these from the public archive.
- Both PDFs compiled at 24 pages and include the revised Figure 5 and 28-row audit. I rendered the PDFs, inspected the updated tables and exported the edited slides through PowerPoint.

## Baseline governance and verification

OpenOnlineTSAD commit 4c8714d1871c88bca12fd377a065416ee9823730 is recorded in the master. The registered GDN, configuration, docs and tests were inspected. GDN is compatible with the research adapter. CATCH and GDformer are absent from the inspected registry and use the existing research-local vendor adapters. The two residual statistics remain local. The GDN audit reuses the scores from the OpenOnlineTSAD external-project invocation with run.py --model GDN --dataset SMD --seq_len 32 --epochs 1 and its saved file arguments. This task required no baseline integration or write to the public library.

Per-file replay evidence is in results/master/per_file. Rebuild with python experiments/master_table.py followed by python experiments/tables_from_master.py. For Figure 5, run python experiments/plot_joint_power.py. The exact grid and master points are saved with the results. The original PDFs, master and duplicate-only stage are in work/validity. Python syntax checks, uniqueness and row-range assertions, full/sparse S4 count comparison, figure text and collision audits, and both PDF builds passed.

