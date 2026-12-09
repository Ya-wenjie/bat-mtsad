# Anonymous reproduction entry point: BAT 1.2 (9 December 2026)

Use this directory as the anonymous supplement. Its only manuscript PDF is `main_blind.pdf` (28 pages; SHA-256 `4d1a437a136146a28a02fa4ba0f90d4fccca765ad308172265bb15e71f9c87cd`). Do not submit the named manuscript or the parent repository. Neither network access, benchmark generation nor detector training is needed to verify the final results.

```sh
python -m pip install numpy pandas scipy
python final_audit/verify.py
python experiments/render_tables.py
```

`final_audit/files.csv` contains the original file identifiers, point hits and opportunities, available frozen cutoffs, and window counts. `public.csv` pools those records. `oracle.csv` contains all 120 independent paths for each pair. The verifier checks the pooled fractions, original common-point denominators, sampled-window counts and both forms of gain. Expected: 12 definite public failures and two unverified; no strict passes. The frozen analysis still has 14 original admissions. Table 7 gives both native point and window budgets; Table 9 distinguishes adding a detector from replacing one. A missing point stream cannot be recovered from a window hit count.


Run commands from the directory containing this file, with Python 3.12, NumPy, pandas and SciPy. The table and oracle checks use archived observations. They require neither detector training nor downloads.

```sh
python experiments/render_tables.py
```

This command reads only released CSVs and writes thirteen TeX fragments to `generated_tables/`. The renderer uses the manuscript's table-generation functions with normalized configuration fields for Table 1. The length-matching and discordance tables are fragments wrapped by the manuscript for their captions. In the map below, `master/` abbreviates `results/master/`.

| Printed table | Input in this package | Generator within experiments/render_tables.py | Generated TeX |
|---|---|---|---|
| 1. Scoring history and guards | master/window_specs.csv | window_table; fields exported from the BAT window constant, GDN seq_len and CATCH/GDformer archived window metadata | window_table.tex |
| 2. Benchmark inventory | manuscripts/is/figures/benchmark_scale.csv | auxiliary_tables; file-level inventory summarized by benchmark | scale_table.tex |
| 3. Primary gains and intervals | master/cells.csv | public_tables; select admitted cells and file-bootstrap limits | main_effects.tex |
| 4. Planning power | master/cells.csv | public_tables; planning rate, first crossing, upper bound and power at observed m | adequacy_table.tex |
| 5. Probability floors | master/detection_floors.csv | public_tables; render the archived floors | floors_table.tex |
| 6. Length matching | master/paired/by_dataset_pair_bootstrap.csv | auxiliary_tables; paired estimates, counts and degeneracy | lengthmatch_table.tex |
| 7. Discordances | master/cells.csv | public_tables; A-only and M-only counts, net differences and McNemar test | netgain_table.tex |
| 8. BENCH-MPS v1 and historical v3 | master/bench_mps.csv | auxiliary_tables; counts, interval, verdict and structural recall | bench_mps_table.tex |
| 9. Independent oracle | oracle/confirmatory_bat_results.csv | final_audit/verify.py tables; disjoint counts and observed window budgets | oracle_table.tex |
| B.10. Size and power | results/p10_classical/simulation.csv | auxiliary_tables; maximum null rejection and mean alternative rejection by test | size_table.tex |
| B.11. Claim-rule verdict frequencies | master/rule_simulation.csv | rule_table; pool archived counts by truth | rule_table.tex |
| B.12. Cluster interval coverage | master/cluster_coverage.csv | coverage_table; reshape archived coverage by file count and correlation | coverage_table.tex |
| C.13. Full admission audit | master/cells.csv | public_tables; all 28 detector-by-benchmark rows | audit_table.tex |

## Three-way interval rule

`python experiments/rule_simulation.py` recreates `results/master/rule_simulation.csv` from the 14 admitted cell shapes, in their master-table order, with seed 20261209. Each truth has 2,000 trials per cell and 28,000 in total. The two counts are independent binomial draws. The code combines two Wilson score intervals using Newcombe's unpaired difference interval. Public empirical verdicts use file-bootstrap intervals. To reproduce each pooled percentage, sum the corresponding decision count across cells and divide by 28,000.

## Independent-trajectory control

`oracle/audit_admission.py` checks the generator's seed schedule, fingerprints, all four rows in `confirmatory_bat_results.csv`, and the 4,000-draw trajectory intervals against `independent_trajectory_manifest.csv`. The audit report explains inclusive hit counts and disjoint denominators. The archived `confirmation.py` and frozen protocol document the original generator and stopping rule for inspection. The checksum keys in this copy of the protocol use a neutral release-directory name. The historical v3 background and its calibration diagnostic are documented in `oracle/root_cause_report.md`; group `benign_position_audit.csv` by position and sum exclusive hits to recover 236, 233 and 233.

## Benchmark and scores

The four directories under `data/bench_mps_v1/scores/` contain 120 arrays each. The stable file stem identifies the trajectory. Each array contains 6,470 row-aligned scores. Directory names are `s4` (VAR residual), `cond` (conditional residual), `catch` and `gdformer`. The following reads an archived score without generating series.

```python
import numpy as np
x = np.load("data/bench_mps_v1/scores/cond/series_0000.npy", allow_pickle=False)
assert x.shape == (6470,)
```

To reconstruct the v1 observations for use with the dataset loader, run `python -m bench_mps.build` from this directory. The manifest records the shared VAR background design and seed. Then `from bench_mps import load` followed by `ds = load()` opens the dataset, `ds[0]` gives the first series and labels, and `ds.score("cond", 0)` reads the aligned score. Conditional-residual zeros off the scoring grid are placeholders. Use eligible endpoints for calibration. The independent v2 confirmation has its own design and manifest.

## Figure and source-level replay (full code checkout, optional)

From the **repository root**, use Python with NumPy, pandas, SciPy and Matplotlib 3.8 or newer. These commands render the seven numbered figures to SVG, vector PDF and 600 dpi PNG.

```sh
python manuscripts/is/figures/trajectory_figures.py
python manuscripts/is/figures/make_figures.py --control-only
python manuscripts/is/figures/make_figures.py --confirmation-only
python experiments/plot_joint_power.py --from-archive
```

Editable masters accompany the exports in `manuscripts/is/figures/`. To rebuild a master from its SVG, install python-pptx, svglib and reportlab, place the original project PowerPoint template under Desktop, and run `python experiments/editable_bat_plots.py FIGURE_STEM`. Quantitative figures use template slide 13.

The adjacent `source/` directory holds the historical SWaT and independent-v2 plotting extracts, the 14-cell endpoint audit and the 120 trajectory sensitivity rows. To extract independent v2 scores and observations again, run `python experiments/figure_v2_replay.py`. It uses the manifest seeds and frozen thresholds, checks trajectory fingerprints and reconciles the original exclusive hits. Exact binary fingerprints depend on the original numerical environment.

For the public-cell audit, supply the original TSB-AD-M CSV files under `external_data/tsb_ad/datasets/TSB-AD-M/` and run `python experiments/figure_endpoint_audit.py`. The seven base CATCH score files, metadata and per-file count tables are included. Common endpoints are the intersection of finite scores at the same observation row. Point budgets pool benign evaluation rows. Window counts use the original audit intervals and record how many contain a shared endpoint.

The updated Figure 2 uses `work/final_audit/temporal.npz` (also supplied as `final_audit/temporal.npz` here). New figure stems start with `audit_`; Figures 3, 5 and 6 retain their original sources. For a raw public replay, obtain the original TSB-AD-M CSVs with exactly the names in `final_audit/files.csv`, preserving the `Label` column. From the full checkout run `python experiments/final_budget_audit.py public`. For the independent test replay run `python experiments/final_budget_audit.py oracle`; it checks frozen hashes and does not generate a new benchmark. Published results are independently checkable from the anonymous ledgers without these optional steps.

Build from `manuscripts/is/` with `latexmk -pdf main.tex` and `latexmk -pdf main_blind.tex`.
