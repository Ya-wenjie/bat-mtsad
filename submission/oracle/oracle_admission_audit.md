# Oracle admission audit

**Pass on admission, independence by construction and count reconciliation.** The frozen primary comparison is the v2 known-parameter oracle against the BAT marginal score.

## Admission

The primary cell has 960 labelled segments (minimum 30), 840 guarded benign windows and an exclusive benign rate of 134/840 = 0.159524 (ceiling 0.30). Every trajectory contributes eight segments and seven benign windows. In `confirmation.py`, `oracle_route` fits the marginal reference on a separate training path and calibrates on a separate normal path with the same parameter draw. Cutoffs use the 99th percentile of finite calibration endpoints. All three score arrays retain the original time index. The `record` function checks post-calibration history and benign support using 128 rows of lookback. Each file identity is unique. The oracle uses the generating parameters and has no evaluation-selected checkpoint. The manifest records window counts rather than exhaustive held-out point-alarm rates.

## Independence

For series index i from 0 through 119, the frozen generator constructs five generators inside the trajectory loop. Seed bases 810000, 811000, 812000, 813000 and 814000 plus i govern parameters, training, calibration, evaluation innovations and interventions. The evaluation generator draws a fresh 6470 by 20 array of standard normals for each trajectory. The code then applies the covariance switch and propagates each scalar AR process across both seams. The three detector comparisons reuse the same trajectories, so each interval resamples whole trajectories.

The manifest contains the expected 600 distinct seeds, all 120 series indices and 120 distinct hashes in each of the background innovations, training path, calibration path and observed series fields. The background digest is taken after applying the normal covariance factor and before the covariance switch. The generator and seed allocation establish the independent-stream design. The digests check for accidental reuse of an entire realization.

## Complete counts

A and M in the CSV include joint hits. Adding the joint column to A would count those hits twice. The disjoint counts reconcile separately to the labelled denominator m and the benign denominator n.

| Oracle against BAT | A only | M only | Both | Neither | Total |
|---|---:|---:|---:|---:|---:|
| Labelled | 281 | 389 | 171 | 119 | 960 |
| Benign | 134 | 89 | 25 | 592 | 840 |

The exclusive counts are 452 − 171 = 281 and 159 − 25 = 134. The gain is 281/960 − 134/840 = 0.133185. All 281 exclusive labelled hits fall on the 480 structural segments.

Run `python audit_admission.py` in this directory. It verifies all route names, sample sizes, count columns, gains, interval endpoints, statuses and library revisions against the manifest. It checks per-trajectory disjoint counts, structural plus marginal totals and pure plus nuisance totals. Resampling the complete trajectory differences with seed 17209 and 4,000 draws reproduces every endpoint within 1e−14.

| Detector and reference | Labelled exclusives / m | Benign exclusives / n | Gain [95% interval] | Five-point verdict |
|---|---:|---:|---|---|
| v3 conditional vs BAT | 91/1920 | 61/1680 | +0.011 [−0.002, +0.023] | Excluded |
| v2 oracle vs BAT | 281/960 | 134/840 | +0.133 [+0.097, +0.168] | Supported |
| v2 fixed channel vs BAT | 74/960 | 120/840 | −0.066 [−0.095, −0.036] | Excluded |
| v2 oracle vs fixed channel | 352/960 | 130/840 | +0.212 [+0.172, +0.250] | Supported |

OpenOnlineTSAD revision `4c8714d1871c88bca12fd377a065416ee9823730`.
