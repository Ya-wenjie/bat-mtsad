# BENCH-MPS root cause and independent confirmation

**Classification — MIXED_CAUSES.** The high scores came from three ordinary stretches of the single shared background (SHARED_BACKGROUND_HOTSPOT). The historical cutoff also transferred poorly to independent normal innovations from the same VAR (CALIBRATION_TRANSFER_FAILURE). The two effects have distinct evidence. Removing every injection leaves all 702 exclusive hits in place. Changing only the source of normal calibration, with the seven positions and their scores fixed, removes all 702. These counts describe the same hits and should not be added.

## P0 and P1. Paired replay

The clean nested release checkout supplied commit `bb52520603b788f342697860cf5cb4f0874480f8`. The surrounding research checkout was at `80cd6f35d03b541b2e676dce98990fd574cbf6e4` and supplied the archived arrays. Regeneration from seed 20261209 reproduced all 240 saved observation matrices, labels, segments and fit boundaries. The rescored float16 arrays matched the saved arrays exactly. Every per-series structural hit, structural exclusive, labelled exclusive, benign exclusive and masked threshold matched the historical record (threshold tolerance 1e-14).

Conditional residual A hit 428/720 structural events. All 428 were A-only. A hit every marginal event jointly with the marginal comparator M. Thus the primary labelled exclusive rate was 428/1,920 (22.29%), and the benign exclusive rate was 702/1,680 (41.79%). Their difference was −19.49 percentage points. The historical series failed the 30% admission ceiling.

Each counterfactual retained the realized additive changes or permutations of its designated class. This preserves their actual magnitude even where the original generator used series-wide standard deviations to set intervention strength. Each comparison used the same historical fit, both historical cutoffs for that series, and exactly the same endpoints. “Exclusive” requires an A hit anywhere in the window and no M hit anywhere in that window.

| Benign-window counterfactual | A hits | M hits | Both | A-only / 1,680 |
|---|---:|---:|---:|---:|
| C0 Normal background | 702 | 0 | 0 | 702 |
| C1 Structural only | 702 | 0 | 0 | 702 |
| C2 Marginal only | 702 | 0 | 0 | 702 |
| C3 Nuisance only | 702 | 0 | 0 | 702 |
| C4 Original complete | 702 | 0 | 0 | 702 |

The maximum absolute paired difference from C0 was zero for both score streams across all 20,160 benign endpoints in each condition. Here are the historical peaks on the normal background. A scores are shown after the archived float16 export.

| Position | Half-open window | Local input union | A peak at row | Peak A score | Exclusive / 240 |
|---|---|---|---:|---:|---:|
| 1 | [3169,3269) | [3048,3264) | 3215 | 1.567383 | 0 |
| 2 | [3625,3725) | [3504,3720) | 3719 | 1.682617 | 236 |
| 3 | [4081,4181) | [3960,4176) | 4167 | 1.609375 | 0 |
| 4 | [4537,4637) | [4416,4632) | 4607 | 1.650391 | 233 |
| 5 | [4993,5093) | [4872,5088) | 5087 | 1.552734 | 0 |
| 6 | [5449,5549) | [5328,5544) | 5471 | 1.653320 | 233 |
| 7 | [5905,6005) | [5784,6000) | 5999 | 1.529297 | 0 |

## P2. Observation support and nuisance

For endpoint e, A and M both read [e−127,e+1), plus [0,1941) for fitted parameters. A uses contemporaneous ridge predictions from the other channels, absolute residuals and training-prefix residual scales. M uses prefix means and standard deviations. Each takes the maximum across channels after the 128-row average. Neither scorer uses an AR lag, padding, interpolation, resampling, look-ahead, extra smoothing or test-wide normalization. The historical stride is eight. Off-grid placeholders are masked by position. The cutoffs read 97 scored endpoints in [2069,2841), using the preceding raw history as well. The 128-row guard covers the largest local lookback. All audited endpoints, including the eligible tail of the first event, have explicit half-open intervals in the receptive-field CSV.

Of 44,160 evaluated historical endpoints, 20,160 belonged to benign windows. Their input unions were separated from the nearest labelled observation interval by seven clear rows or more. All 1,680 benign windows were pure, with 702 exclusives. Zero windows had nuisance-exposed support, so the nuisance-exposed evaluation rate is unestimable. The overall denominator includes every original window.

All 68 realized nuisance bursts occurred in the calibration period. At the 68 actual burst windows, using the historical cutoffs, A-only hits increased from 10 on C0 to 21 on C4. This is an in-calibration sensitivity diagnostic. It cannot estimate held-out nuisance performance. Bursts also affected some historical thresholds. Applying the single burst-free historical cutoff to the shared background gives 3 × 240 = 720 hits, compared with 702 under the actual per-series cutoffs. Thus nuisance explains some threshold variation and suppressed 18 hits on balance. It did not generate the three evaluation peaks.

## P3. Calibration repair on the original trajectories

The historical generator drew one coupling matrix and one innovation realization, then copied that normal trajectory before each intervention draw. The fit and almost all normal calibration observations were consequently shared. At the burst-free historical cutoffs of 1.616602 (A) and 0.577675 (M), independent normal calibration produced endpoint exceedance rates of 10.37% and 0.16%, respectively, against the nominal 1%. These are endpoint rates. The benign primary metric counts whole windows.

For the development repair, 32 independent normal paths from the same coupling matrix supplied 3,104 eligible calibration endpoints. The original fitted parameters, archived observations, detector, quantile rule and evaluation windows were held fixed. Cutoffs became 1.712891 and 0.502168. A hit 42/720 structural events, all exclusive. Labelled exclusives were 42/1,920 and benign exclusives 0/1,680, giving **+2.19 points**. This replay remains conditional on the one historical background.

## P4. Independent v3 confirmation

The frozen design held the historical VAR matrix fixed and varied innovations and intervention draws independently across trajectories. Separate seeds supplied one training prefix, 32 normal calibration paths, 120 development paths and 240 final paths. Pooled calibration retained the strict 99th-percentile rule for both scores. These choices test generalization to new trajectories of this process. Inference is conditional on the fitted reference, calibration and VAR parameters.

Development estimated +1.06 points. Resampling entire development trajectories into planned tests of 240 gave 0/500 simulations whose admitted lower confidence limit cleared five points. The one-sided 95% Monte Carlo upper bound was 0.60%, conditional on the empirical development distribution. The 80% claim-power target was missed. Sample size, thresholds, seeds, score and admission criteria were frozen before final evaluation.

The single confirmatory evaluation found 99/720 structural hits, including 91 exclusive. All 1,200 marginal events had joint hits. The 91/1,920 labelled and 61/1,680 benign exclusives gave **+1.11 points**, with a 95% whole-trajectory bootstrap interval of **[−0.16, +2.31]**. The benign rate of 3.63% passed admission. The interval excluded five points. All benign windows in this test were pure. The original placement scheme provided no nuisance-exposed benign test windows.

## P5. Prespecified fallback

The single v2 positive-control run used 120 fresh independent trajectories and the existing diagonal VAR and covariance-pair parameter law. One continuous recursion propagated the state across both boundaries of each covariance intervention. For each channel, the AR coefficient and innovation variance stayed fixed, so each univariate structural time law was preserved. Marginal faults retained the three-channel additive shifts. The known-parameter Gaussian LRT used 128 innovations, including the one-row AR predecessor in its support [e−128,e+1). The guard is 128 raw rows. Training and normal calibration used separate paths for each parameter draw. Channel zero was fixed before evaluation. The primary comparator throughout was the original BAT marginal score.

| Comparison | Structural A hits | Labelled A-only | Benign A-only | Gain in points | 95% trajectory interval |
|---|---:|---:|---:|---:|---:|
| Oracle against BAT marginal, primary | 337/480 | 281/960 | 134/840 | +13.32 | [+9.75, +16.83] |
| Fixed channel against BAT marginal | 85/480 | 74/960 | 120/840 | −6.58 | [−9.48, −3.63] |
| Oracle against fixed channel | 337/480 | 352/960 | 130/840 | +21.19 | [+17.20, +24.96] |

Primary oracle structural hits comprised 281 A-only and 56 joint hits. The complete labelled and benign A, M, joint and exclusive counts are in the confirmatory CSV. The oracle passed admission at 15.95% benign exclusives. Its route-specific lower bound exceeds five points. The final decision file applies to this **theoretical positive control**. The independent v3 result still excludes the target. The intervals use 4,000 whole-trajectory bootstrap resamples and have route-specific nominal 95% coverage.

## Reproduction and integrity

Run `audit.py`, then `confirmation.py`, with fresh output destinations for a new replication. The current frozen run rejects automatic repetition. `calibration_diagnostic.py` operates on development data. `verify_delivery.py` checks historical and frozen code hashes, endpoint counterfactuals, trajectory uniqueness, and the results and intervals directly from recorded counts without rescoring a final trajectory. The first execution of the development driver stopped before freezing because of a missing Path import. The corrected driver checked the existing development outputs for equality before writing the freeze and scoring the final paths.

OpenOnlineTSAD revision `4c8714d1871c88bca12fd377a065416ee9823730` was recorded. The historical conditional, marginal and privileged-parameter oracle controls are research-local. The registry, model and configuration directories, baseline documentation, tests and reports were inspected. This protocol required no public-library integration or external-model invocation. The 1,740 frozen input hashes matched after the run. All computation used CPU and there was no deep-model training. Section 9 enumerates five literal labels. The decision file contains one of those labels on one line.

