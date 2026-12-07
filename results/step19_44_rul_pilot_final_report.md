# Battery RUL modeling report

1 December 2026

The source replay, channel diagnostics, trace review, feature decision register, cadence study, endpoint-scenario audit, and row-level evaluation evidence are retained locally. The public submission includes the approved aggregate results and the scripts needed to check them.

**The approved four-battery retrospective pilot is complete.** The nested battery-held-out procedure achieved **MAE 20.11 cycles, RMSE 24.96 cycles, R² 0.325, and median absolute error 16.54 cycles**. The training-median baseline had MAE 26.50 cycles. Errors varied substantially by battery. The archived records do not support an independent generalization claim or a deployment model. [Metrics](step19_43_pilot_evaluation/20261201T111733472888Z/metrics.csv) · [Residual diagnostics](step19_43_pilot_evaluation/20261201T111733472888Z/residual_diagnostics.png)

## Data and sensor checks

The source replay verified **2,794 discharge records from 34 MATLAB cells**, including agreement with the master workbook on discharge keys, operation indices, source files, and capacities. All 43 archive entries matched the extracted files. The 25 missing capacities and 19 nonpositive capacities remain in the audit. The 2,750 positive-capacity records reproduce the earlier prepared row set. The 2,551 frozen rows across 33 batteries match the existing post-baseline eligibility set and all 17 frozen values match re-extraction. The replay found no duplicated or backward discharge time steps or incomplete, unequal-length, or nonfinite sensor arrays under its structural checks.

Structural checks leave physical interpretation open. B0045, B0046, and B0047 each contain large load-voltage values at discharge 66, with maxima of 67, 68, and 97 V respectively. Inspection of the raw traces found that these are isolated samples. Their acquisition meaning remains unresolved, and the records are preserved. B0050 also contains terminal-voltage extremes of 0.193 V at discharge 19 and 4.542 V at discharge 6. The legacy manual-review audit records 3,560 observations pending formal disposition, including observations investigated analytically in Step 19.38.

B0005, B0006, and B0007 have identical per-discharge timestamps and time vectors, synchronized between-discharge load-current sign changes, and near-2 A measured current during active discharge. All three remain in the pilot. The acquisition group labels describe the observed time-grid evidence. Physical test-run and cycler assignments still need confirmation.

## Feature design and leakage controls

The Step 19.41 candidate feature version uses **completed-discharge duration** and **time-weighted terminal voltage** as primary inputs. Duration is last minus first valid timestamp. The voltage feature is its trapezoidal integral over elapsed time divided by duration. Both use the current discharge. Temperature rise relative to the first measured temperature, averaged over elapsed time, is an optional sensitivity feature. Time must be finite and strictly increasing. Waveforms used in these features must be finite and aligned. There is no backfill or imputation. Pilot eligibility starts after discharge 6 and uses the four documented room-temperature cells.

Signed load-current mean and sample count remain diagnostics because they record acquisition changes. The original frozen feature set is preserved. On 636 pilot traces, dropping every other sample at two phases while retaining both endpoints yielded a 95th-percentile absolute voltage-summary change of **6.02 mV** for the arithmetic mean and **1.80 mV** for the time-weighted mean. Duration stayed identical by design. This within-trace check supports the revised voltage definition under the tested decimation. Hardware, cutoff, and waveform transfer still require external evaluation. Full-discharge duration can proxy delivered capacity under near-constant load. Any interpretation is limited to end-of-discharge use under similar conditions.

The model allowlist excludes capacity, EOL, battery ID, acquisition group, and any future-derived or full-history flags. Discharge ordinal is used by the age-based baseline and is kept out of the main learned feature sets. Capacity and follow-up are used retrospectively to define outcomes. Scaling for Ridge is fit on each training fold. Predictor generation is row-local, and the audit replayed 340 prefix rows. Unit tests cover history independence, threshold confirmation, and split isolation. [Leakage tests](../code/test_rul_pilot.py)

## Approved endpoint and targets

The user approved the 80% **five consecutive qualifying readings** rule for this four-cell pilot on 1 December 2026. The baseline is the median of raw capacities at discharges 2–6. The event is assigned retrospectively to the start of the first five consecutive discharges with finite positive capacity at or below 80% of baseline. A missing, invalid, or above-threshold reading breaks that window. The event is confirmed at its fifth discharge. Targets are EOL discharge ordinal minus current ordinal, from discharge 7 through EOL inclusive. The resulting 348 targets use the native raw capacity values for adjudication and include zero at EOL.

| Battery | Baseline (Ah) | 80% threshold (Ah) | EOL | Confirmation | Rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0005 | 1.835349 | 1.468279 | 107 | 111 | 101 |
| B0006 | 2.013326 | 1.610661 | 61 | 65 | 55 |
| B0007 | 1.880663 | 1.504530 | 125 | 129 | 119 |
| B0018 | 1.832700 | 1.466160 | 79 | 83 | 73 |

B0018 rebounded above threshold at discharge 86 and stayed below from 87 onward. The through-last alternative moves its endpoint eight cycles later. Across the pilot, a fixed five-reading rule at 78%, 80%, and 82% can move EOL markedly. For B0007 the candidates are 140, 125, and 111. The project’s relative endpoint differs from the recorded rated-capacity experiment stop, which NASA describes as 1.4 Ah. The archived cohort documentation also lists different cutoff voltages and describes the capacity field relative to 2.7 V. A shared reference-capacity procedure remains unverified. [NASA dataset description](https://catalog.data.gov/dataset/li-ion-battery-aging-datasets)

B0054 and B0055 remain unresolved. Both cold-cell recorded maxima are below 1.4 Ah, and there is no observed crossing from above that threshold. B0054 meets the five-reading relative rule at 97 but has earlier temporary crossings and a terminal zero. B0055 never meets the approved five-reading rule at 80% and repeatedly rebounds. Neither contributes exact labels or evaluation rows. Comparison scenarios in Step 19.42 remain provisional.

## Model comparison

The outer folds held out one battery. Inside each development set, leave-one-battery-out validation selected the regressor family by equally weighted per-battery MAE. The estimator settings and input families were fixed before outer scoring. The rows below for fixed models describe their outer predictions. The nested procedure is the estimate for the selection process. No fixed model was chosen after observing outer scores. [Grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) · [Nested evaluation](https://sklearn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

| Procedure | Pooled MAE | Pooled RMSE | R² | Median absolute error |
| --- | ---: | ---: | ---: | ---: |
| Training median | 26.50 | 32.31 | −0.131 | 24.00 |
| Training battery median EOL minus cycle | 32.73 | 34.89 | −0.318 | 28.00 |
| Fixed Ridge | 18.63 | 24.11 | 0.371 | 13.21 |
| Fixed Random Forest | 19.98 | 24.69 | 0.340 | 16.76 |
| Fixed Extra Trees | 19.37 | 23.69 | 0.392 | 16.67 |
| Fixed Gradient Boosting | 19.40 | 24.45 | 0.353 | 16.56 |
| Nested selection | **20.11** | **24.96** | **0.325** | **16.54** |

MAE averages absolute error across rows, RMSE emphasizes larger errors, and median absolute error reflects the midpoint of absolute errors. R² compares squared error with the error from predicting the held-out target mean and can be negative. Pooled values weight batteries by row count. The nested macro battery MAE is 21.95 cycles compared with 25.16 for the training-median baseline.

| Held-out battery | Inner-selected family | MAE | RMSE | R² | Mean signed error |
| --- | --- | ---: | ---: | ---: | ---: |
| B0005 | Ridge | 12.85 | 15.14 | 0.730 | +2.90 |
| B0006 | Ridge | 42.64 | 44.10 | −6.718 | +42.64 |
| B0007 | Extra Trees | 21.65 | 25.18 | 0.462 | −21.29 |
| B0018 | Extra Trees | 10.67 | 12.42 | 0.653 | −6.44 |

## Error analysis and robustness

- The nested procedure overpredicted the last 0–10 true RUL cycles by **12.96 cycles on average** across 44 observations. It underpredicted true RUL above 60 cycles by **21.81 cycles on average**. This behavior and the large, opposite biases for B0006 and B0007 matter for any maintenance interpretation. No nested raw prediction was negative. Seven fixed primary Ridge predictions and 74 age-baseline predictions were negative and clipped at zero for scoring. Raw predictions remain available.
- Across all four fixed regressors, adding time-weighted voltage to duration improved pooled MAE by 2.47–3.17 cycles for the tested battery folds. Adding the thermal feature gave mixed results. This is held-out feature ablation and does not establish a causal contribution. [Ablation and comparison metrics](step19_43_pilot_evaluation/20261201T111733472888Z/metrics.csv)
- With the same B0018 predictions and the same 73 cycles, using the alternative endpoint 87 raises MAE from 10.67 to 14.63 cycles. This isolates sensitivity to target definition without refitting on alternative labels. [Endpoint sensitivity](step19_43_pilot_evaluation/20261201T111733472888Z/endpoint_sensitivity_fixed_predictions.csv)
- A fixed-model sensitivity held out the three synchronized batteries together and held out B0018 separately. Ridge MAE was 17.11 cycles when trained only on B0018 and 5.74 when evaluating B0018. There are only two observed acquisition groups, and their different cell composition and cutoff voltages prevent causal attribution. The range of per-battery errors is more informative here than a precision interval computed by treating cycles as independent.

## Completion and next evidence

The approved pilot has reproducible development and held-out predictions, diagnostics, and an auditable dataset. No untouched external cohort supports a general RUL model. Deployment would require comparable independent full-life battery runs, verified reference capacity and cutoff protocols, acquisition and calibration records, and enough independent run groups for a prospectively locked test. The existing cold and mixed-protocol cells need separate EOL and censoring adjudication before inclusion. The checked-in pipeline reproduces the four-cell evaluation rather than exporting a deployable estimator. [Reproduction commands](../README.md)
