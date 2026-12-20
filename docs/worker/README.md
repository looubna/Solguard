# Worker monitoring: model comparison (Mou et al. 2026, IEEE Access 14:4208)

Script: `engine/worker/study.py` (`cd engine && .venv/bin/python -m worker.study`). Results: `model_comparison.json`.
Chosen model: `engine/data/models/worker_risk/model.joblib`.

**Data:** the two wristband files released with the paper (`手环数据3.xlsx`, `手环数据4.xlsx`; the paper used five): 21 475
complete readings, 23 workers, Nov 2023 – Jul 2024, one reading about every 6 min while worn (the paper says 7.2 h).

**Labels as in the paper:** clinical 0/1/2 scores, AHP weights [0.217, 0.377, 0.201, 0.123, 0.082], K-means k = 8 on
weighted score vectors, two clusters per tier (Low / Medium / High / Extreme). **Task:** the worker's tier at the next
reading, if it comes within 30 min. **Validation:** leave-one-worker-out (20 workers with ≥ 30 such pairs).

## Findings

1. **Blood pressure columns are swapped in 63 % of the 2024 file** (systolic < diastolic; 0 % in the 2023 file; 4 342
   readings). As released, these readings score as low systolic + high diastolic and make up most of the "Extreme" tier:
   Extreme is 15.9 % of readings as released and **1.3 %** once corrected.
2. **No model beats "the next tier equals the current tier" (persistence)** on macro-F1, as released (0.686 vs ≤ 0.685)
   or corrected (0.726 vs ≤ 0.723). The paper reports no such baseline.
3. As released, Extreme recall is 0.97 for **every** model and for persistence: the paper's 0.95 reflects the swapped
   readings carried from one reading to the next, not a learned warning.
4. Corrected, the true Extreme tier (1.3 %) is not predictable from the previous reading (recall ≤ 0.14).
5. **What the models do add (corrected data):** for the alert "High or Extreme at the next reading", XGBoost keeps the
   same recall as persistence (0.922 vs 0.925) with fewer false alarms (precision 0.953 vs 0.913) and a risk probability
   (AUC 0.964) that can grade warnings.
6. Weather at the site (temperature, humidity, sun, wind) does not improve the prediction (the tiers are built from
   physiology only, and most readings are from November).

| Corrected data, history features | Macro-F1 | Alert recall | Alert precision | Alert AUC |
|---|---|---|---|---|
| Persistence (baseline) | **0.726** | **0.925** | 0.913 | – |
| XGBoost (chosen) | 0.716 | 0.922 | **0.953** | **0.964** |
| Random Forest | 0.716 | 0.922 | 0.953 | 0.964 |
| CatBoost | 0.723 | 0.926 | 0.872 | 0.961 |
| LightGBM | 0.716 | 0.922 | 0.936 | 0.960 |
| MLP | 0.714 | 0.919 | 0.951 | 0.960 |
| Logistic Regression | 0.680 | 0.935 | 0.667 | 0.962 |

**Limits:** tiers are proxies computed from the same signals, not clinical outcomes; 23 workers, no demographics; wrist
blood pressure and SpO₂ are rough; "body temperature" averages 35.8 °C (wrist, not core), so heat strain itself is not
measured well.

## The paper's own protocols on the released data (`engine/worker/compare_paper.py`, `paper_comparison.json`)

Same features as the paper's code (five raw signals + clinical scores), same models and settings (XGBoost Table 8).

**Protocol 1, chronological next-step forecast (paper Table 13):** first 60 % of readings in time to train, last 20 % to
test, next reading at any gap. As released, the test block (from 2023-11-19) is 30 % "Extreme" (swapped pressures);
corrected (from 2024-01-18) it is 0.7 % Extreme.

| | Paper: accuracy / macro-F1 / Extreme recall | As released | Corrected |
|---|---|---|---|
| XGBoost | 0.654 / 0.700 / 0.951 | 0.706 / 0.654 / 0.963 | 0.940 / 0.707 / 0.000 |
| Random Forest | 0.639 / 0.685 / 0.947 | 0.674 / 0.640 / 0.960 | 0.934 / 0.702 / 0.000 |
| Logistic Regression | 0.712 / 0.750 / 0.952 | 0.694 / 0.655 / 0.963 | 0.940 / 0.707 / 0.000 |
| SVM (linear) | 0.678 / 0.722 / 0.952 | 0.608 / 0.487 / 0.963 | 0.936 / 0.703 / 0.000 |
| **Persistence (not in the paper)** | – | **0.693 / 0.661 / 0.963** | **0.933 / 0.704 / 0.000** |

**Protocol 2, leave-one-worker-out (paper Table 12):** per-worker mean ± std.

| | Paper: macro-F1 / Extreme recall | As released | Corrected |
|---|---|---|---|
| XGBoost | 0.538 ± 0.117 / 0.546 ± 0.258 | 0.604 ± 0.127 / 0.884 ± 0.126 | 0.645 ± 0.135 / 0.000 |
| Random Forest | 0.539 ± 0.117 / 0.546 ± 0.258 | 0.581 ± 0.111 / 0.882 ± 0.125 | 0.640 ± 0.133 / 0.000 |
| Logistic Regression | 0.537 ± 0.117 / 0.546 ± 0.258 | 0.605 ± 0.134 / 0.884 ± 0.126 | 0.645 ± 0.135 / 0.000 |
| **Persistence (not in the paper)** | – | **0.611 ± 0.115 / 0.884 ± 0.126** | **0.649 ± 0.136 / 0.039 ± 0.078** |

Reading: with the released files (2 of the paper's 5) the paper's Extreme recall is reproduced or exceeded, and so is it
by persistence, which matches or beats every model in both protocols. After correcting the swapped pressures, Extreme
readings are 1.3 % and no protocol predicts them; accuracy rises to 0.93–0.94 only because the corrected 2024 test block
is easy (mostly Low, few workers).

## Ullah & Khan (arXiv 2604.19559, 2026) attention-LSTM adapted to our data (`engine/worker/compare_lstm.py`, `lstm_comparison.json`)

Their models (LSTM and attention-LSTM: Adam 1e-3, batch 64, dropout 0.3, early stopping) on sequences of the last 8
readings (five wristband signals + clinical scores; our data has no HRV, Garmin stress or respiration). Same task and
19 786 samples as above (corrected data). Their protocol (random 80:20 split) and leave-one-worker-out.

| | Random 80:20 (their protocol): accuracy / macro-F1 / alert precision / AUC | Leave-one-worker-out |
|---|---|---|
| Persistence (baseline) | 0.946 / 0.724 / 0.917 / – | 0.944 / 0.726 / 0.913 / – |
| LSTM (their baseline) | 0.955 / 0.717 / 0.956 / 0.965 | 0.953 / 0.714 / 0.951 / 0.962 |
| Attention-LSTM (their model) | 0.955 / 0.717 / 0.955 / 0.966 | 0.952 / 0.714 / 0.948 / 0.962 |
| **XGBoost (chosen)** | **0.956 / 0.728 / 0.956 / 0.966** | **0.954 / 0.716 / 0.953 / 0.964** |

Reading: "95 % accuracy" is what persistence already reaches on such data (0.944–0.946), so accuracy without that
baseline is no evidence of early warning. Attention adds nothing over the plain LSTM here, and neither beats XGBoost,
which trains in seconds instead of minutes. Their random split did not inflate results much on this task; the larger
issue in their paper (the Garmin stress level is both an input and the source of the label) cannot be tested without
their data, which is available only on request.

## Heat-risk forecast: core temperature in 15 min (`engine/worker/heat_model.py`, `heat_model.json`)

Neither wristband dataset above has heat strain (the Mou et al. readings never reach PSI 5 or an estimated core of
38 °C), so the forecast is trained on **PROSPIE** (Loughborough University, CC BY-NC 4.0, doi:10.17028/rd.lboro.26076577):
40 people, 155 trials of work and rest in 25–40 °C (WBGT 21–32 °C), permeable or impermeable clothing, with or without
sun, one row per minute with **measured rectal core temperature**; 22 people / 100 trials have heart rate most of the time.

Inputs: heart rate and its recent trend, ECTemp core estimate and trend, wrist (lower-arm) skin temperature and trend,
and from the dashboard the WBGT, sun and clothing. No trial clock (a shift is longer than any trial). WBGT per minute
from the measured climate (rest was often outside the chamber at ~23 °C), calibrated per condition to the stated WBGT.
Validation: 10 outer folds grouped by participant; model settings and the alert threshold chosen on 3 inner folds of the
training participants only; heart rate and wrist skin read every 6 min as on site.

| | RMSE core in 15 min | Per person (median / worst) | AUC | Alert recall / precision | Trials reaching 38.5 °C (31): in time / after / missed | Never-reaching trials alerted (69) |
|---|---|---|---|---|---|---|
| ECTemp (heart rate only) | 0.48 °C | 0.47 / 0.69 | 0.826 | 0.27 / 0.52 | 11 / 8 / 12 | 9 |
| ECTemp + 15-min trend | 0.50 °C | 0.47 / 0.64 | 0.826 | 0.54 / 0.41 | 25 / 3 / 3 | 31 |
| Ridge, wristband + site | 0.31 °C | 0.30 / 0.44 | 0.891 | 0.72 / 0.45 | 27 / 2 / 2 | 32 |
| XGBoost, wristband only (fallback) | 0.32 °C | 0.31 / 0.46 | 0.858 | 0.68 / 0.40 | 29 / 1 / 1 | 38 |
| **XGBoost, wristband + site (used)** | **0.31 °C (±0.60)** | **0.27 / 0.48** | **0.894** | **0.74 / 0.47** | **28 (median 18.5 min ahead) / 1 / 2** | 34 |

Alert thresholds chosen inside the folds: 38.25–38.35 °C (final models: 38.35 site, 38.25 wristband only). Calibration:
forecast and measured agree within 0.05 °C up to 38.6 °C; above 38.8 °C the forecast is too high (safe side). Watch at a
forecast of 38.0 °C warns 30 of 31 trials in time (median 26 min ahead) but fires in 63 of 69 others: a soft level.
Many "never-reaching" trials still reached 38.0–38.4 °C, above the 38.0 °C margin for unacclimatised workers.

**Levels in the Workers tab** (with Davey et al. 2021, Eur J Appl Physiol 121:1701, on the same trials: an absolute PSI
does not separate people who reach their tolerance limit; a PSI rising faster than 0.09/min does): Watch = forecast
≥ 38.0 °C or PSI ≥ 5; Act = forecast ≥ the tuned threshold, estimated core ≥ 38.5 °C, or PSI rising ≥ 0.09/min over 12 min;
Urgent = estimated or forecast core ≥ 39.0 °C.

**Limits:** treadmill work in a climate chamber, young volunteers, chest or finger heart-rate sensors (better than a
wrist); wrist skin temperature under a sleeve vs an exposed wristband; re-validate on site data when available.

## Field readiness (`engine/worker/field_tests.py`, `field_tests.json`)

No public raw field dataset with measured core temperature was found in public sources. What could be tested now:

**Real construction-site wristbands without heat** (Mou et al., 21 454 readings, 23 workers, real gaps and noise): the
forecast gives **no Act or Urgent alert**, Watch in 0.17 % of readings, highest forecast 38.2 °C (median 37.6 °C).

**Field conditions on PROSPIE** (measured core temperature, models trained per participant fold, final settings):

| Condition | Forecast available | RMSE | AUC | Trials reaching 38.5 °C (31): in time / missed | Never-reaching trials alerted (69) |
|---|---|---|---|---|---|
| As deployed (reading held ≤ 10 min) | 99.8 % | 0.31 °C | 0.893 | 24 / 2 | 30 |
| Wrist heart-rate error ±5 bpm | 99.8 % | 0.31 °C | 0.888 | 26 / 2 | 32 |
| 20 % of readings lost | 91 % | 0.31 °C | 0.895 | 23 / 2 | 32 |
| 30-min network outage | 75 % | 0.29 °C | 0.904 | 23 / 3 | 34 |
| No skin sensor | 99.8 % | 0.34 °C | 0.860 | 27 / 2 | 43 |

**Safe fallback:** a worker whose wristband has been silent for more than 10 min is shown "No signal" at Watch or
above (never OK), with "follow this zone's heat rules (work/rest and water) and check on the worker in person".
