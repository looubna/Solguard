# Can insoles give the load and the effort (M)? Test on loaded, uphill walking

7 November 2026. Code: `engine/workload/energy_slade.py`. Results: `docs/agents/energy_slade_results.json`.

## Words used

| Word | Meaning |
|---|---|
| **M (W)** | Effort: the heat the body makes while working. It sets the NIOSH heat limit (RAL/REL). |
| **Measured M (reference)** | Oxygen breathed in, measured by a gas analyser (COSMED Quark b2). The standard way to measure effort. |
| **Foot force** | The up-and-down force under each foot (newtons). It is what a smart insole measures. |
| **Pandolf formula** | Published formula (Pandolf, Givoni & Goldman 1977) for walking with a load: body weight, load, speed and slope → M. |
| **Leave one person out** | A trained model is tested only on people it has never seen, one at a time, as on a new site. |
| **MAE** | Mean absolute error: on average, how far off the estimate is. |
| **p** | The chance that a difference this big is luck. Below 0.05 it is usually treated as real. |

## Data

Slade et al. 2019 (*J NeuroEng Rehabil* 16:67), data published at github.com/pslade2/EnergyExpenditureEstimation. The
recordings come from Silder, Delp & Besier 2013 (*J Biomech* 46:2522) and Silder et al. 2012.

- **People and conditions:** 13 people, each walking 5 min with a weighted vest of **0, 10, 20 and 30 % of body
  weight** (0 to 28 kg), on slopes of **0, 5 and 10 %**. That is 12 conditions each, 156 in total. Measured M
  ranged 183–892 W.
- **Speed:** each person walked at their own preferred speed (men 1.28 ± 0.07, women 1.30 ± 0.10 m/s). The
  individual speeds are not in the data, so Pandolf uses 1.29 m/s for everyone.
- **Foot force:** from a force-measuring treadmill, not from insoles. Only the up-and-down force is used, because
  that is what insoles measure. Body weight is worked out from the data: 49–94 kg, mean 70 kg.

## Result 1: insole force gives the load weight

Load = average foot force ÷ g − body weight.

| Vest | Error |
|---|---|
| 0 % of body weight | 0.5 kg |
| 10 % | 0.8 kg |
| 20 % | 1.2 kg |
| 30 % | 1.0 kg |
| **All** | **0.86 kg** (loads 0–28 kg) |

## Result 2: effort (M) against the gas analyser

| Method | Who does the job | MAE | Error % | 0 % slope | 5 % | 10 % |
|---|---|---|---|---|---|---|
| A. Pandolf, true load + slope | Formula | 61 W | 12.9 % | 44 W | 52 W | 88 W |
| A2. Pandolf, **load from foot force** + slope | Formula | 62 W | 13.0 % | 45 W | 52 W | 88 W |
| B. Foot force only | ML (trained) | 121 W | 27.8 % | 112 W | 126 W | 124 W |
| C. Foot force + slope | ML (linear) | 58 W | 13.3 % | 59 W | 51 W | 64 W |
| C2. Foot force + slope | ML (XGBoost) | **51 W** | **10.9 %** | 47 W | 44 W | 62 W |
| D. Pandolf (load from force) + learned correction | Formula + ML | 53 W | 12.1 % | 48 W | 50 W | 63 W |

Slade's own neural network (foot forces, new people) reported 11.5 %, consistent with these numbers.

**Person by person (13 people):**

| Comparison | Mean error per person | Better for | p |
|---|---|---|---|
| Pandolf true load vs load from foot force | 61 → 62 W | 7 of 13 | 0.70: **the same** |
| Foot force alone vs + slope | 121 → 58 W | 11 of 13 | **0.006: slope is essential** |
| Pandolf vs Pandolf + correction | 61 → 53 W | 9 of 13 | 0.25: not proven |
| Pandolf vs foot force + slope (XGBoost) | 61 → 51 W | 8 of 13 | 0.09: not proven |

## What it means for SOLGUARD

1. **Insoles solve the load problem.** The load came within about 1 kg, and Pandolf with the measured load was as
   good as with the true load. That was the biggest unknown for the camera and the wrist.
2. **Slope is essential.** Force alone is off by 121 W; with the slope, 51–58 W. On site the slope comes from the
   3D site model (DSM) at the worker's position, which we already have.
3. **About 11–13 % error.** That is within the 10–15 % target (ISO 8996 level 3), for walking with a load. A
   ±12 % error in M moves RAL by about 0.7 °C and REL by about 0.6 °C.
4. **Pandolf gets worse on steep slopes** (88 W at 10 %). A small correction learned from gas-analyser data helps
   there (63 W).

## Limits

- **Force plates, not insoles.** Real insoles are noisier: Moticon read 13–34 % lower than force plates in one
  study. The 0.86 kg is a best case; it must be repeated with real insoles.
- **Walking only, vest load only.** No lifting, shovelling or hand-carried loads (which shift balance), and no stairs.
- **Speed assumed** (1.29 m/s for all), which adds error to Pandolf. On site, speed comes from the camera or IMU.
- **13 young lab volunteers, 5-min steady trials, cool lab.**

**Next:** the gas-analyser benchmark on site tasks with real insoles (`agent1-workload.md`, section 8).
