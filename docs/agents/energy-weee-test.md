# Can a wristband estimate effort (M)? Test on the WEEE dataset

7 November 2026. Code: `engine/workload/energy_weee.py`. Results: `docs/agents/energy_weee_results.json`.

## Why this test

**The problem:** effort (M, metabolic rate: the heat the body makes while working, in watts) sets the NIOSH heat
limit (RAL or REL). If M comes from heart rate, heat itself raises the heart rate (about 30–33 beats per minute per
°C of core temperature). M then looks higher than it is, and the heat is counted twice: once in the WBGT, once
through the heart rate. A movement sensor (IMU: accelerometer and gyroscope) does not react to heat.

**The question:** how close do movement alone, heart rate alone, and both together get to the measured effort?

## Words used

| Word | Meaning |
|---|---|
| **M (W)** | Effort: heat the body makes while working. |
| **Measured M (reference)** | Oxygen breathed in, measured by a gas analyser on a face mask (VO2 Master) × 20.1 J per mL ÷ 60. The standard way to measure effort. |
| **Movement (IMU)** | Accelerometer on the wrist (Empatica E4, 32 readings per second) and on the chest (Zephyr strap). |
| **Heart rate, wrist** | From a light sensor under the wristband (like a smartwatch). |
| **Heart rate, chest** | From an electrical chest strap (ECG): more reliable while moving. |
| **XGBoost** | A machine-learning model made of many small decision trees; it learns from examples. |
| **Leave one person out** | The model is trained on 16 people and tested on the 17th, 17 times. It always predicts a person it has never seen, as on a new site. |
| **MAE (W)** | Mean absolute error: on average, how many watts the estimate is off. |
| **p** | The chance of seeing a difference this big by luck. Below 0.05 it is usually treated as real. |

## Data

WEEE (Gashi et al. 2022, *Scientific Data* 9:537; CC BY 4.0, commercial use allowed; doi:10.5281/zenodo.6420886).

- **People:** 17 adults, aged 23–41, 12 men and 5 women.
- **Protocol:** 30 min in a lab: sit 5 min, stand 5 min, cycle at 2 speeds, run at 2 speeds.
- **Windows:** 602 windows of 30 s, starting 60 s after each activity began (oxygen uptake lags a change of
  effort). Windows without valid oxygen readings were dropped (the notes list lost data for P03, P06, P14, P16).

| Activity | Measured M, mean |
|---|---|
| Sit | 71 W |
| Stand | 76 W |
| Cycle, speed 1 | 205 W |
| Cycle, speed 2 | 342 W |
| Run, speed 1 | 420 W |
| Run, speed 2 | 487 W |

## What each model uses

All models also get age, sex, height and weight.

| Model | Inputs | Who does the job |
|---|---|---|
| 1. Movement, wrist | Wrist accelerometer: intensity, spread, rhythm (steps or pedalling per minute) | ML (XGBoost) |
| 1b. Movement, wrist + chest | + chest strap movement | ML |
| 2. Heart rate, wrist | Wrist heart rate, the person's sitting heart rate, % of heart-rate reserve | ML |
| 2b. Heart rate, chest | Same, from the chest strap | ML |
| 3. Movement + heart rate, wrist | 1 + 2 | ML |
| 3b. Movement + heart rate, chest | 1b + 2b | ML |
| ISO 8996 formula | Heart-rate method (Malchaire et al. 2017), HR0 = the person's sitting heart rate | Rules (no training) |
| Activity table | The dataset's Compendium MET value for the known activity × weight | Rules (no training) |

## Results (people the model never saw)

| Model | MAE | Sit / stand | Cycling | Running |
|---|---|---|---|---|
| 1. Movement, wrist | **79 W** (38 %) | 21 / 28 W | 79 / 115 W | 117 / 170 W |
| 1b. Movement, wrist + chest | **70 W** (28 %) | 11 / 14 W | 59 / 114 W | 116 / 169 W |
| 2. Heart rate, wrist | 109 W (67 %) | 58 / 86 W | 82 / 123 W | 175 / 193 W |
| 2b. Heart rate, chest | 84 W (46 %) | 25 / 59 W | 77 / 108 W | 125 / 164 W |
| 3. Movement + heart rate, wrist | 69 W (35 %) | 18 / 31 W | 69 / 100 W | 113 / 129 W |
| 3b. Movement + heart rate, chest | **62 W** (27 %) | 10 / 15 W | 62 / 96 W | 100 / 154 W |
| ISO 8996 formula, wrist heart rate | 96 W (60 %) | 47 / 87 W | 65 / 96 W | 164 / 186 W |
| ISO 8996 formula, chest heart rate | 102 W (63 %) | 45 / 94 W | 65 / 111 W | 150 / 238 W |
| Activity table (dataset's MET labels) | 467 W (201 %) | 13 / 26 W | 773 / 988 W | 359 / 680 W |

The % is the mean error relative to measured M. It is large at sit/stand because those values are small.

**Person by person** (17 people; is the gap real or luck?):

| Comparison | Mean error per person | Better for | p |
|---|---|---|---|
| Wrist heart rate (2) vs wrist movement (1) | 110 → 76 W | movement for 15 of 17 | **0.0002 (real)** |
| Chest heart rate (2b) vs wrist + chest movement (1b) | 80 → 69 W | movement for 11 of 17 | 0.13 (not proven) |
| Wrist movement (1) vs + wrist heart rate (3) | 76 → 69 W | combined for 11 of 17 | 0.19 (not proven) |
| Wrist + chest movement (1b) vs + chest heart rate (3b) | 69 → 61 W | combined for 12 of 17 | **0.016 (real)** |
| Wrist movement (1) vs + chest movement (1b) | 76 → 69 W | chest added for 12 of 17 | 0.051 (borderline) |

## What it means

1. **Movement alone beats heart rate alone.** Wrist movement is clearly better than wrist heart rate, and better
   than the ISO 8996 heart-rate formula (79 W against 96–102 W). It also does not react to heat.
2. **Heart rate adds a little, only from a good sensor.** Chest-strap heart rate on top of movement brings the
   error from 69 to 61 W (a real gain). Wrist light-sensor heart rate adds no proven gain: it is noisy while moving
   (the dataset notes poor heart rate during running).
3. **A second movement sensor helps.** Chest movement on top of the wrist: 76 → 69 W (borderline). Leg work
   (cycling here; climbing, squatting and carrying on a site) is poorly seen from the wrist.
4. **Generic activity tables can be far off.** The dataset's Compendium labels (10–16 MET for its cycling) were
   3–5× the measured effort. A table value says what an activity *usually* costs, not what this person is doing.
   A camera's activity alone is therefore weak for M; measured movement places the worker within the range.
5. **The errors are still large at high effort** (about 100–170 W while running). Movement-only is a good base,
   not yet an accurate M.

## Published speed formulas against the gas analyser (treadmill windows)

The formulas take treadmill speed and body weight, assume level ground and no load, and are picked by speed
(walking below 7.2 km/h):
- **ACSM** walking: VO2 = 3.5 + 0.1 v; running: VO2 = 3.5 + 0.2 v (v in m/min).
- **Pandolf 1977** with no load, walking only.

| Gait (windows) | ACSM | Pandolf | Wrist movement model | Wrist + chest movement + chest heart rate |
|---|---|---|---|---|
| Walking (113) | 130 W (bias −74 W) | 129 W (bias −8 W) | 130 W | 109 W |
| Running (30) | 236 W (bias +236 W) | — | 141 W | 139 W |

**Not conclusive.** Most people measured about 400–530 W while walking at 4–5 km/h, up to twice what the formulas
give. Sitting values look normal (about 1 W/kg), so the analyser seems fine at rest. The likely cause is a treadmill
slope, but WEEE records neither the slope nor whether people walked or jogged. The fast-running data is cut short
(1–4 windows for several people). A fair test of the speed and load formulas needs a protocol with known slope, gait
and load: the gas-analyser benchmark in `agent1-workload.md`, section 8.

## Limits

- **No heat in this lab.** Heart rate here mostly reflects work. On a hot site, heart-rate models will overestimate
  M more, so the advantage of movement should grow. Not tested here.
- **No construction tasks.** Only sitting, standing, cycling and running: no lifting, carrying, shovelling or
  climbing, and no load. Results on site may differ.
- **17 young, healthy adults, 30 min each.** Small, and not construction workers.
- **Steady efforts only.** Windows start 60 s after each change, because oxygen uptake lags; site work changes
  every few seconds.

**Next step to reach an accurate M:** our own recordings of workers doing site tasks in heat, with a portable gas
analyser (e.g. COSMED K5), our wristband (raw 3-axis movement at 25 Hz or more), and the cameras.
