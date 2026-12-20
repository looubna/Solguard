# SOLGUARD effort (M): tests, benchmark plan and backup methods

7 November 2026. One place for every effort test run so far, how the final method will be benchmarked against a
gas analyser, and the backup method for each site activity (including lifting, shovelling and hand tools).

**Hardware rule:** each worker wears **one wristband** (with a movement sensor, IMU, inside). The site has
**cameras** (Agent 1, with the pose model) and the **3D site model** (drone survey). No other devices.

## Words used

| Word | Meaning |
|---|---|
| **M (W)** | Effort: the heat the body makes while working. It sets the NIOSH heat limit: RAL (not used to heat) = 59.9 − 14.1·log10 M; REL (used to heat) = 56.7 − 11.5·log10 M, in °C WBGT. |
| **Gas analyser** | A mask that measures the oxygen breathed in. The standard way to measure M (ISO 8996 level 4, about 5 % error). It is the reference in every test. |
| **IMU** | Movement sensor (accelerometer, sometimes a gyroscope) inside the wristband. |
| **Pose model** | Finds the body joints in each video frame (RTMPose in Agent 1). Gives body angles, lift heights, bending. |
| **Camera speed** | How fast the worker moves on the ground, from the camera track on the site map. |
| **Terrain model (DTM)** | Ground height from the drone survey, without buildings or piles. Gives the slope where the worker walks. |
| **Trained model (ML)** | A model that learned from examples (here XGBoost: many small decision trees). |
| **Formula** | A published equation from lab studies; it needs no training on our data. |
| **Activity table** | The 2024 Compendium of Physical Activities: typical effort of each job, as a range (in MET; 1 MET ≈ 1.16 W per kg of body mass). |
| **Leave one person out** | The model is always tested on a person it has never seen, as on a new site. |
| **Leave one task out** | A whole kind of task is also hidden from training, as a new task on a site. |
| **MAE / error %** | On average, how far an estimate is from the gas analyser, in watts or percent. |
| **p** | The chance that a difference this big is luck. Below 0.05 it is usually treated as real. |

**What an error in M does to the limit:** ±10 % in M moves RAL by about 0.6 °C and REL by about 0.5 °C; ±20 % moves
them by about 1.1 °C and 0.9 °C. The target is 10–15 % (ISO 8996 level 3).

## 1. Summary of all tests

| # | Test | Data (public) | Inputs | Best result (new people) | Main lesson |
|---|---|---|---|---|---|
| 1 | Wristband vs heart rate | WEEE, 17 people, gas analyser | Wrist IMU; heart rate (wrist, chest) | Wrist IMU 79 W (38 %); wrist heart rate 109 W | Movement beats heart rate; heart rate is also inflated by heat, so it is not used for M |
| 2 | Published speed formulas | WEEE treadmill windows | Treadmill speed, body mass | Not conclusive | WEEE did not record the treadmill slope |
| 3 | Foot force (what an insole measures) | Slade 2019, 13 people, 0–28 kg vest, 0–10 % slope | Foot force, slope | Load within 0.86 kg; M 51 W (10.9 %) | Slope is essential; insoles would solve the load. Not used now (one device only) |
| 4 | **Camera + pose** | Slade 2021, 13 people, 11 tasks | Hip/knee angles as a camera sees them, camera speed | **47 W (10.0 %)** | **Pose + speed gives about 10 %, as good as real leg sensors (12 %)** |
| 5 | Wristband + camera | WEEE | Wrist IMU + camera activity and speed | 77 W (33 %) | The wrist adds little where the camera already sees the task; errors come from what neither can see |

Details of each test are in sections 2–6. Code: `engine/workload/energy_*.py`. Results: `docs/agents/energy_*_results.json`.

## 2. Test 1: wristband vs heart rate (WEEE)

Gashi et al. 2022 (*Scientific Data* 9:537, CC BY 4.0). 17 adults: sit, stand, cycle at 2 resistances, treadmill at
2 speeds. Gas analyser: VO2 Master. Wristband: Empatica E4. Chest strap: Zephyr. 30-s windows. XGBoost, leave one
person out.

| Inputs | Error | Who does the job |
|---|---|---|
| Wrist movement | 79 W (38 %) | ML |
| Wrist + chest movement | 70 W (28 %) | ML |
| Wrist heart rate | 109 W (67 %) | ML |
| Chest heart rate | 84 W (46 %) | ML |
| Wrist movement + wrist heart rate | 69 W (35 %) | ML |
| Wrist + chest movement + chest heart rate | 62 W (27 %) | ML |
| ISO 8996 heart-rate formula (wrist / chest) | 96 / 102 W | Formula |
| Activity table labels from the dataset | 467 W (201 %) | Rules |

- Wrist movement beats wrist heart rate for 15 of 17 people (p = 0.0002).
- Heart rate rises with body heat (about 30–33 beats per minute per °C), so on a hot site it overestimates M and
  counts the heat twice. **Heart rate stays in Agent 3** (anomalies, 15-min forecast, strain score), not in M.

## 3. Test 2: published speed formulas (WEEE)

ACSM and Pandolf formulas from treadmill speed and body mass: 130 W error for walking; not conclusive, because most
people measured up to twice the formula values, probably due to an unrecorded treadmill slope. A fair test needs
known slope and speed: test 4 and the benchmark (section 7).

## 4. Test 3: foot force, what an insole measures (Slade 2019)

Slade et al. 2019 (*J NeuroEng Rehabil* 16:67); data from Silder et al. 2012–2013. 13 people walking with a vest of
0–30 % of body weight (0–28 kg) on 0, 5 and 10 % slopes; gas analyser (COSMED Quark b2).

| Method | Error |
|---|---|
| Load from foot force | 0.86 kg |
| Pandolf formula, true load + slope | 61 W (12.9 %) |
| Pandolf formula, load from foot force + slope | 62 W (13.0 %) |
| Foot force only (ML) | 121 W (27.8 %) |
| Foot force + slope (ML) | 51 W (10.9 %) |

Slope is essential (p = 0.006). Kept on file for a possible later insole option; **not part of the design now**.

## 5. Test 4: camera + pose (Slade 2021)

Slade et al. 2021 (*Nature Communications* 12:4312; simtk.org/projects/energy-est, MIT use agreement). 13 people,
5 min per task: walking and running 0.75–3.25 m/s, sideways and backwards walking, hopping, walking with a vest of
+10 % and +20 % of body weight. Gas analyser: COSMED Quark CPET.

**Correction (7 November 2026, later the same day):** the first run of this test added the camera's angle error in degrees to angles the dataset stores in radians, so the "pose only" result (35 %) and the noise test were wrong. The test was rerun with degrees and with the angles a camera can give (hip and knee, unsigned; the camera's 17-point skeleton has no toes, so no ankle angle). The numbers below are the corrected ones. The pose + speed result barely changed (9.8 → 10.0 %).

**Camera simulated from the data:** hip and knee angles (degrees, unsigned as a 2D camera measures them; no ankle: the
camera's skeleton has no toes) cut to 10 frames per second (Agent 1's rate), random
error of 5° (also 0° and 10°), then smoothed; speed with 10 % random error. The data's insoles, chest sensor and
muscle sensors were **not** used.

| Method | Error | Walking | Running | Loaded | Sideways | Backwards | Hopping |
|---|---|---|---|---|---|---|---|
| Formula from camera speed (Pandolf / ACSM) | 96 W (25 %) | 19 % | 7 % | 20 % | 38 % | 45 % | 72 % |
| Pose only | 51 W (10.8 %) | 11 % | 10 % | 9 % | 11 % | 14 % | 12 % |
| **Pose + camera speed (ML)** | **47 W (10.0 %)** | **10 %** | **9 %** | **8 %** | **11 %** | **12 %** | **14 %** |
| Real leg sensors, for comparison | 57 W (12.1 %) | 11 % | 11 % | 13 % | 20 % | 14 % | 7 % |

- Pose + speed beat the formula for all 13 people (p = 0.0002) and pose alone for 11 of 13 (p = 0.048); vs real leg
  sensors 47 vs 57 W (p = 0.14).
- Camera angle error hardly matters: pose + speed 10.0 / 10.0 / 9.9 % at 0 / 5 / 10°; pose alone 11.2 / 10.8 / 10.8 %.
- **Load:** the vest raised M by only 6–7 % (17–21 W). The camera could not tell 0/10/20 % load apart (33 %, chance
  33 %), but loaded walking still had 8 % error.
- **Tasks never seen in training:** loaded walking 8 %, sideways 11 %, backwards 18 %, hopping 35 %, running 46 %
  (all too low). **The trained model is only reliable for tasks like those it learned. This is why each activity
  needs a backup method (section 8).**

## 6. Test 5: wristband + camera (WEEE)

Wristband movement only (no heart rate); camera simulated as the recognised activity (it cannot see the cycling
resistance) plus treadmill speed with 10 % error; WEEE has no video, so no pose.

| Method | Error | Sit / stand | Cycle 1 / 2 | Treadmill 1 / 2 |
|---|---|---|---|---|
| Wrist IMU only | 79 W (38 %) | 21 / 28 W | 79 / 115 W | 117 / 170 W |
| Camera only | 77 W (33 %) | 14 / 14 W | 92 / 133 W | 101 / 142 W |
| Wrist IMU + camera | 77 W (33 %) | 16 / 19 W | 72 / 113 W | 128 / 176 W |

No proven gain either way (p = 0.96 and 0.28). The errors come from what neither sees (cycling resistance, treadmill
slope). On a site, the equivalent unknowns are heavy loads and tool resistance.

## 7. Benchmark against a gas analyser (planned site study)

No public dataset has construction tasks with a gas analyser. The method must be benchmarked on our own recordings.

- **Reference:** portable gas analyser on a face mask (e.g. COSMED K5 or VO2 Master), ISO 8996 level 4.
- **Recorded at the same time, on one clock:** the site cameras and our wristband (raw 3-axis movement; at about
  100 readings per second or more if possible, so tool vibration is visible), plus heart rate for Agent 3.
- **Workers:** 20–40 workers, consent and ethics approval, a university or occupational-health partner.

**Tasks (each 4–6 min, steady, plus mixed sequences):**

| Group | Tasks | What is varied (known values) |
|---|---|---|
| Walking / carrying | walking, carrying in the hands and on the shoulder | speed, slope (measured), load 0 / 10 / 20 / 25 kg |
| **Lifting / lowering** | floor to waist, waist to shoulder, lowering | load, lifts per minute, start and end heights, bent-back vs bent-knee |
| **Shovelling / digging** | shovelling sand or gravel, digging | strokes per minute, throw height, material |
| **Hand tools** | hammering, drilling, grinding, jackhammer, rebar tying, trowelling | tool type, posture (floor, waist, overhead) |
| Other | climbing a ladder or stairs, pushing a wheelbarrow, standing, rest | rate, load |
| Heat | the same tasks in warm conditions | WBGT |

- **Methods compared, minute by minute, on the same workers:**
  1. trained model: camera + pose + wristband IMU;
  2. backup formulas (section 8), with and without the material catalogue;
  3. activity table only (today's rules);
  4. wristband IMU only (camera blocked);
  5. ISO 8996 heart-rate formula, to show how much heat inflates it.
- **Measures:** MAE and bias (W); Bland–Altman limits of agreement (the range 95 % of errors fall in); error per task,
  load and heat level; the resulting error in RAL/REL (°C), which is what matters for the flag.
- **Fair test:** leave one person out, leave one task out, and a second site if possible.
- **Pass rule:** within 10–15 % of the gas analyser for each task group, and better than the methods below it. A task
  group that does not pass keeps the backup formula and shows "estimated" in the output.
- **Afterwards:** the recordings retrain the model so it covers lifting, shovelling and hand tools (test 4 showed
  that a model fails on tasks it never learned).

## 8. Backup methods for each activity

Every minute, the engine picks the first method that applies:

1. **Trained model** (camera + pose + wristband IMU): used only when the task is one it was trained and benchmarked
   on, and the camera sees the worker well enough.
2. **Backup formula for the activity** (table below): published equations fed by the camera, the pose model, the
   wristband IMU and the terrain model.
3. **Activity table only** (2024 Compendium range, placed by measured movement): when the activity is known but the
   formula's inputs are missing.
4. **Wristband IMU only** (when the camera cannot see the worker): the wrist model from test 1, marked "lower
   confidence".

Each minute's output says which method was used, so a supervisor can see when M is a backup estimate.

| Activity | Backup formula | Inputs (camera / pose / wristband / site model) | Known accuracy of the formula |
|---|---|---|---|
| Walking, carrying | **Pandolf 1977** | body mass (register), camera speed, slope (terrain model), load (see below) | 12.9 % on loaded uphill walking (test 3) |
| **Lifting, lowering** | **Garg 1978** (posture + energy per lift × lifts per minute) | lift start and end heights (pose + site plane), lifts per minute (pose + wrist), bent-back or bent-knee (pose), body mass, sex, load (see below) | r = 0.95, 10.2 % spread on 48 industrial jobs (Garg et al. 1978), when the load is known |
| **Shovelling, digging** | **Compendium shovelling and digging range**, 5.0–8.8 MET, placed by stroke rate (wrist) and trunk bending (pose), never below Garg's "standing bent" posture value | stroke rate (wrist IMU rhythm), trunk bending (pose), body mass | Activity table level (ISO 8996 level 2, about ±20 %) until benchmarked |
| **Hand tools** | **Compendium tool range by tool type**: light hand tools 2.5, welding 3.3, moderate carpentry 4.3, heavy power tools (jackhammer, drill) 6.3 MET; placed by wrist intensity; posture rule (overhead or bent) | tool type (camera object detection + wrist vibration), arm intensity (wrist IMU), posture (pose), body mass | About ±20 % until benchmarked. ISO 8996 Annex B (body segment × intensity × posture) as a cross-check, once the standard is purchased |
| Climbing | Compendium climbing 5.0–8.0 MET, placed by step rate (pose / wrist) | step rate, body mass | About ±20 % |
| Standing, idle, machine operation | Compendium 1.3–3.0 MET | pose, body mass | About ±20 % |

### Garg 1978 elements used (kcal; 1 kcal/min = 69.8 W)

Checked against the reprint in NASA Technical Memorandum 19880005485 (Table 2, "selected elements from Garg 1978").

```
Posture (kcal/min):   standing 0.024·BW    standing bent 0.028·BW    sitting 0.023·BW
Stoop lift (per lift):  0.01·{0.325·BW·(0.81 − H1) + [1.41·L + 0.76·S·L]·(H2 − H1)}
Stoop lower (per lower): 0.01·{0.268·BW·(0.81 − H1) + 0.675·L·(H2 − H1) + 0.522·S·(0.81 − H1)}
Carrying at waist (kcal over t min): 0.01·{68 + 2.54·BW·V² + 4.08·L·V² + 4.62·L + 0.379·(L + BW)·G·V}·t
BW body mass (kg), L load (kg), H1/H2 start/end height (m), S sex (male 1, female 0), V speed (m/s), G slope (%)
M = posture + Σ (energy per lift × lifts per minute)
```

The bent-knee (squat) and arm-lift equations must be taken from the original paper before use; until then a
bent-knee lift uses the stoop equation (the full paper is needed: *AIHA Journal* 39:661–674).

**Worked example:** a 75 kg man lifts from 0.10 m to 0.80 m, 6 times per minute, bent back.
Posture 0.028 × 75 = 2.10 kcal/min; body part of each lift 0.01 × 0.325 × 75 × 0.71 = 0.173 kcal.
With no load: 2.10 + 6 × 0.173 = 3.14 kcal/min = **219 W**. With a 10 kg load: + 6 × 0.01 × (14.1 + 7.6) × 0.70
= +0.91 kcal/min → **283 W**. The load matters, so the formula needs it.

### Where the load comes from (no assumed weight)

- **Option A, material catalogue (proposed):** the site lists its handled materials and their unit mass once (for
  example cement bag, concrete block, brick, rebar bundle, as printed on the product). When the camera recognises the
  object being lifted or carried, its catalogue mass is used. This is a declared value from the site, not a guess,
  and the output says which object was recognised.
- **Option B, no catalogue or object not recognised:** the formula's load term is not used. M comes from the
  activity table range for that activity (step 3 above), placed by the measured movement, and marked "load not
  known". No weight is invented.
- The benchmark (section 7) will measure how much option A improves lifting and carrying.

## 9. Recommended design (summary)

| Job | Source | Who does it |
|---|---|---|
| Activity | Camera (Agent 1) | ML |
| Speed, position | Camera track on the site plane | Geometry |
| Slope | Terrain model at the position | Geometry |
| Body angles, lift heights, bending, lifts per minute | Pose model | ML + geometry |
| Arm intensity, stroke rate, tool vibration, backup when not seen | Wristband IMU | Signal processing |
| **M** | Trained model when benchmarked for the task; otherwise the backup formula for the activity | ML / formula |
| Heat limit and flag | NIOSH RAL/REL at M; WBGT from the sensor-corrected heat map | Formula |
| Body strain, anomalies, 15-min forecast | Wristband heart rate and skin temperature (Agent 3) | ML + rules |

## 10. From M to the NIOSH answer (built, 7 November 2026)

| Step | Rule | Source |
|---|---|---|
| Limit | Acclimatized → REL = 56.7 − 11.5·log10 M; not acclimatized → RAL = 59.9 − 14.1·log10 M | Agent 4 + NIOSH 2016 |
| Clothing | WBGT_eff = WBGT (last-hour average at the worker) + CAV | NIOSH 2016 Table 3-2 |
| Answer | below = WBGT_eff < limit → true / false | Central engine |

| Clothing | CAV (°C-WBGT) |
|---|---|
| Work clothes (long sleeves, trousers) | 0 |
| Cloth coveralls | 0 |
| Double-layer cloth clothing | 3 |
| SMS polypropylene coveralls | 0.5 |
| Polyolefin coveralls | 1 |
| Limited-use vapour-barrier coveralls | 11 |

Example: acclimatized, M 300 W → REL 28.2 °C; WBGT 26.0 °C in double-layer cloth → WBGT_eff 29.0 °C → **false**:
"The worker is above the NIOSH exposure limit (REL) under the assessed conditions". The output also gives the margin
and flags "close to the limit" when the margin is smaller than the effect of a 10 % error in M (about 0.5–0.6 °C).

## 11. Built: how M is computed in the system (7 November 2026)

Code: `engine/workload/effort.py` (methods), `terrain.py` (slope), `train_effort.py` (models), `agent.py` (inputs per
minute), `heatsim/analysis_api.py` (`_wl_for_workers`: last-hour M per worker). Tests: `engine/tests/test_effort.py`.

**Per camera minute, Agent 1 stores the effort inputs** (no body data, so a track can be linked to a worker later):
hip and knee angle features (`gait_features`, the same code used to train the model), how side-on the person is, pose
quality, the slope walked (terrain model, only over 3 m or more), and the hands' lowest and highest height (body
heights) for the lifting formula.

**The engine computes M for each linked worker with their register body** (mass, height, sex), then averages the last
60 minutes. Sources in order:

| Source | Methods | When |
|---|---|---|
| Camera | pose + speed model → Pandolf → Garg → activity table (section 8), mixed by the activity probabilities | a linked camera track seen in the last 15 min |
| Wristband | wrist model (XGBoost, WEEE) | no camera minutes, and the band sends all nine movement columns |
| Register | typical rate of the registered intensity, scaled to body mass | neither of the above |

**Trained models** (`engine/workload/effort_models/`, each with a model card):

| Model | Data (licence) | Inputs | Error on new people |
|---|---|---|---|
| `pose_speed` | Slade et al. 2021 (MIT use agreement) | hip and knee angle features, camera speed, mass, height | 47 W (10.0 %) |
| `wrist` | WEEE (CC BY 4.0) | nine wrist movement features, age, sex, weight, height | 79 W (37.6 %) |

**Guards:**
- The pose + speed model is used only for walking seen side-on (shoulder width under 0.45 of the torso length) with
  pose quality of at least 0.5.
- Uphill adds Pandolf's slope term, since the model learned level walking.
- A camera speed above 2.5 m/s is not trusted (tracking jump) and is not used.
- No load is assumed: formulas use their load term only when the load is known.
- Missing body mass → 70 kg, shown in the notes.

**Wristband movement columns** (optional, per reading, upload CSV or live API): `acc_enmo, acc_mag_sd, acc_p10, acc_p90,
acc_sd_x, acc_sd_y, acc_sd_z, acc_cadence, acc_cadence_power` (accelerometer magnitude in g over 30–60 s; rhythm in
cycles per minute). All nine are needed for the wrist model.

**What the supervisor sees:** the workload chip follows the watts (e.g. "Light · Hand-tool work"), and the NIOSH line
gives "… at an effort of 211 W (camera: activity table)".

**End-to-end check on the test site:**
- A calibrated site clip was uploaded: 7 camera minutes with effort inputs.
- Two tracks were linked to workers for the check (the original links were restored afterwards).
- M came from the camera (211 and 223 W, activity table: hand-tool work) instead of the 300 W default.
- That changed both workers' NIOSH answer to "below the RAL" (WBGT 26.6 °C, limits 27.1 and 26.8 °C, close to the
  limit).
- The clip's people were mostly doing hand-tool work, seen from the front, so the pose + speed model and Garg were not
  used there.

## 12. Limits

- Tests 4 and 5 used treadmill data with a **simulated camera**; real video on a site has occlusion, distance and
  changing tasks.
- Small groups of young, healthy lab volunteers (13–17 people), short steady tasks, cool labs.
- **No public data for lifting, shovelling or hand tools with a gas analyser:** their backup formulas are untested by
  us until the site study.
- The ISO 8996 body-segment table and the Garg bent-knee equation must be read from the original documents before
  use.

## References

- Gashi S. et al. 2022. A multidevice and multimodal dataset for human energy expenditure estimation using wearable
  devices. *Scientific Data* 9:537 (WEEE).
- Slade P., Troutman R., Kochenderfer M.J., Collins S.H., Delp S.L. 2019. Rapid energy expenditure estimation for
  ankle assisted and inclined loaded walking. *J NeuroEng Rehabil* 16:67.
- Slade P., Kochenderfer M.J., Delp S.L., Collins S.H. 2021. Sensing leg movement enhances wearable monitoring of
  energy expenditure. *Nature Communications* 12:4312.
- Silder A., Delp S.L., Besier T. 2013. Men and women adopt similar walking mechanics and muscle activation patterns
  during load carriage. *J Biomech* 46:2522.
- Pandolf K.B., Givoni B., Goldman R.F. 1977. Predicting energy expenditure with loads while standing or walking very
  slowly. *J Appl Physiol* 43:577–581.
- Garg A., Chaffin D.B., Herrin G.D. 1978. Prediction of metabolic rates for manual materials handling jobs. *AIHA
  Journal* 39:661–674. Elements as reprinted in NASA TM 19880005485.
- Herrmann S.D. et al. 2024. 2024 Adult Compendium of Physical Activities. *J Sport Health Sci* 13:6–12.
- ISO 8996:2021. Ergonomics of the thermal environment: determination of metabolic rate.
- NIOSH 2016. Criteria for a recommended standard: occupational exposure to heat and hot environments.
- Malchaire J., d'Ambrosio Alfano F.R., Palella B.I. 2017. Evaluation of the metabolic rate based on the recording of
  the heart rate. *Industrial Health* 55:219.
