# Can the camera, the pose model and the wristband IMU give an accurate effort (M)?

7 November 2026. Code: `engine/workload/energy_camera.py`, `engine/workload/energy_wrist_camera.py`.
Results: `docs/agents/energy_camera_results.json`, `docs/agents/energy_wrist_camera_results.json`.

**Inputs allowed:** only what SOLGUARD has on site: the cameras (with the pose model) and the wristband's movement
sensor (IMU). No heart rate, no chest strap, no insoles, no leg sensors.

## Words used

| Word | Meaning |
|---|---|
| **M (W)** | Effort: the heat the body makes while working. It sets the NIOSH heat limit (RAL/REL). |
| **Measured M (reference)** | Oxygen breathed in, measured by a gas analyser. The standard way to measure effort. |
| **Pose model** | Finds the body joints in each video frame. From them we get the hip and knee angles. |
| **IMU** | Movement sensor (accelerometer) inside the wristband. |
| **Camera speed** | How fast the worker moves on the ground, measured from the camera track on the site map. |
| **XGBoost** | A machine-learning model made of many small decision trees; it learns from examples. |
| **Leave one person out** | The model is always tested on a person it has never seen, as on a new site. |
| **Leave one task out** | Harder: a whole kind of task is also hidden from training, as a new task on a site. |
| **MAE / error %** | On average, how far the estimate is from the measured M, in watts or in percent. |
| **p** | The chance that a difference this big is luck. Below 0.05 it is usually treated as real. |

## Test 1: camera + pose (Slade et al. 2021)

**Data:** Slade et al. 2021 (*Nature Communications* 12:4312, simtk.org/projects/energy-est, MIT use agreement).
13 people on a treadmill, 5 min per task, gas analyser (COSMED). Tasks: walking and running at 0.75–3.25 m/s,
sideways and backwards walking, hopping, and walking with a vest of +10 % and +20 % of body weight.

**Correction (7 November 2026, later the same day):** the first run of this test added the camera's angle error in degrees to angles the dataset stores in radians, so the "pose only" result (35 %) and the noise test were wrong. The test was rerun with degrees and with the angles a camera can give (hip and knee, unsigned; the camera's 17-point skeleton has no toes, so no ankle angle). The numbers below are the corrected ones. The pose + speed result barely changed (9.8 → 10.0 %).

**How the camera was simulated:** the recorded hip and knee angles (converted to degrees, unsigned as a 2D camera
measures them) were cut to 10 frames per second (Agent 1's rate) and given random errors of 5 degrees (also 0 and 10 degrees tested), the size of the difference between a
single camera and lab motion capture; then smoothed. Speed got a 10 % random error. The insoles, chest sensor and
muscle sensors in the data were not used.

| Method | Who does the job | Error (new people) | Walking | Running | Loaded | Sideways | Backwards | Hopping |
|---|---|---|---|---|---|---|---|---|
| Formula from camera speed (Pandolf / ACSM) | Formula | 96 W (25 %) | 19 % | 7 % | 20 % | 38 % | 45 % | 72 % |
| Pose only (angles, no speed) | ML | 51 W (10.8 %) | 11 % | 10 % | 9 % | 11 % | 14 % | 12 % |
| **Pose + camera speed** | **ML** | **47 W (10.0 %)** | **10 %** | **9 %** | **8 %** | **11 %** | **12 %** | **14 %** |
| Real leg sensors (thigh + shank IMU), for comparison | ML | 57 W (12.1 %) | 11 % | 11 % | 13 % | 20 % | 14 % | 7 % |

- **Pose + speed is the best:** better than the formula for all 13 people (p = 0.0002), better than pose alone for 11
  of 13 (p = 0.048), and as good as real leg sensors (47 vs 57 W, p = 0.14: not proven better, but not worse).
- **The leg angles carry most of the signal:** pose alone already gives 10.8 %. Camera angle error hardly matters:
  pose + speed 10.0 / 10.0 / 9.9 % at 0, 5 and 10 degrees of error; pose alone 11.2 / 10.8 / 10.8 %.
- The paper's own wearable system (leg sensors) reported 13 %, consistent with our 12 %.

**Load:**
- Here the vest raised M by only 17 W (+6 %) at +10 % body weight and 21 W (+7 %) at +20 % (walking at 1.25 m/s).
- Pose + speed could **not** tell the load (33 % right for 0 / 10 / 20 %, chance is 33 %; real leg sensors 43 %).
- **But the error on loaded walking was still 8 %**, because a load of this size changes M little.
- Heavier loads, slopes and hand-carried loads change M more (Pandolf formula; insole test: 0–28 kg on 0–10 %
  slopes). Those are not in this data.

**New tasks (leave one task out):**

| Task never seen in training | Error |
|---|---|
| Loaded walking | 8 % |
| Sideways walking | 11 % |
| Backwards walking | 18 % (too low) |
| Hopping | 35 % (too low) |
| Running | 46 % (too low) |

**A trained model is only accurate for tasks like the ones it learned.** For a task unlike its training, it gives
values far too low. On a site, the model must learn the site tasks (lifting, shovelling, carrying, climbing), and a
published formula must cover tasks it has not learned.

## Test 2: wristband IMU + camera (WEEE)

**Data:** WEEE (Gashi et al. 2022, CC BY 4.0). 17 people: sit, stand, cycle at 2 resistances, treadmill at 2
speeds; gas analyser (VO2 Master). Wristband: Empatica E4 movement sensor only. The camera was simulated as the
activity it would recognise (sit, stand, cycle, treadmill: it cannot see the cycling resistance) and the treadmill
speed with 10 % error. WEEE has no video, so no pose angles.

| Method | Error (new people) | Sit / stand | Cycle 1 / 2 | Treadmill 1 / 2 |
|---|---|---|---|---|
| Wrist IMU only | 79 W (38 %) | 21 / 28 W | 79 / 115 W | 117 / 170 W |
| Camera only (activity + speed) | 77 W (33 %) | 14 / 14 W | 92 / 133 W | 101 / 142 W |
| Wrist IMU + camera | 77 W (33 %) | 16 / 19 W | 72 / 113 W | 128 / 176 W |

- Adding the wrist to the camera gave **no proven gain** here (p = 0.96), and the camera added none to the wrist
  (p = 0.28).
- **The large errors come from what neither one can see:** the cycling resistance and an unrecorded treadmill slope
  (the WEEE test found measured walking up to twice the published formulas).
- The wrist helps a little where the arms carry the effort; cycling (legs) is where it is weakest.

## What it means for SOLGUARD

1. **Camera + pose + speed can give M within about 10 %** for walking-type work, on new people, without any extra
   device. That is inside the 10–15 % target (ISO 8996 level 3). A ±10 % error in M moves RAL by about 0.6 °C and REL
   by about 0.5 °C.
2. **One M value, not a range, for normal walking and moderate loads.** A load of 5–15 kg changed M by only 6–7 %,
   and the model stayed at 8 % error without knowing the load. The uncertainty is reported as a number (±10 %).
3. **What still limits accuracy is what nobody can see:** heavy loads, slope, tool resistance. Slope comes from the
   terrain model. Heavy loads and tool resistance need site training data (gas analyser).
4. **The wristband IMU is mainly a backup:** it keeps M going when the camera cannot see the worker, and it sees arm
   work (hand tools, lifting reps). On its own it is about 38 % off.
5. **The model must be trained on site tasks.** It fails on tasks unlike its training (18–46 % too low), so the
   site study with a gas analyser is what turns this into an accurate M for lifting, shovelling and carrying.

## Limits

- **Treadmill, not a site.** Speed was the treadmill speed with simulated error; a real camera on a site has
  occlusions, far workers and changing tasks.
- **Camera simulated from motion-capture angles**, not real video. The angle errors were added at random; real pose
  errors are larger when the view is side-on, far or blocked.
- **Small groups:** 13 and 17 young, healthy people, 5-min steady tasks, cool labs.
- **No construction tasks with a gas analyser** in any public dataset (lifting, shovelling, hand tools, heavy loads).
- **VTT-ConIoT** (construction activities, IMU + pose points; CC BY 4.0) was downloaded for the next step: training
  activity recognition on real construction tasks. It has no gas analyser, so it is not used for M here.

**Next:** a site study with a portable gas analyser (`agent1-workload.md`, section 8), recording the camera and the
wristband at the same time, to train the camera + pose + wrist model on real site tasks.
