# SOLGUARD Agent 1: workflow (as built, 8 November 2026)

**Changes on 8 November 2026:** the slow path (InternVL3 + LoRA every ~30 s) is wired into the chain; the REBA posture
score is removed; cameras can be calibrated automatically from the drone 3D model.

**Changes after the gate approval (8-9 November 2026):** a poor camera view no longer drives the effort estimate
(see 3, "Poor camera view"); the "close to the limit" warning uses each method's own error instead of a fixed 10 %;
the LLM judge was also run with an outside model (Qwen3-30B, 3 runs) and a hybrid judge (code + Qwen) was added.

**Job of Agent 1:** watch the site cameras, find each worker, say what they are doing, and work out their effort
(metabolic rate M, in watts) every minute. M sets each worker's NIOSH heat limit (RAL/REL) in the central engine.

**Hardware:** site cameras + one wristband per worker (with a movement sensor inside) + the drone site model.
No video is stored or uploaded: only body points, positions and the results leave the camera step.

## Words used

| Word | Meaning |
|---|---|
| **Track** | One person followed from frame to frame by the camera (an ID such as `cam9-17`). |
| **Pose / body points** | 17 points on the body (shoulders, hips, knees, ankles, wrists…) found in each frame by the pose model. |
| **Homography (calibration)** | The link between camera pixels and site metres, from 4+ points marked on the camera image and the map. |
| **Window** | 2 seconds of one track, analysed once per second. |
| **Minute message** | What Agent 1 sends for each track every 60 s. |
| **M (W)** | Effort: the heat the body makes while working. |
| **Terrain model** | Ground heights from the drone survey (without buildings or piles). Gives the slope. |
| **ML** | A trained model that learned from examples. **Rules** = fixed tables. **Formula** = published equation. **Geometry** = measuring on the site map. |

## 1. The chain

```
 CAMERA VIDEO (10 frames/s)
   │
   ├─ 1 Detect people + objects ───────────── YOLO11 (ML)
   ├─ 2 Track each person ─────────────────── BoT-SORT / ByteTrack (ML + rules)
   ├─ 3 Body points per person ────────────── RTMPose, 17 points (ML)
   ├─ 4 Appearance features per person ────── X-CLIP on the person's crop, every 2 s (ML)
   ├─ 4b Slow check per person, every ~30 s ── InternVL3-1B + LoRA (site-adapted
   │                                          video-language model) on 4 crops (ML)
   │        (steps 1-4b run in a separate process; only tracks, points and scores are kept)
   ▼
 TRACKS + BODY POINTS
   ├─ 5 Site position, speed ──────────────── camera pose: foot ray meets the terrain (automatic
   │                                          calibration), or 4-point homography → site metres (geometry)
   ├─ 6 Window features (every 1 s, 2-s window): angles, movement, rhythm, bending,
   │     arms overhead, object moving with the hands ── (algorithm)
   ├─ 7 Activity per window ───────────────── X-CLIP appearance + trained probe (ML);
   │                                          else pose classifier (ML); else rules;
   │                                          blended with the nearest slow check (70 %)
   ├─ 8 Activity periods (start, end, confidence) ── smoothing (rules)
   ├─ 9 Effort inputs per minute ──────────── hip/knee angle features, side-on view,
   │                                          pose quality, slope walked (terrain model),
   │                                          hand heights for lifting (geometry + algorithm)
   ├─ 10 Workload class (old rules, kept) ─── Compendium table (rules)
   ▼
 MINUTE MESSAGE per track ──► stored on the site
   │
   ├─ 11 Who is who: track ↔ worker ───────── wristband GPS matching (statistics) or manual link
   ▼
 ENGINE, for each worker
   ├─ 12 Effort M per minute with the worker's body (register) ── see section 3
   ├─ 13 Last-hour average M ──────────────── (arithmetic)
   ▼
 CENTRAL ENGINE: RAL/REL at M, WBGT + clothing → "below the NIOSH limit" true / false
 AGENT 2: work / rest minutes, NIOSH work-rest and water tables
```

## 2. Each step: input → output → who does it

| # | Step | Input | Output | Who does it | Status |
|---|---|---|---|---|---|
| 1 | Detection | Video frames | Boxes: people, site objects | YOLO11 (ML) | Built |
| 2 | Tracking | Boxes over time | Track IDs | BoT-SORT / ByteTrack (ML + rules) | Built |
| 3 | Pose | Each person's box | 17 body points + confidence per frame | RTMPose-m (ML) | Built |
| 4 | Appearance (fast path) | Person crops | Appearance features per 2 s | X-CLIP (ML) | Built |
| 4b | **Slow check** | 4 crops over 2 s, every ~30 s per person | Probabilities of 7 activities (carry, climb, dig/shovel, hand tool, overhead work, walk, standing still) | InternVL3-1B + LoRA (ML), 0.41 s per check on the Mac GPU | **Built (new)** |
| 5 | Site position | Feet points + camera calibration | x, y in site metres; speed (m/s); longitude/latitude | Camera pose + terrain model (automatic calibration), or 4-point homography (geometry) | Built; **automatic calibration new** (`camera-calibration.md`) |
| 6 | Window features | Body points, positions, objects | Body angles, movement speed of body and limbs, rhythm (repeats per min), time bent over, time with arms overhead, object moving with the hands | Algorithm (no training) | Built |
| 7 | Activity | Window features + appearance + slow check | Probabilities of 11 activities: idle, walk, carry, lift/lower, dig/shovel, floor work, overhead work, climb, push/pull, hand tool, operate machine | X-CLIP probe (ML), else pose classifier (ML), else rules; the nearest slow check (within 30 s) counts 70 % for the 7 activities it knows, the fast path keeps its share of the other 4 | Built (slow-check blend new) |
| 8 | Activity periods | Activity probabilities per second | Periods with start, end, confidence | Smoothing (rules) | Built |
| 9 | **Effort inputs** | Body points, positions, terrain model | Per minute: hip and knee angle features, how side-on the person is, pose quality, slope walked (over 3 m or more), lowest/highest hand height | Algorithm + geometry | **Built (new)** |
| 10 | Workload class | Activity + movement | Rest / light / moderate / heavy / very heavy + watt range (70 kg reference) | Compendium table (rules) | Built (kept for the old screens; the chip word now follows M) |
| 11 | Who is who | Track positions + wristband GPS | Track ↔ worker link (or manual link in the dashboard) | GPS matching (statistics) | Built |
| 12 | **Effort M** | Minute messages + worker's register body (mass, height, sex) | M (W) ± error, method, notes, per minute | ML / formula / rules (section 3) | **Built (new)** |
| 13 | Last-hour M | Minute values | Average M over 60 min, the main method | Arithmetic | **Built (new)** |

## 3. How M is worked out (step 12)

For each worker and minute, the first method that applies:

| Order | When | Method | Inputs | Error (tested) | Who |
|---|---|---|---|---|---|
| 1 | Walking, seen side-on, clear body points | **Pose + speed model** (+ slope term uphill) | Hip/knee angle features, camera speed, mass, height, slope | 10.0 % on new people (Slade 2021 data) | ML |
| 2 | Walking / carrying otherwise | **Pandolf 1977** | Camera speed, slope (terrain model), mass | 12.9 % (loaded uphill walking) | Formula |
| 3 | Lifting / lowering | **Garg 1978** | Hand heights (pose), lifts per minute, mass, sex | 10 % in the original study, when the load is known | Formula |
| 4 | Hand tools, shovelling, overhead / floor work, idle, climbing… | **Activity table** (2024 Compendium), placed by measured movement | Activity, movement, rhythm, bending, mass | About ±20 % (ISO 8996 level 2) | Rules |
| 5 | Camera cannot see the worker | **Wristband movement model** | 9 wrist movement summaries, age, sex, weight, height | 37.6 % on new people (WEEE data) | ML |
| 6 | No data | Register intensity → typical rate | Register | — (assumed) | Rules |

- If the activity is uncertain, M mixes the methods by the activity probabilities.
- **No load weight is assumed.** A formula uses its load term only when the load is known.
- Guards: a camera speed above 2.5 m/s is not used (tracking jump); missing body mass → 70 kg, shown in the notes.
- **Poor camera view** (view confidence < 0.3: few body points visible, low point confidence or a small person):
  the pose-based methods (pose + speed model, Garg lifting) are not used, the activity table or speed formula takes
  over, and the error range is widened 1.5×. The minute is marked "poor view: effort range widened". On the site test
  footage 22 of 31 minutes were poor view; M did not change, the median range went from ±62 W to ±94 W.
- **Close to the limit** uses the method's own error (pose + speed 10 %, Pandolf 13 %, Garg and activity table 20 %,
  register 30 %, wristband 38 %): the warning shows when |limit − WBGT_eff| < slope × log10(1 + error). It now marks
  67 % of the wrong wristband answers (was 26 %) and 40 % of the wrong camera-activity answers (was 24 %); up to 18 %
  of all answers are marked. The dashboard shows the error next to the warning (e.g. "close to limit (M ±38 %)").
- **Heart rate is not used for M.** It rises with heat, which would count the heat twice. It stays with Agent 3.

## 4. Outputs

**Minute message (per track, stored on the site):**

| Block | Content | Kind |
|---|---|---|
| subject | track ID, linked worker | — |
| location | camera, x/y (m), longitude/latitude | measured |
| activity | current activity, probabilities, periods (start, end, confidence), source (appearance / pose / rules, with "vlm+" when a slow check was blended in) | predicted |
| intensity | speed, movement, rhythm, bending share, arms-overhead share, carrying seen | measured |
| workload | class + watt range (old rules) | rules |
| **effort** | **inputs** (angle features, side-on, pose quality, slope, hand heights) + a 70 kg reference M | estimated |
| quality | visibility, body-point confidence, size in pixels, flags | — |

**Per worker (to the central engine and Agent 2):**
```
metabolicW 211, sdW 57, mMethod "activity_table", mMethods {activity_table: 7}, mMinutes 7,
mNotes ["body mass 70 kg (not registered)"], class "light", activity "hand_tool", source "camera"
```

**Shown to supervisors:** the workload chip ("Light · Hand-tool work") and the NIOSH line ("✓ The worker is below
the NIOSH alert limit (RAL) … at an effort of 211 W (camera: activity table)").

## 5. Models and data

| Model | Data | Licence |
|---|---|---|
| YOLO11 detector + tracker | COCO (Ultralytics) | AGPL-3.0: buy or replace before launch |
| RTMPose-m | Body7 | Apache-2.0 |
| X-CLIP + activity probe | Kinetics-400; our site clips (SARD, SPHAR) | MIT; check clip sources |
| **InternVL3-1B + LoRA (slow check)** | Base: OpenGVLab; our add-on trained on Kaggle on 3,157 clips (SARD, SPHAR), same recipe as the 83.8 % test | MIT (model card), language part Apache-2.0; check clip sources |
| Pose activity classifier | VTT-ConIoT, CMDL, HMDB51 skeletons | CC BY 4.0 / mixed: check |
| **Pose + speed effort model** | Slade et al. 2021 (13 people, gas analyser) | MIT use agreement |
| **Wrist effort model** | WEEE (17 people, gas analyser) | CC BY 4.0 |

## 6. Benchmarks

Every test below predicts people, videos or sources the model never saw in training (the "new site" test).
**Accuracy** = share of windows labelled right. **F1** (0–1) combines missed and wrong labels; **macro F1** averages
it over the activities, so rare activities count as much as common ones.

### 6.1 Activity from body points (pose) and the wristband: VTT-ConIoT

13 construction workers, 16 tasks, camera + IMUs on hand, back and hip (CC BY 4.0). Leave one worker out.

| Inputs | 16 tasks | Agent 1's activities | Who |
|---|---|---|---|
| Camera body points | 80.7 % | 87.9 % (F1 0.87) | ML (XGBoost) |
| Wrist (hand) IMU only | 56.1 % | 69.1 % | ML |
| Three IMUs (hand, back, hip) | 67.5 % | 79.6 % | ML |
| Camera + wrist IMU (fused) | — | 88.6 % | ML |
| Camera lost 40 % of the time: camera only | — | 87.7 % but only 60 % of the time covered | ML |
| Camera lost 40 % of the time: fused with the wrist | — | 80.7 %, 100 % of the time covered | ML |

The wristband adds little when the camera sees the worker, and keeps the activity going when it does not.

### 6.2 Real site footage (SARD, YouTube construction clips, CC BY 4.0)

| Test | Accuracy | Lesson |
|---|---|---|
| Pose model trained only on VTT (staged indoor tasks) | 5.8 % | A model from one setting fails on real sites |
| Pose model, zero-shot on a new site | 14 % | Needs site footage |
| Pose model trained on SARD (grouped by source video) | 70.3 % | Real footage is needed for training |
| X-CLIP appearance, zero-shot | 58.9 % | Appearance carries the tool and material |
| **X-CLIP appearance + trained probe** | **89.1 %** (F1 0.87) | Chosen as the main activity signal |
| Pose (XGBoost) on the same windows | 63.1 % | |
| X-CLIP + pose combined | 89.4 % | Pose adds little on top of appearance |

**Walking and standing still** (SPHAR surveillance clips, not used in training): walking 52 %, standing still 4 %.
These two decide whether a worker is resting, which led to the next comparison.

### 6.3 X-CLIP vs a site-adapted video-language model (InternVL3-1B + LoRA, DA-VLF method)

Same 3,157 two-second clips, 7 activities, 5 groups split by video source (train on 4, test on the 5th, 5 times).
LoRA = a small add-on trained inside the language part of the model (Kaggle T4 GPU).

| Activity | Clips | X-CLIP + probe | InternVL3, no training | InternVL3 + LoRA |
|---|---|---|---|---|
| Dig / shovel | 649 | 94.3 | 89.2 | 92.1 |
| Hand tool | 750 | 92.0 | 86.3 | 89.4 |
| Climb | 274 | 79.2 | 83.2 | 85.2 |
| Overhead work | 351 | 81.2 | 83.6 | 80.7 |
| Carry | 263 | 75.8 | 28.9 | 75.4 |
| Walk | 600 | 52.4 | 0.0 | **81.7** |
| Standing still | 270 | 26.3 | 0.7 | **63.9** |
| **Overall accuracy** | 3,157 | **75.3 %** | 61.0 % | **83.8 %** |

(per-activity values: F1 × 100)

- Construction clips (SARD): X-CLIP 88.5 %, LoRA 87.1 % (a tie). Walking/standing clips (SPHAR): 40.7 % vs 74.9 %.
- Better or equal in all 5 test groups (62→77, 93→94, 86→86, 80→87, 67→80 %).
- Clips only one model got right: 482 for LoRA, 216 for X-CLIP; McNemar test p ≈ 3 × 10⁻²⁴ (not luck).
- Speed: 0.17 s per clip on a T4 GPU (16 at a time); not yet measured on the Mac or a site box.
- **Built (8 November 2026):** InternVL3 + LoRA checks each worker about every 30 s; X-CLIP gives quick updates in
  between. The final add-on was trained on all 3,157 clips on Kaggle (same recipe). On the Mac it reproduced the
  Kaggle fold-0 result (77.5 % vs 77 % on the same test clips) at 0.41 s per check.

### 6.4 Workload class and worker identity

| Test | Result | Note |
|---|---|---|
| Workload class from predicted vs true activity (VTT) | 88.1 % same class, 95.6 % within one class | Shows how recognition errors move the class; not a metabolic test |
| Who is who from wristband GPS (simulation: 8 workers, pairs 1.5–4 m apart, broken tracks) | GPS error 3 m: 95.6 % of track time linked right, 0.1 % wrong; 5 m: 89.5 % / 0.9 %; 8 m: 79.5 % / 1.6 % | Wrong links stay rare; poor GPS leaves more time unlinked |
| Who is who from wrist motion (VTT) | At chance (7.7 %) | VTT's video and IMU have no shared clock; needs synchronised pilot data |

### 6.5 Automatic camera calibration (rendered camera views with known answers)

| Mode | Passed | Within 0.4 m on the ground | Median ground error | Time |
|---|---|---|---|---|
| Pin 5 m from the camera | 4 of 6 | 3 of the 4 (one 1.19 m: zoom 7° off) | 0.26 m | ~1.5 min |
| No pin | 3 of 6 | 3 of 3 | 0.19 m | ~4 min |
| Pin + field of view entered (app test camera) | ok | yes | 0.10–0.11 m | ~1.5 min |

Weak results (5 of 12) were mostly right but flagged by the cautious checks; none failed outright. Details:
`camera-calibration.md`.

### 6.6 Effort M against a gas analyser

| Test | Data | Inputs | Error (new people) |
|---|---|---|---|
| Camera body points + speed | Slade 2021, 13 people, 11 treadmill tasks | Hip/knee angles as a camera sees them, speed | **10.0 %** (47 W) |
| Body points only | same | Hip/knee angles | 10.8 % |
| Formula from speed only (Pandolf / ACSM) | same | Speed | 25 % |
| Real leg sensors (comparison) | same | Thigh + shank IMU | 12.1 % |
| Wrist IMU only | WEEE, 17 people | Wrist accelerometer | 37.6 % (79 W) |
| Wrist heart rate only | WEEE | Heart rate | 67 % (109 W): heat inflates it, not used |
| Wrist IMU + camera activity and speed | WEEE | | 33 %, no proven gain over either alone |
| Foot force (insole), with slope | Slade 2019, 0–28 kg vest | Foot force, slope | 10.9 %; load within 0.86 kg (not in the product: one device only) |

Tasks never seen in training: loaded walking 8 %, sideways 11 %, backwards 18 %, hopping 35 %, running 46 % (too low):
a trained model is reliable only for tasks like those it learned, hence the formula back-ups. Lifting, shovelling
and hand tools have no gas-analyser data yet; the site benchmark is planned
(`effort-tests-and-benchmark.md`, section 7).

## 7. What is not done yet

- **Lifting, shovelling, hand tools** use formulas and the activity table until the gas-analyser site study trains a
  model on them.
- **Wristband movement path:** the band must send the 9 movement summaries (`acc_enmo` … `acc_cadence_power`); today's
  wristband data has none.
- **Pose + wristband combined** is untested (needs SPHERE-Calorie or our own study).
- **Load:** not measured (no insoles); a material catalogue (camera recognises the object, the site gives its mass)
  is proposed, not built.
- **Live streams** are built (Site cameras → Connect a live camera): the fast model runs on every picture, the slow
  model is called by priority (near the heat limit, fast model unsure, activity changed, new person, routine every 30 s).
  On the Mac: 1-2 cameras at 5 pictures/s, 4 cameras at about 2-4 pictures/s, no slow checks dropped. Tested on a
  looping test clip only; a real CCTV stream and a site GPU box are still to be measured (`live-streams-and-evaluation.md`).
- **Evaluation:** the NIOSH answer with the camera's pose + speed M agrees with the gas-analyser answer 97.8 % of the
  time (1.1 % missed exceedances); 55 real live traces follow all 9 workflow rules. LLM judges: Claude (blind, 0 false
  acceptance) and Qwen3-30B run 3 on Kaggle (kappa 0.99, all 38 safety failures caught, 0 false acceptance); the hybrid
  judge (code decides the 6 safety rules) is the one the gate uses. All runs are in MLflow and LangSmith
  (`live-streams-and-evaluation.md`, `agent1-lifecycle.md`).
- **Standing still** is still the weakest activity (F1 0.64): someone standing looks like someone waiting to work.
- **Automatic camera calibration** is built (no 4-point clicking: optional pin + field of view, then check the overlay).
  It has been tested on rendered camera views only (7/12 passed, 6 of them within 0.36 m); a real camera of a modelled
  site is the next test (`camera-calibration.md`).

Details and evidence: `docs/agents/effort-tests-and-benchmark.md`, `docs/agents/agent1-workload.md`.
