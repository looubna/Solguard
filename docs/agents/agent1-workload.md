# SOLGUARD Agent 1: Workload & Activity Agent

Technical report: research, design and product plan. Version 1.0, 2 November 2026.

SOLGUARD's worker monitoring has four specialised agents (workload & activity, exposure & recovery, physiology, acclimatisation). They feed a central heat-risk engine and a preventive intervention agent. This report covers **Agent 1** only. Agent 1 recognises what each worker is doing from site cameras, optionally helped by a wrist motion sensor. It turns that into an estimate of physical workload with its uncertainty, without any supervisor typing tasks in.

---

## 0. Summary

- **Recommended design:** a camera pipeline that detects and tracks each worker, finds the body pose, and measures how close tools and materials are to the hands. It maps everything to site metres, so walking speed and position on the SOLWEIG heat map are real measurements. A sequence classifier then recognises **workload-relevant activities** (walk, carry, lift/lower, dig/shovel, floor work, overhead work, climb, push/pull, hand-tool work, machine operation, idle). A separate head measures **movement intensity**.
- **Workload comes from transparent rules, not from a black box.** Activity × intensity × posture × carrying → ISO 8996 / Compendium metabolic ranges → probabilities over the ACGIH workload classes (rest, light, moderate, heavy, very heavy).
- **Two speeds:**
  - a fast skeleton model every second for every worker
  - an optional site-adapted video-language model every ~30 s, which confirms labels and adapts to new sites with 2–10 example clips per class (Chen et al. 2026).
- **The wrist sensor is optional but valuable.** On the same data, camera + wrist acceleration reached 96.4 % average precision vs 86.7 % for camera alone (Gong et al. 2025, cited by Chen et al.). It also gives identity: the band's motion matched to a camera track ties the track to a consenting worker without face recognition.
- **What the camera cannot do:** weigh a load, measure force, or measure metabolic rate. Agent 1 reports these as estimates with confidence. Heart rate (Agent 3) outranks it for the individual.
- **Agents vs ML:** an agent is a component with a contract. Inside it, **ML measures, rules decide, language models explain**.

---

## 1. When to use "agents" and when to use ML

A SOLGUARD agent is a **software component with a fixed input/output contract, its own data-quality checks and its own confidence**. It is not an ML model and not an LLM. Inside each agent, the tool is chosen by the nature of each sub-task:

| Use | When the sub-task is | In Agent 1 |
|---|---|---|
| **Machine learning** | Perception from raw signals, where rules can't be written by hand and labelled data exists | Person/object detection, pose, activity classification from pose sequences, IMU activity classification |
| **Deterministic code** | Physics or geometry with known formulas | Tracking (Kalman filter), homography to site metres, speed, joint angles, repetition rate, REBA scoring |
| **Transparent rules / tables** | Mapping to occupational-health quantities that must be auditable | Activity + intensity → ISO 8996 / ACGIH metabolic class; data-quality gates |
| **Language / vision-language models** | Open-ended language or rare classes; never safety thresholds | Site-adapted slow path; pre-labelling clips; multilingual explanations (in the intervention agent) |
| **Multi-agent orchestration** | Only between components | Agents 1–4 → central engine. Agent 1 itself is a pipeline, not a team of LLM agents |

This follows the brief: transparent, explainable, auditable decision rules first, with ML where validated data justifies it. Every number Agent 1 sends is labelled **measured**, **predicted** or **heuristic**.

---

## 2. The papers: critical comparison

Evidence base:
- **Read in full:** Ishioka 2020, Kikuta & Chun 2024, Wang 2023, Chen 2026.
- **Kim 2026:** abstract, highlights, introduction and section previews (paywalled).
- **VTT-ConIoT:** the dataset record and the downloaded data.

| | Kim et al. 2026 | Kikuta & Chun 2024 | Wang et al. 2023 | Ishioka et al. 2020 | Chen et al. 2026 |
|---|---|---|---|---|---|
| Venue | Autom. Constr. 184:106856 | J. Ambient Intell. Humaniz. Comput. 15:2255 | Int. J. Intell. Syst. 2085251 | ISARC 2020, 653–660 | Autom. Constr. 187:106932 |
| Perception | YOLOv8 (workers, trowels, bricks) + BlazePose | BlazePose (33 kp) + YOLOv5 (24 site objects) | Faster R-CNN → HRNet 2D (16 joints) → VideoPose3D (3D) | Faster R-CNN (fine-tuned) + SORT + homography | Video VLM: InternVL3 1–14B / Qwen2.5-VL 3–7B |
| Temporal model | LSTM over fine-grained action sequences | LSTM, CNN, XGBoost, geometric-feature LSTM, ensemble (3-s clips) | none (per frame) | i3D two-stream RGB + optical flow (60 frames) | ViT over 0.5–16 fps frames, LLM decoder |
| Context | Worker–tool–material | Proximity to objects (distance, overlap, box area, confidence) | Pressure insoles (external load) | none | Text prompt with the action list |
| Data | Mocap-driven Unity synthetic + real (masonry) | 291 h, one fixed camera, one sluice site, 26,991 clips, 12 actions (not public) | Lab, 10 young adults, 10 kg box, side view | 6 Japanese sites, 2.5 h, 6 actions | COA (8 actions, 720 clips), CMA (7 actions, 1,595 clips) |
| Headline result | 85.7 % (masonry); synthetic + real +21.4 pts, up to +79.3 pts for some actions | Pose only 43–47 %; + proximity 51–54 %; ensemble 57.3 % (F1 0.60, top-4 91 %); ST-GCN 28 % | 3D joints 4.8 cm vs mocap; angles −0.7 ± 9.3°; fuzzy REBA ρ = 0.817; joint strain ≈15 % error | Detection AP 87.9 same site → 77.5 cross-site; actions 60.2 % | AP 95.4 % on both; zero-shot base model 17–29 %; 2 shots/class 72 %, 10 shots 90 % |
| Main strength | Object context; synthetic data for rare actions | Clean proof that object proximity helps every model (+7–8.5 pts) | Smooth posture score; joint-torque method | Real sites; honest cross-site test; tracks → who/where/when/what | Few-shot site adaptation; robust to blur and occlusion (−2 to −4 pts) |
| Main weakness for SOLGUARD | One trade; BlazePose single-person; sim-to-real details unknown | 57 % on fine classes; one worker per clip; one site; 2D distances lack depth | "Workload" = joint strain, not metabolic rate; needs insoles; lab only | Heavy RGB model; "other" > 50 % of data | Pre-cut clips only (no detection, tracking or task changes); slow (0.2–0.9 clips/s on a 48 GB GPU); no cross-site test |
| What SOLGUARD takes | Tool/material detection near hands; synthetic data for rare classes | Proximity + geometric features; XGBoost + sequence ensemble; coarse workload classes | Joint angles → fuzzy REBA as a separate output; proof that CCTV can't weigh loads | Tracking-by-detection; homography; leave-one-site-out testing | Slow semantic path on tracked crops; site adaptation with few clips |

**VTT-ConIoT** (Mäkelä et al. 2021; Zenodo 4683703; CC BY 4.0):
- 13 workers doing 16 construction activities, with 3 IMUs at 100 Hz plus pose keypoints from video.
- Published baselines: 89 % (6 classes) and 78 % (16 classes).
- It is the only public construction dataset with **both** IMU and pose for the same moments. SOLGUARD uses it to train the wrist branch and to test camera + IMU fusion (section 9).

**What the comparison shows:**
1. **Object context matters**, shown independently by Kim and Kikuta. Carrying vs walking, shovelling vs sweeping and laying bricks vs adjusting posture look alike in pose alone.
2. **Fine hand-tool classes are hard from a fixed camera** (Kikuta: nailing, wiping, screwing and tying confused; 57 % overall). Their metabolic costs are similar, so for heat Agent 1 **groups classes by workload** and doesn't chase tool-level labels.
3. **Cross-site performance drops** (Ishioka: −10 AP for detection). Every site needs a short calibration and a little site data, and a model must be judged on sites it has never seen.
4. **Off-the-shelf vision-language models fail zero-shot** (Chen: 17–29 %). Adapted with a few clips per class they excel, but they are slow and work on clips, not on tracked people.
5. **No paper estimates metabolic rate from video with validation.** Wang's "workload" is joint strain (torque ÷ strength) with insoles in a lab. SOLGUARD therefore estimates metabolic class with explicit uncertainty and plans its own validation study.

---

## 3. Technical questions answered

### A. Activity recognition

**Which activities can CCTV realistically detect?**
- **Reliable** (large whole-body motion or posture): walking, carrying (with object context), lifting/lowering, crouching/kneeling floor work, overhead work, climbing ladders or stairs, pushing/pulling carts, idle standing.
- **Moderate:** shovelling/digging (repetitive trunk and arm cycles plus a tool).
- **Hard from a fixed camera:** fine hand-tool work (nailing, screwing, tying, wiping), operating machinery vs standing next to it, and anything heavily occluded.

**Which architecture?** A modular skeleton-plus-context pipeline: detector → tracker → top-down pose → features → temporal classifier. An optional site-adapted VLM slow path sits on top. Skeleton features generalise across backgrounds, lighting and sites better than raw-pixel 3D CNNs (Ishioka 60 %). They are light enough for an edge box, and they protect privacy because only skeletons leave the camera box.

**YOLO pose, RTMPose, MMPose or another?**
- **RTMPose** (OpenMMLab, via `rtmlib`: ONNX, no heavy dependencies), top-down on the tracker's boxes. It is more accurate than BlazePose and handles many people. Both Kim and Kikuta used BlazePose, and Kikuta names its imprecision as a main limitation.
- **MMPose** is the toolbox for fine-tuning RTMPose on construction poses.
- YOLO-pose (one stage) is the speed alternative.
- Detector: benchmark YOLO11, RTMDet and D-FINE on construction footage and keep the best (licences are tracked; see section 11).

**LSTM or Transformer?**
- With small construction datasets, features and data matter more than architecture. Kikuta found XGBoost within 1–2 points of an LSTM, while ST-GCN failed (28 %) on noisy BlazePose input.
- SOLGUARD starts with **gradient-boosted trees on window features** (explainable, data-efficient). It then adds a temporal network (TCN or a small Transformer encoder) on per-frame features, and uses an **ensemble** as Kikuta did.
- Transformers become worthwhile once site data grows (thousands of labelled minutes). The choice is made by leave-one-site-out macro-F1, not by fashion.

**Combining pose, objects, proximity and time.** Per frame and per tracked worker:
- normalised keypoints and joint angles
- relative joint positions and joint-to-line distances (Kikuta's best geometric features)
- per object class: the distance from each hand to the nearest object, and the box overlap with the person, in **ground-plane metres**, which fixes Kikuta's 2D depth problem
- "object moves with the person" (the carrying cue)
- ground speed.

These are aggregated over 2-s windows (mean, standard deviation, range, dominant frequency) for the trees, and fed as sequences to the temporal network. Window labels are then smoothed into **bouts** (start, end, duration) by a minimum-duration filter or HMM. Task changes are first-class events.

**Tracking a worker through the site:**
- **Within one camera:** tracking-by-detection (ByteTrack or BoT-SORT: Kalman motion plus appearance), with track IDs.
- **Across cameras:** each camera's homography puts tracks on one site plane; position, time and appearance link them. Uniforms, PPE and helmets make workers look alike (Ishioka), so appearance alone is weak.
- **Reliable identity:** consenting workers' **wristbands**. The band's acceleration is correlated with each track's motion (section 3D). BLE proximity and helmet number tags are alternatives. Without binding, Agent 1 still reports anonymous tracks and zone/crew workload.

**Occlusion, PPE, lighting, camera angle, task changes:**
- Keypoint confidence and visible-fraction gates; short gaps interpolated (Kikuta)
- Low-confidence windows flagged and down-weighted
- Training augmentation: flips, scale, brightness, synthetic occluders (Chen showed −2 to −4 points under low light and occlusion)
- Camera requirements and a commissioning check at install
- Bout segmentation for frequent task changes
- The IMU covers occluded periods.

### B. Physical workload estimation

Three things must be kept apart:

| Quantity | What it is | How Agent 1 gets it | Status |
|---|---|---|---|
| **Activity** | What the person is doing | ML classifier on pose + objects (+ IMU) | Predicted, with probabilities |
| **Movement intensity** | How vigorously they move | Measured kinematics: ground speed (m/s), limb motion energy (body-heights/s), repetition rate (cycles/min), share of time with trunk flexed > 20° | Measured / derived |
| **Physical workload class** | Rest / light / moderate / heavy / very heavy (ACGIH) | Transparent rules on activity × intensity × posture × carrying | Heuristic estimate with probabilities |
| **Metabolic rate** | Heat produced (W, W/m²) | Range from ISO 8996 Level 2 tables and the Compendium of Physical Activities | Heuristic range; not validated from video |
| **Postural risk** | Musculoskeletal risk (REBA, fuzzy REBA) | Joint angles | Derived; **not** an energy measure |
| **Joint strain** | Torque ÷ joint strength (Wang) | Needs insoles or force sensors | Not available from CCTV |

**From activity to workload.**
- Each activity has a base metabolic range from ISO 8996 / Compendium values. Examples: walking 2–5 km/h on flat ground ≈ 2.5–4 MET, carrying loads ≈ 4–8 MET, shovelling ≈ 5–7 MET, standing idle ≈ 1.3–1.8 MET.
- Measured modifiers move the estimate within or between classes:
  - walking speed (ISO 8996 walking equations)
  - repetition rate and limb motion energy
  - trunk flexion share
  - carrying detected (and a known object mass where the object class has a standard one, e.g. a 25 kg cement bag; heuristic)
  - duration (sustained bouts).
- The output is a **probability over the ACGIH classes** (115 / 180 / 300 / 415 / 520 W for a reference person) and a metabolic range, plus a confidence that falls with poor visibility or unknown load.
- **Standing is not automatically light work:** static holding of a load or overhead work keeps the class at least moderate when the posture and object cues say so.

**What CCTV cannot infer.**
- **Load weight, force, and individual metabolic rate.** Wang's lab study needed pressure insoles even for joint torque.
- The camera can say "carrying a long object with both hands", but not "carrying 30 kg".
- Uncertainty is reported as class probabilities, a metabolic range, a load class of *unknown* by default, and quality flags.

**REBA's role.** REBA and fuzzy REBA (Wang) report postural risk for musculoskeletal injury. They can raise the workload class only through the posture rules (sustained flexion, overhead arms). They are never presented as energy cost.

### C. Automatic operation (no manual task assignment)

1. Cameras stream to the on-site edge box (RTSP/ONVIF).
2. Every frame: detect people and site objects; update tracks; estimate pose per track; project feet to site metres.
3. Every second (2-s window): features → activity probabilities (fast path) and intensity metrics.
4. About every 30 s per track (optional GPU): the site-adapted VLM classifies the track's recent crop (slow path).
5. Bout segmentation fuses fast and slow labels, detects task changes, and updates durations.
6. Every 60 s per worker or track: workload rules → structured message to the central engine (section 6), including location for Agent 2.
7. If identity is bound (wristband match), the message carries the worker ID. Otherwise it carries the anonymous track ID and zone.

**One camera vs several.**
- **One camera:** per-view tracks; identity is lost when a worker leaves the view; zone-level workload is still useful.
- **Several cameras:** a shared site plane and cross-camera linking. ID switches are expected without device binding.
- **Device binding** is the realistic route to persistent identity across a whole shift.

### D. Optional wearable

- **Hardware:** the wristbands SOLGUARD already uses for heart rate (most include an accelerometer), or a low-cost ESP32-S3 with a 6-axis IMU (e.g. BMI270 or LSM6DSO) over Bluetooth Low Energy. v0.1 streams 1 Hz features; later versions classify on the device (int8 1D-CNN) to save battery.
- **Who provides what:**
  - The **camera** gives location, posture, objects and context.
  - The **IMU** gives continuous intensity (acceleration magnitude, step cadence) and fine hand activity, even when the worker is hidden.
- **Fusion:** late fusion of class probabilities weighted by each source's confidence, plus IMU-only fallback during occlusion. Evidence: Gong et al. 2025, cited by Chen: 96.4 % AP fused vs 86.7 % vision only.
- **Not mandatory:** Agent 1 runs camera-only. The IMU improves reliability and identity where workers consent.

### E. Data and implementation

See sections 7–9.

### F. Effort (metabolic rate M): architecture update, 7 November 2026

> **Built (7 November 2026):** M per minute from the camera + pose model + wristband IMU, as specified in
> `docs/agents/effort-tests-and-benchmark.md` (sections 8 and 11); code in `engine/workload/effort.py`.

**The goal, in one line.** The heat map is corrected by real WBGT sensors, so the heat at each worker is accurate.
The NIOSH limit (RAL or REL) also needs the worker's effort M, so M must be accurate too. The wristband watches the
body for anomalies and predicts the next 15 minutes; it is not used for M.

```
WBGT SENSORS ──► heat map corrected by real sensors ──► WBGT at each worker (accurate)
                                                                │
CAMERA:     activity, posture, walking speed, slope ──────┐     │
INSOLES:    load carried (kg), steps, standing/walking ───┼──► M (W ± error) ──► RAL / REL ──► flag when WBGT > limit
WRIST IMU:  how hard the arms move ───────────────────────┘
WRISTBAND:  heart rate, skin temperature ──► Agent 3 anomaly detection + core temperature in 15 min (XGBoost)
```

**Why not M from heart rate.** Heart rate rises with heat as well as with work (about 30–33 beats per minute per °C
of core temperature). M from heart rate would count the heat twice: once in the WBGT, once through the heart rate.
Movement and load do not react to heat.

**Each source does what it is good at:**

| Source | Gives | Who does the job |
|---|---|---|
| Camera (Agent 1) | Activity, posture, walking speed and slope (site plan), lifts per minute, lift height | ML (detection, pose, activity) + geometry |
| Smart insoles (e.g. Moticon, 50 Hz) | **Load carried** = force under the feet − body weight; steps; standing vs walking | Physics (subtraction); Yu, Li, Yang & Umer, ISARC 2018: 5.99 % load error, 0–8 kg bricks |
| Wrist IMU (raw 3-axis, ≥ 25 Hz) | Arm effort; movement when the camera can't see the worker | ML model (pre-trained on WEEE) |
| Wristband heart rate + skin temperature | Anomaly detection, heat strain, core temperature in 15 min | Agent 3 + the existing XGBoost forecast (not used for M) |

**How M is calculated:**

| Activity | Formula | Inputs |
|---|---|---|
| Walking with or without a load | Pandolf, Givoni & Goldman 1977: M = 1.5 W + 2.0 (W + L)(L/W)² + η (W + L)(1.5 V² + 0.35 V G), with W body mass (kg), L load (kg), V speed (m/s), G slope (%), η terrain | body mass, load (insoles), speed and slope (camera), terrain |
| Lifting and lowering | Garg, Chaffin & Herrin 1978 (*AIHA J* 39:661): prediction model for manual handling jobs; r = 0.95 and 10.2 % coefficient of variation against measured rates on 48 jobs | load (insoles), lifts per minute and lift height (camera) |
| Other tasks | Compendium MET range by activity, placed in the range by measured arm movement (wrist IMU) | camera + wrist IMU |
| Correction | A model trained on the gas-analyser benchmark (below) corrects the formulas' bias per activity | all of the above |

- **Pandolf's known bias:** it underpredicts by 12–33 % with modern heavy loads (Drain 2017). The US Army's newer
  LCDA equations (Looney 2019, 2022) are an option once checked against the original papers; open copies garble
  their exponents.
- **What insoles add:** load weight, the biggest unknown for the camera and the wrist (carrying spans 3.5–8 MET
  without it).
- **Limits of the insole paper:** 155 s of data, light loads only, unstable sensor signal, one worker per video.
  Their "workload" is joint strain (% of a joint's maximum strength), not metabolic rate; we use only their load
  measurement.

**Evidence so far (WEEE test, `energy-weee-test.md`).** 17 people, oxygen uptake measured by a gas analyser, every
model tested on people it never saw:

| Model | Mean error |
|---|---|
| Wrist movement only | 79 W |
| Wrist heart rate only | 109 W |
| Wrist + chest movement | 70 W |
| Wrist + chest movement + chest heart rate | 62 W |

- **Movement beats wrist heart rate:** better for 15 of 17 people (p = 0.0002).
- **The speed formulas** (ACSM, Pandolf) could not be judged fairly on WEEE: the treadmill slope and gait are not
  recorded, and the running data is cut short.

**Insole test (`energy-insole-test.md`).** Data: Slade et al. 2019 / Silder 2012–2013. 13 people, vest loads 0–28 kg,
slopes 0–10 %, gas analyser as reference, foot force from a force-measuring treadmill:

| Method | Error |
|---|---|
| Load weight from foot force | **0.86 kg** |
| Pandolf, true load | 61 W (12.9 %) |
| Pandolf, load from foot force | 62 W (13.0 %): the same |
| Foot force alone | 121 W |
| Foot force + slope (XGBoost) | **51 W (10.9 %)** |
| Pandolf + learned correction | 53 W (12.1 %) |

- **Slope is essential** (p = 0.006). On site it comes from the 3D site model at the worker's position.
- **Still to confirm with real insoles**, which are noisier than force plates, and on lifting and hand-carried
  loads.

**Benchmark against a portable gas analyser (needed before any accuracy claim).** See section 8, "Effort (M)
benchmark".

---|---|
| Wrist movement only | 79 W |
| Wrist heart rate only | 109 W |
| ISO 8996 heart-rate formula | 96 W |
| Wrist + chest movement | 70 W |
| Wrist + chest movement + chest heart rate | 62 W |

- **Movement clearly beats wrist heart rate:** better for 15 of 17 people (p = 0.0002).
- **Heart rate adds a proven gain only from a chest strap,** and only in this cool lab.

**Change to the design:**
1. **Effort comes from movement, not heart rate.** Wristband movement (IMU) + camera activity and kinematics → M in
   W with its typical error. The wristband must send raw 3-axis movement (25 Hz or more), not one activity count.
2. **Each source does what it is good at:**
   - **IMU:** how hard the worker moves (intensity, rhythm), even when the camera can't see them.
   - **Camera:** what they do (activity), and context such as carrying, posture and position.
   - **Heart rate:** stays with Agent 3 for heat strain (how the body copes), and is a check. Example: high heart
     rate with little movement → check the worker. It is not used for M while it is unclear how much of it is heat.
3. **The movement → M model is pre-trained on public data with measured oxygen uptake** (WEEE, CC BY 4.0), then
   re-trained on SOLGUARD's own site recordings with a portable gas analyser. Until then it is labelled as an estimate.
4. **Optional second sensor** (chest or thigh) for leg work, where the wrist sees little. Chest movement improved the
   error from 76 to 69 W per person (borderline).

---

## 4. Architecture (end to end)

```
Cameras (RTSP, 10–15 fps) ──► Edge box on site (no video stored or uploaded)
  1  Detection: people + site objects (fine-tuned on construction classes)
  2  Tracking: ByteTrack / BoT-SORT → track IDs
  3  Geometry: per-camera homography → site x, y (m), speed, zone, SOLWEIG cell   ──► Agent 2
  4  Pose: RTMPose top-down per track, keypoint confidence
  5  Features: angles, geometric features, hand–object distances (m), carrying cue
  6  Fast path: window classifier (trees + temporal network, ensemble) every 1 s
  7  Intensity head: speed, motion energy, repetition, trunk flexion
  8  Slow path (built 8 Nov 2026): InternVL3-1B + LoRA on track crops every ~30 s, blended into step 9
  9  Bouts: smoothing + fusion → activities with start/end/duration
 10  (REBA posture score removed 8 Nov 2026: used by no agent)
 11  Workload rules (versioned table) → ACGIH class probabilities + metabolic range
 12  Optional IMU: activity probs + intensity; fusion; track↔worker binding
 12b Effort M (built 7 Nov 2026; workflow: agent1-workflow.md): per minute, camera + pose model
     (hip/knee angles, speed, slope from the terrain model, hand heights) → pose + speed model (walking,
     side-on) / Pandolf / Garg / Compendium table; wristband movement model when the camera cannot see
     the worker → M in W ± error, last-hour average → RAL / REL. No load assumed. Heart rate is NOT an
     input to M (it rises with heat): it stays with Agent 3
 13  Message every 60 s → Central Heat-Risk Engine (cloud)
```

How this differs from the brief's pipeline:
- the geometry step comes early
- intensity is a parallel head, not derived from the class
- bouts make task changes explicit
- a fast + slow path is added
- the output is workload probabilities, never a single number.

---

## 5. Models, frameworks and tools

| Purpose | Choice | Notes |
|---|---|---|
| Detection | YOLO11 / RTMDet / D-FINE (benchmark) | Fine-tune on construction objects (SODA, MOCS, own) |
| Tracking | ByteTrack / BoT-SORT | Kalman + appearance |
| Pose | RTMPose (rtmlib, ONNX); MMPose for fine-tuning | Halpe-26 (with feet) or COCO-17 |
| 3D lifting (optional) | VideoPose3D / MotionBERT | For side views and better angles (Wang) |
| Fast classifier | XGBoost / scikit-learn; PyTorch TCN or Transformer | Ensemble |
| Slow path | InternVL3-1B or Qwen2.5-VL-7B + LoRA (Chen's DA-VLF recipe) | GPU only |
| IMU | XGBoost / 1D-CNN on windowed signals | VTT-ConIoT (activity); WEEE (effort M, measured oxygen uptake) |
| Annotation | CVAT (tracks + per-frame action attribute), Label Studio | Self-hosted |
| Edge runtime | ONNX Runtime, TensorRT; NVIDIA Jetson Orin or x86 + GPU | |
| Experiment tracking | MLflow-style registry | Model cards per release |

---

## 6. Output contract to the central engine

One message per worker (or anonymous track) every 60 s:

```json
{
  "agent": "workload-activity", "version": "0.1.0", "model": "fast-xgb-2026.11", "rules": "workload-rules-1.0",
  "ts": "2026-11-02T14:05:00+01:00", "window_s": 60,
  "subject": {"track_id": "cam2-17", "worker_id": "W-031", "id_link": "imu-match", "id_conf": 0.86},
  "location": {"x_m": 41.2, "y_m": 18.7, "zone": "A", "camera": "cam2", "kind": "measured"},
  "activity": {"current": "carrying", "probs": {"carrying": 0.71, "walking": 0.22, "idle": 0.07},
               "bouts": [{"label": "digging", "start": "14:01:10", "end": "14:03:40", "conf": 0.8}], "kind": "predicted"},
  "intensity": {"speed_mps": 1.1, "motion_energy": 0.42, "repetition_per_min": 18, "trunk_flexion_pct": 35,
                "carrying_detected": true, "load_class": "unknown", "source": "fused", "kind": "measured"},
  "posture": {"reba": 7, "reba_fuzzy": 6.6, "risk": "medium", "kind": "derived"},
  "workload": {"class_probs": {"rest": 0.0, "light": 0.05, "moderate": 0.35, "heavy": 0.5, "very_heavy": 0.1},
               "class": "heavy", "metabolic_w": [330, 470], "method": "ISO8996-L2+Compendium", "kind": "heuristic"},
  "quality": {"visible_frac": 0.82, "kp_conf": 0.71, "fps": 12, "stale_s": 3, "coverage_frac": 0.9,
              "confidence": 0.74, "flags": ["low_light"]}
}
```

**The central engine must:**
- check the timestamps and freshness (`stale_s`)
- use the workload class probabilities rather than only the arg-max
- prefer heart-rate-based metabolic estimates (ISO 8996 Level 3, Agent 3) for individuals when available
- treat `kind: heuristic` values as priors.

---

## 7. Datasets

| Dataset | Content | Licence | Use |
|---|---|---|---|
| **VTT-ConIoT** (Zenodo 4683703) | 13 workers, 16 activities, 3 IMUs @100 Hz + video pose keypoints | CC BY 4.0 | Wrist/IMU branch; pose-based classifier; camera + IMU fusion tests |
| **SARD** (Zenodo 19926448, 2026) | 748 site clips, 11 activities, 27 human–object interactions; 67k frames with 1M person boxes | CC BY 4.0 | Activity and human–object training/benchmark (8.3 GB core set) |
| Construction Motion Data Library (Sci. Data 2022) | 6,131 skeleton samples | Open | Skeleton pre-training |
| Worker pose/activity benchmark (Emerald) | Bricklaying, transporting, rebar tying, shovelling… | Check | Benchmark |
| COA / CMA (Chen; Yang et al. 2023) | 8 rebar/brick actions; 7 safety actions | On request | Few-shot VLM tests |
| SODA, MOCS | Site object detection (person, rebar, brick, board, cart, scaffold…; machines) | Check | Object detector fine-tuning |
| PAMAP2 | IMU + heart rate + activities with known intensity | CC BY 4.0 | Intensity → MET calibration |
| **SOLGUARD site data** | Consented recordings from pilot sites, labelled in CVAT | Own | The product's main training set |

---

## 8. Evaluation

- **Detection:** mAP50–95 per class.
- **Tracking:** HOTA, IDF1, ID switches per minute.
- **Activity:**
  - per-class precision, recall and F1; macro-F1; confusion matrix
  - segment F1@IoU 0.5 and edit score (task changes)
  - transition latency
  - **leave-one-site-out, leave-one-subject-out and leave-one-camera-angle-out**
- **Robustness:** by person height in pixels, occlusion, light, PPE and angle.
- **Workload:**
  - class accuracy and quadratic-weighted κ vs a reference (heart-rate ISO 8996 Level 3 in the field; indirect calorimetry in the validation study)
  - MAE of the metabolic midpoint (W, W/m²)
  - probability calibration (expected calibration error)
  - share of time with a valid estimate.
- **Fusion:** gain of camera + IMU over each alone, especially under occlusion.
- **Effort (M) benchmark against a portable gas analyser** (reference: oxygen uptake, ISO 8996 level 4, about 5 %):
  - **Equipment per worker:** portable gas analyser on a face mask (e.g. COSMED K5 or VO2 Master), smart insoles,
    our wristband (raw 3-axis movement ≥ 25 Hz, heart rate, skin temperature) and the site cameras, all on one clock.
  - **Workers and tasks:** 20–40 workers; walking with and without loads (known weights, e.g. 10/20/25 kg);
    lifting and lowering (known weight, rate and height); carrying; shovelling; climbing; overhead and floor work;
    rest breaks. Known slope and speed for the walking parts. Warm conditions included.
  - **Methods compared, minute by minute, on the same workers:**
    1. camera only (Compendium + movement);
    2. camera + insoles (Pandolf / Garg with the measured load);
    3. camera + insoles + wrist IMU (+ bias correction);
    4. ISO 8996 heart-rate formula, without and with the heat part removed (to show how far heat inflates it);
    5. the register's typed effort (today's fallback).
  - **Measures:**
    - mean error (W) and bias;
    - Bland–Altman limits of agreement: the range 95 % of errors fall in, the standard way to compare two methods;
    - error per task, per load and per heat level;
    - how often the effort class is right (light / moderate / heavy);
    - the resulting error in RAL/REL in °C, which is what matters for the flag.
  - **Fair test:** always on workers the model never saw (leave one person out), and on a second site if possible.
  - **Pass rule:** the chosen method must be within 10–15 % of the analyser (ISO 8996 level 3 accuracy) and better
    than the methods below it. Otherwise the limit uses the cautious upper end of the estimate.
  - **Needs:** ethics approval, worker consent, and a university or occupational-health partner.
- **System:** fps and latency on the edge box, uptime, offline buffering.

---

## 9. What v0.1 implements, and its results

**Code:**
- `engine/workload/`: video, perceive, geometry, features, activity, posture, workload + `rules.yaml`, imu, contract, agent, study, sard.
- API endpoints in `engine/heatsim/analysis_api.py`.
- The "Site cameras" panel and workload chips in the dashboard (`web/src/Cameras.tsx`).
- 15 unit tests.
- Models with cards in `engine/data/models/workload/`.

**Results** (`docs/agents/agent1-results.json`; leave-one-worker-out on VTT-ConIoT unless stated):

| Test | Result |
|---|---|
| Camera (pose), 7 workload activities | 87.9 % accuracy, macro-F1 0.87 |
| Camera, 6 published groups / 16 tasks | 93.5 % / 80.7 % (published IMU baselines 89 % / 78 %) |
| Wrist IMU / three IMUs, workload activities | 69.1 % / 79.6 % |
| Camera + wrist IMU fused | 88.6 %; with 40 % of camera windows lost: 100 % coverage at 80.7 % (camera alone: 60 % coverage) |
| Workload class unchanged by recognition errors | 88.1 % exact, 95.6 % within one class, κ 0.81 (not a metabolic validation) |
| Wristband ↔ track binding by motion | Not validated on VTT (unsynchronised streams): 13.6 % top-1 vs 7.7 % chance |
| Real footage (SARD, 118 clips), trained on SARD, clip-grouped 10-fold | 70.3 % (carry, climb, dig/shovel, hand-tool) |
| VTT-only model on real footage | 5.8 %: site data is essential |
| Shipped combined model (VTT + SARD, equal weights) | 84.5 % overall; 51 % on real-footage windows (mean F1 0.60) |

### v0.2 update (same day): automatic identity and appearance

**Workers are now recognised automatically from their wristband GPS** (`engine/workload/identity.py`).
1. Each camera is calibrated once: one spot at a time: a spot on the ground in its picture, then the same spot on the site map (4 spots or more).
2. Every tracked person then has a trail on the map.
3. The trail is compared with each worker's GPS trail.
   - GPS errors are treated as slowly drifting.
   - Broken track pieces are stitched only when unambiguous.
   - A link is made only when one worker is clearly most likely (≥ 0.8).
   - Hand links always win.
4. Simulation results: 8 workers, 2 pairs side by side, broken tracks.

| Wrist GPS error | Track time linked automatically | Links correct |
|---|---|---|
| 3 m | 96 % | 99.8 % |
| 5 m | 88 % | 99 % |
| 8 m | 80 % | 98 % |
| 12 m | 62 % | 94 % |

The full chain was checked through the engine: calibrate a camera, analyse a clip, feed GPS, and the right worker is linked at 98.5 %.

**Appearance (X-CLIP) is now the main activity signal** (`engine/workload/appearance.py`). Pose features cannot see tools and materials; a video-language model pretrained on large video collections can.

Results on real footage from held-out source videos (SARD, 954 windows, 141 source videos):

| Method | Accuracy | Macro-F1 |
|---|---|---|
| Pose model | 68.9 % | 0.68 |
| X-CLIP zero-shot, **no training at all**, choosing among all 11 activities | 71.0 % | 0.77 |
| **X-CLIP + trained layer (shipped)** | **90.8 %** | **0.91** |

A trained layer decides among the activities with real training examples (carrying, climbing, digging/shovelling, hand-tool work). Zero-shot covers the rest: walking, idle, lifting, pushing, floor work, overhead work, machinery.

**Other findings:**
- **More data for the pose model** (VTT + CMDL from many camera angles + HMDB51 + SARD) did **not** help real footage. Real footage dropped from 62.5 % to 46 %, and a pose model trained without site footage reached only 14 %. Pose stays for intensity, posture and fallback only.
- **Grouping correction:** SARD clips cut from the same source video were split across training and test before, so the earlier 70 % was optimistic. It is now 62.5 % to 68.9 % for pose, depending on how many clips are used.
- **Engine robustness:**
  - PyTorch and XGBoost crash or deadlock each other in one process on macOS, so detection, tracking, pose and X-CLIP now run in a separate worker process (`run_clip.py`).
  - Old engine processes were piling up after restarts.

**Final retraining** (all 456 downloaded clips; 2,287 windows from 304 source videos; overhead work added):
- X-CLIP + trained layer: **89.1 %** (macro-F1 0.87).
- Zero-shot: 58.9 % (0.59).
- Pose: 63.1 % (0.62).

**Still open:**
- **Zero-shot accuracy for walking, idle, lifting, pushing, floor work and machinery** has no labelled real-site video to test against yet.
- **Metabolic validation** still needs a calorimetry field study.
- **GPS matching** is validated in simulation and through the engine plumbing, but not yet on a real site with real wristbands.

## 10. Product roadmap

| Stage | Goal | Exit criterion |
|---|---|---|
| **v0.1** | Full chain on recorded video and the public dataset; contract live in the dashboard | End-to-end run; tests green; model cards; licence register |
| **v0.5 pilot** | 1–2 real sites, edge box, 4–8 cameras, shadow mode | Tracking and activity targets met on the pilot site; no video leaves the site |
| **v1.0** | Paid pilots; per-site adaptation workflow; IMU fusion; field validation study | Leave-one-site-out targets on ≥ 5 sites; ethics-approved validation protocol |
| **v2.0** | Scale: multi-tenant cloud, fleet management, over-the-air updates, published validation | Published accuracy; compliance file; licences settled; unit cost per camera known |

**Per-site adaptation workflow:**
1. Calibrate the ground plane.
2. Record 20–30 min.
3. Slow-path pre-labels.
4. Human review in CVAT.
5. Fine-tune.
6. Run in shadow mode until site metrics pass.

**Validation study (v1.0):**
- 20–40 workers across trades, with portable indirect calorimetry (e.g. COSMED K5), chest-strap heart rate and IMU.
- It compares camera, IMU, fused, and fused + heart rate, and is peer-reviewed. Until then workload is sold as an *estimate with confidence*.

---

## 11. Risks, limits and compliance

- **Physics limits:** no load weight, force or measured metabolic rate from video; heart rate outranks video for individuals.
- **Cross-site drop:** site calibration, a little site data and a release gate on unseen sites.
- **Occlusion and conditions:** quality flags, IMU fallback, heart rate and register defaults.
- **Privacy by design:**
  - process on site and never store video; no face recognition
  - identity only through consenting devices
  - supervisors see activity and workload class only
  - retention limits, a DPIA per customer, worker information and consultation.
- **Laws:** GDPR, Swiss nFADP, Korea PIPA.
- **EU AI Act:**
  - Emotion recognition at work is banned, and SOLGUARD never infers emotion.
  - Worker-monitoring AI for task allocation or performance is high-risk (Annex III). SOLGUARD is health-and-safety only, by contract and design, but plans for high-risk duties anyway (risk management, logs, human oversight, documentation).
  - Application dates are disputed (August 2026 vs December 2027) and to be confirmed on EUR-Lex.
- **Medical-device boundary:** occupational-safety decision support, no diagnosis; to be confirmed with regulatory counsel.
- **Licences:** tracked in `docs/agents/licences.md` and settled at public launch (decision of the founder).
- **Open research questions:**
  - window length per activity
  - trees vs graph networks on small data
  - the value of synthetic data
  - wrist vs hip IMU for construction
  - how well workload class transfers between trades.

---

## References

- Kim S., Lee J., Jeong K., Lee J. (2026). Sequence-based framework for construction worker action recognition using context-aware synthetic data. *Automation in Construction* 184, 106856.
- Kikuta T., Chun P. (2024). Development of an action classification method for construction sites combining pose assessment and object proximity evaluation. *J. Ambient Intell. Humaniz. Comput.* 15, 2255–2267.
- Wang Z., Wang W., Chen J., Zhang X., Miao Z. (2023). Posture risk assessment and workload estimation for material handling by computer vision. *Int. J. Intell. Syst.* 2023, 2085251.
- Ishioka H., Weng X., Man Y., Kitani K. (2020). Single camera worker detection, tracking and action recognition in construction site. *Proc. 37th ISARC*, 653–660.
- Chen Q., Yin X., Gong Y., Seo J. (2026). Automated worker action recognition in construction videos via domain-adapted vision-language fusion. *Automation in Construction* 187, 106932.
- Gong Y., Seo J., Kang K.-S., Shi M. (2025). Automated recognition of construction worker activities using multimodal decision-level fusion. *Automation in Construction* 172, 106032.
- Mäkelä S.-M. et al. (2021). Introducing VTT-ConIoT: a realistic dataset for activity recognition of construction workers using IMU devices. *Sustainability* 14(1), 220; data: doi:10.5281/zenodo.4683703.
- ISO 8996:2021, Ergonomics of the thermal environment: determination of metabolic rate.
- ACGIH, TLVs for heat stress and strain (metabolic rate classes).
- Ainsworth B. et al., Compendium of Physical Activities.
- Hignett S., McAtamney L. (2000). Rapid Entire Body Assessment (REBA). *Applied Ergonomics* 31, 201–205.
- Yu Y., Li H., Yang X., Umer W. (2018). Estimating construction workers' physical workload by fusing computer vision and smart insole technologies. *Proc. 35th ISARC*, Berlin.
- Pandolf K.B., Givoni B., Goldman R.F. (1977). Predicting energy expenditure with loads while standing or walking very slowly. *J. Appl. Physiol.* 43, 577–581.
- Garg A., Chaffin D.B., Herrin G.D. (1978). Prediction of metabolic rates for manual materials handling jobs. *AIHA J.* 39(8), 661–674.
- Drain J.R. et al. (2017). The Pandolf equation under-predicts the metabolic rate of contemporary military load carriage. *J. Sci. Med. Sport* (volume and pages to be checked).
- Gashi S., Min C., Montanari A., Santini S., Kawsar F. (2022). A multidevice and multimodal dataset for human energy expenditure estimation using wearable devices (WEEE). *Scientific Data* 9, 537.
