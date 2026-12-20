# Licence register (SOLGUARD)

Development uses the best tools available. Licences are settled **at public launch** (founder's decision, 2 November 2026). This register lists every third-party model, library and dataset SOLGUARD depends on, its licence, and what launch requires. Each component sits behind a small interface, so it can be replaced without touching the rest.

Status: **keep** (permissive, attribution only) · **buy** (commercial licence needed for a closed product) · **replace** (swap before launch) · **check** (verify terms).

## Models and libraries

| Component | Used for | Licence | Launch action |
|---|---|---|---|
| Ultralytics YOLO11 + trackers (BoT-SORT/ByteTrack integration) | Person/object detection and tracking (Agent 1) | AGPL-3.0 | **buy** an Ultralytics enterprise licence, or **replace** with RTMDet / D-FINE (Apache-2.0) + ByteTrack (MIT) |
| RTMPose (body7 ONNX weights), rtmlib | 2D body pose (Agent 1) | Apache-2.0 | keep (check weight terms per checkpoint) |
| ONNX Runtime | Inference | MIT | keep |
| **kornia** (ALIKED keypoints + LightGlue matcher) | Automatic camera calibration (`workload/camreg.py`) | kornia Apache-2.0; ALIKED weights BSD-3-Clause; LightGlue (ALIKED) weights Apache-2.0 | keep (**check** the weight cards at launch). SuperPoint is deliberately **not** used: its weights are for non-commercial research only |
| **peft** | Loading the LoRA add-on of the slow path | Apache-2.0 | keep |
| **MLflow** | Agent 1 lifecycle: evaluation runs, comparison, approval gate (`workload/mlops.py`) | Apache-2.0 | keep |
| **Evidently** (own environment `.venv-monitor`) | Daily drift reports (`workload/monitor_drift.py`) | Apache-2.0 | keep |
| **pycocotools** | COCO keypoint scoring of the pose model | BSD-2-Clause | keep (evaluation only) |
| **Ollama** | Local / Kaggle runtime for open judge models | MIT | evaluation only |
| **Qwen3-30B-A3B-Thinking-2507** | LLM judge (blind workflow check), run on Kaggle | Apache-2.0 | evaluation only |
| **CHVG dataset** (figshare 10.6084/m9.figshare.19625166) | Person-detection test set (1,699 site photos) | CC BY 4.0 | keep (attribution: Ferdous & Ahsan 2022, PeerJ CS 8:e999) |
| **COCO val2017 keypoints** | Pose test set | annotations CC BY 4.0; images from Flickr under their own licences | evaluation only |
| **MediaMTX** (+ ffmpeg) | Test only: a looping clip served as a live camera stream on the Mac | MIT (MediaMTX); ffmpeg LGPL/GPL build from Homebrew | test tool, not shipped |
| **anthropic** (Python SDK) | LLM judge in the Agent 1 evaluation (`workload/eval_agent1.py`); not in the product | MIT | keep (evaluation only); API use under Anthropic's commercial terms |
| **langsmith** (Python client) | Optional: evaluation datasets and experiments | MIT (client); the LangSmith service has its own terms | evaluation only; **check** the service terms and data location before sending data |
| OpenCV (opencv-python-headless) | Video reading, homography | Apache-2.0 | keep |
| XGBoost, scikit-learn, NumPy, SciPy, pandas | Classifiers, maths | Apache-2.0 / BSD | keep |
| PyTorch, torchvision | Ultralytics backend; temporal models | BSD | keep |
| InternVL3 (planned slow path) | Site-adapted video VLM | MIT (per model card) | **check** each checkpoint |
| Qwen2.5-VL-7B (alternative slow path) | Video VLM | Apache-2.0 | keep |
| **X-CLIP** (microsoft/xclip-base-patch32) | Appearance path: activity from worker crops (zero-shot + trained probe) | MIT | keep (check the weights' card; trained on Kinetics-400: research dataset of YouTube clips) |
| **InternVL3-1B** (OpenGVLab/InternVL3-1B-hf) + our LoRA add-on | Activity check every ~30 s per worker (DA-VLF style); tested on Kaggle, see docs/agents/vlm_comparison.json | MIT (model card); its language part is Qwen2.5-0.5B (Apache-2.0) | keep (**check** the card at launch) |
| PEFT (LoRA) | Training the add-on | Apache-2.0 | keep |
| Hugging Face transformers, safetensors | Loading X-CLIP | Apache-2.0 | keep |
| Qwen2.5-VL-3B | — | Qwen Research Licence (non-commercial) | do not ship |
| UMEP / QGIS | Heat simulation (site level) | GPL-2.0+ (QGIS), GPL (UMEP plugin) | **check**: runs as a separate process; keep it out of linked proprietary code |
| WebODM / ODM | Drone photogrammetry | AGPL-3.0 | **check**: run as a separate service, or buy/replace for SaaS |
| Leaflet, three.js, React, Recharts | Dashboard | BSD-2 / MIT | keep |

## Datasets and trained models

| Dataset | Used for | Licence | Launch action |
|---|---|---|---|
| VTT-ConIoT (Zenodo 4683703) | Agent 1 pose and IMU models, benchmarks | CC BY 4.0 | keep (attribution: VTT Technical Research Centre of Finland) |
| CMDL (figshare 10.6084/m9.figshare.20480787, construction-related subset) | Pose model: motions projected to 2D from many viewpoints | CC BY 4.0 (its sources: CMU mocap permitted, HDM05 CC BY-SA 3.0, Berkeley MHAD BSD-2, SBU ODbL) | keep with attribution; CC BY-SA/ODbL share-alike terms apply to derived data, **check** |
| HMDB51 2D skeletons (pyskl, OpenMMLab) | Pose model: idle, walking, climbing, picking up, pushing | Skeletons from HMDB51 (videos from movies and web; research use) | **check**: research-only video source |
| SARD (Zenodo 19926448) | Agent 1 real-footage test and training | CC BY 4.0 (videos are public clips: **check** source terms before commercial training) | check |
| COA / CMA (Chen et al. 2026; Yang et al. 2023) | Not used yet | On request | written licence before use |
| Kikuta & Chun data (NILIM) | Not used | Restricted | — |
| **PROSPIE** (Loughborough, doi:10.17028/rd.lboro.26076577) | **Existing worker heat model** (`engine/worker/heat_model.py`) | **CC BY-NC 4.0 (non-commercial)** | **buy** a commercial licence from Loughborough, or **replace** with own consented field data |
| Kim & Ham digitised data, validation sets | Site heat validation | Paper data (fair use for research) | check |
| **Slade et al. 2021** wearable sensor set (simtk.org/projects/energy-est) | Effort model `pose_speed` (camera hip/knee angles + speed → M) | MIT use agreement (SimTK project) | keep (attribution: Slade, Kochenderfer, Delp, Collins 2021, *Nat Commun* 12:4312); **check** the SimTK agreement text at launch |
| **WEEE** (Zenodo 6420886) | Effort model `wrist` (wristband movement → M) | CC BY 4.0 | keep (attribution: Gashi et al. 2022, *Sci Data* 9:537) |
| Slade et al. 2019 (github.com/pslade2/EnergyExpenditureEstimation) | Insole test only (not in the product) | No licence file in the repository; the article says CC0 | **check** before any product use |
| SOLGUARD site data | Product training (future) | Own (worker consent, DPIA) | keep |

## Also before launch
- **Face-based fatigue detection (planned):** the EU AI Act bans emotion recognition from faces at work (since 2 Feb 2025), with an exception for medical or safety reasons. Detecting physical fatigue for heat safety should fall under that exception. It must be designed, documented and labelled as a safety measure for physical states, never as emotion or mood. Worker consent and a DPIA are required, and camera stills keep faces only for this purpose. Legal check before launch.
- Freedom-to-operate patent search (worker activity recognition, heat-strain monitoring, wearable + camera fusion).
- Model cards for every shipped model (`engine/data/models/workload/*.card.json`).
