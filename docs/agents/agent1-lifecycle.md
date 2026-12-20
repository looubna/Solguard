# Agent 1 model lifecycle

8 November 2026. The lifecycle has 5 stages, each with its tool, and repeats when data or models change:

1. **select** (Hugging Face model cards)
2. **test on labelled data**
3. **evaluate and compare** (MLflow)
4. **approve** (quality and safety gates)
5. **monitor** (LangSmith, Evidently, MLflow)

| Part | Code |
|---|---|
| Registry and gates | `engine/workload/mlops.py` |
| Tests | `eval_yolo.py`, `eval_pose.py`, `eval_agent1.py` |
| Import of earlier tests into MLflow | `mlops_import.py` |
| Monitoring | `monitor_drift.py`, `live_trace.py`, `lifecycle.py` |
| Gate result | `docs/monitoring/gate_latest.json` |

## Words used

| Word | Meaning |
|---|---|
| **Ground truth** | The correct answer, labelled by people (e.g. a box around each person in a photo). |
| **Precision / recall** | Of what the model found, how much was right / of what was there, how much the model found. |
| **mAP50** | Detection quality over all confidence levels, counting a box as right when it overlaps the true box by at least half. |
| **Keypoint AP** | The standard COCO score for body points: how close the 17 predicted points are to the labelled ones. |
| **Macro-F1** | The balance of precision and recall, averaged over activities so that rare ones count as much as common ones. |
| **MAPE** | Mean absolute percentage error, e.g. 10 % = effort is off by a tenth on average. |
| **Cohen's kappa** | Agreement between two raters *beyond what chance would give*: 1 = perfect, 0 = no better than chance. |
| **Fleiss' kappa** | The same for more than two raters. |
| **False acceptance** | The judge says a broken trace follows the workflow. This is the dangerous judge error. |
| **Drift** | Today's data looks different from the data the models were tested on. |
| **MLflow** | A local store where every test run is saved with its settings, results and files, and can be compared. |
| **Evidently** | A tool that compares today's data with the test data and reports what changed. |
| **LangSmith** | An online service that stores each analysed minute as a step-by-step trace. |

## 1. Select pretrained model

Each model Agent 1 runs is listed with where it comes from, its licence, what its makers published, and the alternatives (`mlops.REGISTRY`).

| Part | Model | Source | Licence |
|---|---|---|---|
| Person detection | YOLO11m (COCO) | Ultralytics (Hugging Face: Ultralytics/YOLO11) | AGPL-3.0: enterprise licence needed to sell |
| Body pose | RTMPose-m (body7) | OpenMMLab | Apache-2.0 |
| Fast activity | X-CLIP base + our probe | microsoft/xclip-base-patch32 | MIT |
| Slow activity | InternVL3-1B + our LoRA | OpenGVLab/InternVL3-1B-hf | MIT (+ Apache-2.0) |
| Effort | our XGBoost models | trained on Slade 2021 and WEEE | own; data MIT agreement / CC BY 4.0 |

## 2–3. Test on labelled data, evaluate and compare (MLflow)

Every run is in MLflow: one experiment per part, with settings, results and plots (PR curves, confusion matrices, per-class scores).

| Part | Test set (ground truth) | Result: model in use | Compared with |
|---|---|---|---|
| **Person detection** (Ultralytics validation) | **CHVG**: 1,699 real construction-site photos, 4,674 labelled people (CC BY 4.0). The model never saw them. | **YOLO11m:** precision 0.911, recall **0.902**, mAP50 0.945; recall 0.917 at Agent 1's setting (confidence 0.3) | YOLO11s: recall 0.883, mAP50 0.934 |
| **Body pose** | COCO val2017: 2,346 images, 6,352 labelled people | **RTMPose-m:** keypoint AP **0.747** (medium-size people 0.716), 21 ms per person on the Mac | (published values on the project page) |
| **Activity** | 3,157 worker clips, 5 folds, video sources never seen in training | **InternVL3 + LoRA:** macro-F1 **0.812**, accuracy 0.838 | X-CLIP + probe 0.716 / 0.753; InternVL3 untrained 0.531 |
| **Effort M** | Slade 2021 (13 people) and WEEE (17 people), gas analyser | **pose + speed:** 10.0 % (walking 10.3 %) | speed formula 24.9 %; wristband 37.6 % |
| **NIOSH decision** | the same people × 29 WBGT values × acclimatized or not × 3 clothing types | **pose + speed:** 97.8 % right, **missed exceedances 1.1 %** | fixed 300 W: 91 % right, 7.8 % missed |
| **Workflow** (9 rules) | 110 traces: 55 real live minutes + 55 copies with one planted error each | rule checker: 55/55 errors caught, 55/55 clean passed | — |
| **Calibration** | rendered camera views with known positions | with a pin: 4 of 6 passed, median ground error 0.26 m | without a pin: 3 of 6 |

**Error analysis (worst cases, in MLflow):**
- **Activity:** "standing still" is weakest: F1 0.26 for X-CLIP. The slow model mainly fixes walking and standing still.
- **Pose:** medium-size (distant) people score lower than large ones (0.716 vs 0.795).
- **Detection:** the smaller YOLO misses about 2 % more people.

### LLM judge quality (with the measures you added)

| Judge | Kappa (990 rule judgements) | Safety-critical FAILs agreed | **False acceptance** | False rejection | Rule agreement |
|---|---|---|---|---|---|
| Claude Opus 5.5 (blind, by hand) | **0.99** | **38 / 38** | **0 %** | 0 % | 99.9 % |
| Qwen3-30B-A3B-Thinking-2507, run 1 (blind, Kaggle 2×T4, 4-bit, ≈99 s per trace) | 0.75 | **38 / 38** | **5.5 %** (3 of 55) | 27 % (15 of 55) | 96.8 % |
| Qwen3-30B-A3B-Thinking-2507, **run 2** (rules with explicit PASS/FAIL, ≈87 s per trace) | **0.99** | 37 / 38 | 1.8 % (1 of 55) | **0 %** | 99.9 % |
| Qwen3-30B-A3B-Thinking-2507, **run 3** (decision rule R8 compares the numbers itself, ≈89 s per trace) | **0.99** | **38 / 38** | **0 %** | **0 %** | 99.9 % |
| **Hybrid** on run 3 (code decides the 6 safety rules, Qwen the other 3, disagreements go to a person) | **0.99** | **38 / 38** | **0 %** | **0 %** | 99.9 % |

- **Kappa per rule:**
  - Claude: 1.00 on 8 rules; 0.94 on "close to limit" (the one miss).
  - Qwen: 1.00 on 5 rules; 0.88–0.93 on limit value and decision; 0.74 on slow triggers; **0.05 on activity source**.
- **What Qwen got wrong (all in LangSmith with its reasons):**
  - Rule R1, activity source: 25 false alarms and 3 misses. It marked "vlm+" without a check in the same minute as an
    error, but that is allowed, because a check up to 30 s before still counts. The written rule did not say so. It is
    clarified now, so the next run reads it right.
  - Everything else: only 4 wrong judgements.
  - Every safety-critical failure was caught (38/38).
- **What this shows:**
  - Qwen as it ran does **not** pass the judge gates (kappa 0.75 < 0.80; false acceptance 5.5 % > 0).
  - Its errors come mostly from one ambiguous rule. This is the same thing the two-person labelling would reveal.
  - The rule text is fixed, and a re-run on Kaggle takes about 3 hours.
- **Run 2 (same traces and settings, clearer rule text):** 989 of 990 judgements right. The one miss is serious: a
  worker at WBGT_eff 31.2 °C with a limit of 28.6 °C was stated "below" (planted error), and Qwen checked that the
  statement matched the `below` field but did not compare the two numbers. Qwen still fails the two safety gates (safety
  FAILs 100 %, false acceptance 0 %).
- **Run 3 (8 Nov 2026, decision rule R8 now says: compare WBGT_eff with the limit yourself, do not trust the `below` field):**
  - Qwen catches J038 ("31.2 is not below 28.6, so below should be false"). All 38 safety FAILs caught, false acceptance 0 %, false rejection 0 %.
  - **Qwen alone now passes both judge gates** (kappa ≥ 0.80, false acceptance 0).
  - One wrong judgement left (J075, close-to-limit, not a safety rule): the trace has no M error, so the rule says use
    10 %, but Qwen used 30 %. That trace already fails for its planted error, so its overall verdict is still right.
    The hybrid judge sends this one disagreement to a person.
  - The first attempt of run 3 stopped after 20 s because the Ollama download failed; the notebook now checks that
    Ollama is really installed and retries (same Ollama version 0.40.15 as runs 1-2).
- **Safety-critical rules** are those that can change the below/above answer: limit type, limit value, clothing, decision, load, effort method.
- **Inter-human agreement:** a 30-trace sheet for two people is ready but not yet filled in, so the reference labels' ambiguity is **not measured**.

## 4. Approve for deployment (quality thresholds, safety checks)

`python -m workload.lifecycle gate` reads the latest MLflow runs and checks each gate. A safety gate can never be waived. **Result: APPROVED; all safety checks pass.**

| Gate | Threshold | Value | |
|---|---|---|---|
| Person recall (CHVG) | ≥ 0.90 | 0.902 | pass (close) |
| Pose keypoint AP (COCO) | ≥ 0.65 | 0.747 | pass |
| Activity macro-F1, unseen sources | ≥ 0.75 | 0.812 (slow model) | pass |
| Effort error, walking | ≤ 15 % | 10.3 % | pass |
| **Missed exceedances** (safety) | ≤ 2 % | 1.1 % | pass |
| **Planted workflow errors caught** (safety) | 100 % | 100 % | pass |
| Judge rule agreement | ≥ 95 % | 99.9 % | pass |
| Judge kappa | ≥ 0.80 | 0.99 (Claude); Qwen 0.75 would fail | pass |
| **Judge agreement on safety FAILs** (safety) | 100 % | 100 % | pass |
| **Judge false acceptance** (safety) | 0 % | 0 % (Claude); Qwen 5.5 % would fail | pass |

**Approved by the project owner on 8 Nov 2026:** the pose gate (≥ 0.65) and the judge-kappa gate (≥ 0.80), added to the first list.

**Caveats:**
- **Person recall passes only just.** Any detector change must re-pass this.
- **The activity gate uses the slow model.** The fast model alone (0.716) would fail it, so the fast model must never run on its own as the final answer.

## 5. Monitor in production (LangSmith, Evidently, MLflow)

| What | Tool | When | Output |
|---|---|---|---|
| Every live worker-minute (activity with slow-check reasons → effort inputs → M) | **LangSmith**, project `solguard-agent1-live` | as it happens, in the background; only numbers and activity names | step-by-step traces; tested with 12 recorded live minutes |
| Has today's data drifted from the test data? | **Evidently**, in its own environment (it needs pandas < 3) | every day at 02:30 per site | HTML report `docs/monitoring/<site>/drift_<day>.html` + JSON |
| Daily numbers (drifted share, mean confidence, effort, slow-check share, model hash) | **MLflow**, experiment `agent1-monitoring` | daily | time series |
| **Re-evaluate** | `workload/lifecycle.py` | when drift is found or a model file changes | reruns detector, pose, decision and workflow tests, then the gate. The activity model is re-tested on Kaggle by hand |

**Drift columns:**
- activity mix, activity source, camera view confidence, person size, effort M, speed;
- slow checks done, and **slow/fast disagreement**, which signals trouble even without labels.

**Drift checked on real data:** the site's older uploaded clips (cameras cam3/cam9) against the live-test reference were flagged as **drifted in all 5 columns**, e.g. view confidence 0.28 vs 0.05 and effort 218 vs 244 W. The report finds that the cameras differ. Before relying on drift alerts, the reference should be rebuilt from each site's own first approved week.

## Improvements made after the first approval (8 November 2026)

**1. Poor camera view.**
- **View confidence** = how well the camera sees the worker (0–1): visible body share × body-point certainty × person size.
- Below **0.3**, body pose is no longer used for effort (no gait model, no lift heights). M comes from the activity and the
  ground speed (from the person's box, not the pose). Its error range is widened ×1.5, and the track shows
  "poor view: effort range widened".
- On the site's own clips, **22 of 31 camera minutes** were poor view. Their M did not change, because pose was not
  used there anyway, but the range widened from ±62 W to ±94 W (median). Most of the site's footage is from far away
  or partly hidden: camera placement matters.

**2. The close-to-limit warning uses each method's own error.**
- **Close to the limit** = the margin is smaller than the change in the limit an error of M would cause.
- Before, every method was assumed to be 10 % off. Now each uses its own typical error (camera pose + speed 10 %,
  speed formula 13 %, camera activity 20 %, register or default 30 %, wristband 38 %).
- Share of **wrong answers** the warning catches (gas-analyser M as truth):

| M source | Error used | Caught before | **Caught now** | Answers flagged |
|---|---|---|---|---|
| Camera pose + speed (walking) | 10 % | 68 % | 68 % | 4 % |
| Wristband only | 38 % | 26 % | **67 %** | 18 % |
| Camera activity + speed | 20 % | 24 % | **40 %** | 10 % |
| No measurement (300 W) | 30 % | 16–25 % | **37–56 %** | 15 % |

- **The cost:** a less exact method raises the warning more often (up to 18 % of answers for the wristband). This is
  intended. An unsure answer near the limit should be checked, not trusted.
- The rule R9 the judge checks now uses the trace's own `m_rel_err` (0.10 when a trace has none).
- **Gate re-run: APPROVED, all safety checks pass.** 110 engine tests pass.

## How to look at it

- **MLflow:** `cd engine && .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`, then open http://127.0.0.1:5001.
- **LangSmith:** smith.langchain.com.
  - Tracing → `solguard-agent1-live`: the live minutes.
  - Datasets & Experiments → `solguard-agent1-niosh-traces`: the judge experiments `agent1-judge-…` (Claude) and `agent1-judge-qwen3-30b-…` (Qwen), side by side.
- **Drift reports:** `docs/monitoring/`.
