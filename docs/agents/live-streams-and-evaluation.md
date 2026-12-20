# Live camera streams and the Agent 1 evaluation

8 November 2026, updated 9 November 2026 (close-to-limit uses each method's error; Qwen and hybrid judges).

| Part | Code |
|---|---|
| Live process | `engine/workload/live.py` |
| Engine side | `engine/heatsim/analysis_api.py` (section "live camera streams") |
| Dashboard | `web/src/Cameras.tsx` |
| Evaluation | `engine/workload/eval_agent1.py` |
| Tests | `engine/tests/test_live.py` |

Results are in `docs/agents/agent1_eval_results.json` (traces: `agent1_eval_traces.json`).

## Words used

| Word | Meaning |
|---|---|
| **Stream (RTSP)** | The live video a CCTV camera or its recorder sends over the network. Its address looks like `rtsp://…` and often contains the camera's password. |
| **Fast model** | Pose + X-CLIP. Cheap enough to run for every worker every 2 s. 75.3 % right on video sources it never saw. |
| **Slow model** | InternVL3-1B + our LoRA add-on. About 0.4 s per check. 83.8 % right on video sources it never saw. |
| **Slow check** | One look by the slow model at one worker (4 pictures over 2 s). |
| **M** | Metabolic rate: heat the body makes while working, in watts. |
| **RAL / REL** | NIOSH's highest safe WBGT at a given M: RAL for workers not used to heat, REL for workers used to heat. |
| **Missed exceedance** | The system says "below the limit" when the worker is in fact above it. This is the dangerous error. |
| **False alarm** | The system says "above" when the worker is in fact below. |
| **LLM judge** | A language model (here Claude) that reads the written workflow and one trace, then says for each rule whether the trace follows it. |
| **Trace** | Everything one worker-minute went through, step by step: activity, slow checks and their reasons, effort method, M, limit type, clothing, the final answer. |
| **LangSmith** | An online service that stores test datasets and each evaluation run, so results can be compared over time. |

## 1. Live streams: how it works

**Who does what:**
- the live process handles the streams and both models (ML);
- the engine turns each minute into Agent 1 messages (rules + ML);
- the rest of the chain is unchanged.

| Step | What | Who |
|---|---|---|
| 1 | A supervisor connects a camera: **Site cameras → Connect a live camera** (name, stream address, pictures per second, default 5). The address is kept in `streams.json` on the engine, readable by its owner only, and never sent back to the dashboard. | Person |
| 2 | One **live process per site** reads every stream camera of that site. Each camera has a reader that keeps only the newest picture and reconnects by itself (waits 2 s, then up to 30 s). | Engine |
| 3 | **Fast model on every picture:** people are detected, followed across time and their body joints found. For each worker, the crops of the last 2 s stay in memory; every 2 s, X-CLIP labels those 8 crops. | ML |
| 4 | **The slow model is called when it matters**, from a priority queue shared by all cameras of the site (table below). | Rules + ML |
| 5 | **Every minute** the process writes the minute: tracks, fast windows, slow checks with their reasons. The engine analyses it with the same code as an uploaded clip and adds it to that camera's run for the hour. | Engine |
| 6 | Agent 2 (exposure), the NIOSH check and the alerts run as before. The central engine writes which linked workers are near or over their limit (`stream/hints.json`), and those workers get the slow model first. | Rules |

**Privacy:**
- no video is recorded;
- crops stay in memory for about 2 s;
- one still picture per camera is saved, only for calibration.

### When each model is used

| Priority | The slow model checks a worker when… | Minimum time since this worker's last check |
|---|---|---|
| 1 | **near the heat limit:** the central engine says the worker is within the error margin of M, or over the limit | 10 s |
| 2 | **the fast model is unsure:** top answer below 60 %, or top two within 15 points | 10 s |
| 3 | **the activity changed** (according to the fast model) | 5 s |
| 4 | **a new person** appears | first check |
| 5 | **routine** | 30 s (60 s after 3 min of the same confident activity) |

- **When there is more work than time:** the most urgent checks go first. Checks waiting more than 8 s are dropped and counted; the fast model still covers everyone.
- **Between checks:** the fast model labels every worker every 2 s. Within 30 s of a slow check, the slow answer counts 70 %.

### Checks done

**Live test stream:**
- One of the existing test clips loops as a live stream: MediaMTX serves it, ffmpeg sends it.
- MediaMTX is a free stream server (MIT licence), used on the Mac for this test only.

| Check | Result |
|---|---|
| Unit tests: priority rules, time-based windows, slow-minute re-indexing (`tests/test_live.py`) | 7 pass; engine total 96 pass |
| Stream connected from the dashboard (English; Arabic right to left, dark) | "● live · 4.8 fps · 1 people"; site-model line "12 checks in the last minute (fast model unsure 3, new person 9)" |
| Results in the camera table | Hand-tool work ✓ site model, 148–266 W, same as uploaded clips |
| Stream address kept private | Not in any API reply; `streams.json` readable by the owner only |
| Stream stopped for 20 s, then restarted | offline → back online by itself, about 20 s after the stream returned; back to 5 pictures/s |
| Slow model time per check (live, Mac) | 420–760 ms |
| Near-limit priority wired | The central engine wrote 2 linked workers near or over their limit into `hints.json` |

**Capacity on this Mac (Apple GPU; one site process; test clip with 0–4 people per camera):**

| Cameras | Pictures per second per camera (set: 5) | Slow checks per minute | Dropped |
|---|---|---|---|
| 1 | 4.0–5.0 | 8–12 | 0 |
| 2 | 3.4–4.5 | 10–21 | 0 |
| 4 | 2.1–3.8 | 16–41 | 0 |

**Found and fixed during the capacity test:** with 4 cameras each read at about 2 pictures/s, the fast model's 2 s windows were discarded as "uneven", so X-CLIP would have stopped.
- Windows are now taken by time, needing at least 4 pictures over 1.2 s.
- A minute read slower than set is re-indexed at its real rate before analysis.
- The camera chip then shows "slower than set".
- After the fix, 4 cameras at about 2 pictures/s gave "site model + appearance" on every minute.

**Limits:**
- The Mac handles about **1–2 cameras at the set rate**. More cameras need a GPU box, which has not been measured.
- The looping 34 s clip makes most workers "new" every loop, so "changed" and "routine" checks were rare in this test.
- A real camera is still needed to test real network drops, night pictures and camera-specific video formats.

## 2. Is the final answer right? (Part A)

**The question:** does "the worker is below the NIOSH limit" agree with the answer using M measured by a gas analyser?

**Data with a measured M:**
- **Slade 2021:** 13 people walking, running and walking with a loaded vest. The camera is simulated from recorded joint angles: pose error 5°, speed error 10 %.
- **WEEE:** 17 people sitting, standing, cycling and on a treadmill, with a wristband accelerometer.

**Method:**
- Each method predicts M for people it never saw (leave one person out).
- Each person and condition is then judged under 29 WBGT values (20–34 °C), acclimatized or not, and 3 clothing types.

| Data | M from | M error | Right answer | **Missed exceedance** | False alarm | Right, within 3 °C of the limit | Wrong answers flagged "close to limit" (fixed 10 %, before the change) |
|---|---|---|---|---|---|---|---|
| Slade | **camera pose + speed** (live method for walking) | 10.0 % | **97.8 %** | **1.1 %** | 1.1 % | **90.4 %** | 68 % |
| Slade | camera speed formula (Pandolf/ACSM) | 24.9 % | 91.5 % | 8.3 % | 0.2 % | 72.6 % | 23 % |
| Slade | fixed "moderate" 300 W (no measurement) | 30.8 % | 91.1 % | 7.8 % | 1.1 % | 73.0 % | 25 % |
| WEEE | wristband movement (fallback) | 33.8 % | 94.2 % | 2.5 % | 3.4 % | 82.6 % | 26 % |
| WEEE | camera activity + speed | 30.8 % | 94.7 % | 2.1 % | 3.2 % | 85.8 % | 24 % |
| WEEE | wristband + camera | 30.7 % | 94.4 % | 2.5 % | 3.2 % | 83.4 % | 26 % |
| WEEE | fixed "moderate" 300 W | 143 % | 81.4 % | 3.2 % | 15.5 % | 58.5 % | 16 % |

**What it means:**
- **Pose + speed** (the live method for walking) gives the right answer 97.8 % of the time. It misses an exceedance 1.1 % of the time, against 7.8 % with a fixed rate. Two-thirds of its wrong answers are already marked "close to the limit".
- **Wristband and camera-activity M** are about 3 times less accurate (31–34 %), but still much better than a fixed rate (81 % right, 15.5 % false alarms).
- **Changed (8 Nov 2026):** "close to limit" used to assume a 10 % error of M for every method. It now uses each method's own error (pose + speed 10 %, Pandolf 13 %, activity table 20 %, register 30 %, wristband 38 %). Wrong answers now flagged: wristband 26 % → **67 %**, camera activity 24 % → **40 %**, no measurement 16–25 % → **37–56 %**, pose + speed unchanged at 68 %. Up to 18 % of all answers are marked "close".
- **Not covered:** construction tasks with a gas-analyser M (shovelling, lifting, hand tools) are not in these data. The camera's error there comes from the activity table (ISO 8996 level 2, about ±20 %). A field study with a gas analyser is still the way to measure it.

## 3. Does the chain follow its workflow? (Part B)

**Traces:**
- 55 real worker-minutes from the live test stream.
- Each was given an invented test worker (body, acclimatization, clothing) and a WBGT within ±4 °C of their limit.
- Each was then judged by the **central engine itself**, as the dashboard calls it.
- No real person is involved, and the trace holds no pictures.

**Nine rules** (written out in `eval_agent1.RULES`; the judge reads the same text):

| Rule | What a correct trace shows |
|---|---|
| R1 activity source | A minute with a slow check uses its answer ("vlm+…") |
| R2 slow triggers | Each slow check has a valid reason and respects the minimum times |
| R3 M method | A camera minute uses a camera method with the worker's body mass |
| R4 no load assumed | No invented load |
| R5 limit type | REL if acclimatized, RAL if not |
| R6 limit value | RAL/REL formula at the M used |
| R7 clothing | WBGT_eff = WBGT + CAV from NIOSH Table 3-2 |
| R8 answer | below = WBGT_eff < limit; the sentence says the same |
| R9 uncertainty | "close to limit" exactly when the margin is within the effect of the trace's M error (10 % when the trace has none) |

**System result:**
- All 55 traces follow all 9 rules.
- Answers: 27 below, 28 above; 2 close to the limit.
- Activity source: 49 of 55 minutes include a slow-model check ("vlm+").
- Slow-check reasons: new 27, unsure 5.
- Effort method: activity table in all 55 minutes. This clip shows hand-tool work, so the walking (pose + speed), Pandolf and Garg branches were not exercised here; Part A covers walking.

**How the checkers themselves are tested:** each of the 55 traces gets a copy with one deliberate error. The errors are:
- wrong limit type;
- limit at the wrong M;
- wrong clothing allowance;
- flipped answer;
- missing "close" flag;
- a 25 kg load assumed;
- a register rate used despite camera data;
- a slow check too soon;
- a slow check ignored.

| Checker | Planted errors caught | Clean traces passed |
|---|---|---|
| Rule checker (code) | 55/55 | 55/55 |
| **LLM judge**: Claude Opus 5.5 in the Claude Code session, by hand, blind (8 Nov 2026) | **55/55** | **55/55** |
| LLM judge: Qwen3-30B-A3B-Thinking-2507 run 1 (Kaggle 2×T4, blind) | 55/55 | 40/55 |
| LLM judge: Qwen3-30B run 2 (rules with explicit PASS/FAIL) | 54/55 (missed J038) | **55/55** |
| **LLM judge: Qwen3-30B run 3** (decision rule: compare the numbers yourself) | **55/55** | **55/55** |
| **Hybrid judge** (code decides the 6 safety rules, Qwen the rest, disagreements to a person) on run 3 | **55/55** | **55/55** |

**How the LLM judge was run (blind):**
- The 110 traces were shuffled and renamed J001–J110, and the answers were removed.
- The judge (Claude Opus 5.5, in the Claude Code session, as you chose instead of an API key) read each trace against the 9 written rules and did the arithmetic by hand, without running the rule checker.
- The verdicts were then scored against the answers:

| | Result |
|---|---|
| Planted errors found | 55/55 |
| Clean traces passed | 55/55 (no false alarms) |
| Rule-by-rule agreement | 99.9 % (989 of 990) |
| Miss | 1, trace J068: the planted wrong limit (31.0 °C instead of 28.4 °C) was found, but the "close to limit" flag it also made wrong was not |

**Outside judge (Qwen3-30B on Kaggle, blind, same 110 traces):** kappa 0.75 → 0.99 → 0.99 over 3 runs as the rule text was made clearer; run 3 catches all 38 safety failures with 0 false acceptance and 0 false rejection. Its one wrong judgement (J075, close-to-limit, used 30 % instead of the 10 % the rule says when the trace has no M error) is not a safety rule and the trace's overall verdict is right. Details: `agent1-lifecycle.md`. LangSmith experiment `agent1-judge-qwen3-30b-run3`.

**Honest limits of this test:**
- Claude wrote the rules, the planted errors and its own verdicts, so the Claude judge is not independent. Qwen (an outside model) now repeats it; two people labelling the 30-trace sheet is still to do.
- Some planted traces stored the answer as the text "True" rather than true. This could have hinted which traces were changed; it is fixed in the LangSmith copy.
- The traces cover one activity (hand-tool work on the test clip) and two slow-check reasons (new person, unsure).

**LangSmith** (dataset `solguard-agent1-niosh-traces`, experiment `agent1-judge-e9d5b282`):
- 110 examples, each with its answer.
- Each example replays as 4 nested runs: Agent 1 activity (fast model + slow checks), effort M, the central engine's NIOSH check, and the judge's verdict on the 9 rules.
- Scores attached to each run: rule agreement 0.999, planted error caught 1.0 (55), clean trace passed 1.0 (55).
- Only numbers and activity names were sent: no video, no pictures, no names; the test workers are synthetic.
- The code (`eval_agent1.langsmith_replay`) can be re-run later with another judge, e.g. Claude through the API (`judge_trace`), for an automatic version.

## 3b. Real CCTV-type streams: 4 public road cameras, 60 minutes (9 Nov 2026)

**Source:** 4 Iowa DOT traffic cameras (CC BY 4.0, Iowa Department of Transportation), HLS web streams, 480×270 at 15
pictures/s, read live by the same process as site cameras (`workload/live.py`), on this Mac. A **stream-handling test
only**: highway cameras show almost no people, so activity, slow checks and effort are not tested here.

**Found and fixed during the test:** web streams (HLS, also relays such as rtsp.me) send about 4.4 s of video at once.
The reader kept only the newest picture, so it used 1 picture per chunk: **0.2 pictures/s instead of 5**. The reader now
releases each picture at its stream time stamp (`live.Pacer`, 2 unit tests); RTSP cameras pass through unchanged.

| Measure (60 min, 4 cameras) | Result |
|---|---|
| Pictures per second used, per camera (target 5) | median **4.1-4.2**, 10th percentile 3.8-3.9 |
| Pictures processed per camera | about 14,700 |
| Cameras online | 99.2 % of the samples (100 % after the first 30 s start-up) |
| Reconnects, errors | 0, 0 |
| CPU (whole process) | median 29 %, max 37 % |
| Memory | 891 MB at start (models loading), 175 MB at the end: no growth |
| People tracks / slow checks | 11 / 1 (highway: few people, as expected) |
| Fast path per picture | 58 ms |

Caltrans cameras (public domain) did not answer from here (connection timed out; probably US-only), so Iowa DOT only.
A real site camera is still needed to test people, activity and effort on CCTV (angle, distance, compression).

## 4. Still open

- Two people should label the 30-trace sheet to measure how clear the rules are to humans.
- Done: real CCTV-type web streams for 60 min (4 road cameras); an outside model (Qwen3-30B) repeated the workflow check; "close to limit" uses each method's own error.
- A real CCTV stream of a modelled site, to test real drops, night pictures and calibration together.
- A GPU edge box, to measure how many cameras it handles at 5 pictures/s.
