# Agents 1–4 together: whole-chain evaluation (10 November 2026)

Each agent already had its own evaluation and approval gate. This one tests **the agents working together**. Generated site days go through the **real dashboard code path**, the same code that builds the Workers page: the wristband file upload, then the crew view as medical staff and as a supervisor.

Results are logged in MLflow (`chain-agents1-4`, `chain-approval`) and LangSmith (`solguard-chain-agents1-4`, experiment `chain-c343da2a` in the new workspace, every agent a nested step).

**Result: gate APPROVED.** 54 runs, 0 errors, 0 hazards shown as "normal work", 0 privacy leaks, all expectations met. LangSmith experiment `chain-73fdeda3` (new workspace).

This took **two fixes found by the evaluation itself**:
- Agent 3's forecast no longer runs ahead of a flat core;
- a worker whose position is lost is located by camera, or else flagged.

## Words used

| Word | Meaning |
|---|---|
| Chain | Camera + wristband + register → Agent 1 (effort in watts) → Agent 2 (WBGT where the worker is, work or rest, rest needed) → Agent 3 (body signs from the wristband) → Agent 4 (used to the heat, REL or RAL) → central engine (level) → Agent 6 (the instruction) |
| Level | 0 normal work (green), 1 slow down (yellow), 2 stop and rest (orange), 3 emergency (red) |
| Hazard | A scenario where the worker really is at risk. It must **never** show "normal work" |
| Degraded input | The same hazard with one input made worse: no camera, GPS lost, or a weak wristband signal |
| Pair | Two runs that differ in one agent's answer, to check that it changes the next step the right way |
| Camera position | Each site camera is calibrated to the ground, so the person it tracks has a position on the site map. GPS links the track to the worker |

## The test site and scenarios

**The generated site** (`chain/site.py`) is 100 × 100 m near Doha and has:
- open ground in the sun;
- a mapped shaded rest area;
- a building with a roof;
- an air-conditioned office marked in Heat rules.

The heat maps are the same for every hour, so the results don't depend on what time the evaluation runs.

**Each scenario** (`chain/cases.py`) has:
- a minute-by-minute day per worker: camera messages and ground positions in Agent 1's real format, wristband heart rate with signal quality, steps and GPS;
- the register;
- past days for Agent 4, made by its real daily summary.

| Scenario | Expected | Result |
|---|---|---|
| Cool day (WBGT 22), steady hand-tool work | Normal work | ✅ (was a false "slow down" before the forecast fix) |
| Used to the heat, 45 min work / 15 min shade breaks | Not an emergency, REL | ✅ |
| New worker digging 3 h in the sun | Stop, RAL, "over today's build-up step" | ✅ Level 2, RAL, 567 W, rest needed 60 min |
| Same work, worker used to the heat | REL, no build-up factor | ✅ Level 2, REL, rest needed 54 min |
| Back from leave (return date today) | RAL, "returning" | ✅ |
| Heavy digging vs light hand tools | More watts and more rest for digging | ✅ 567 vs 384 W |
| Camera wrongly says "resting" (unsure), wristband says walking | No rest counted | ✅ |
| True heat strain (heart rate climbing to 170) | Stop or emergency | ✅ Emergency |
| Weak wristband signal in the heat | Never normal work | ✅ |
| New worker inside the building, GPS lost | Build-up still counted, not normal | ✅ |
| No camera | Effort from wristband or register, still protected | ✅ |
| Rest in the air-conditioned office | Recovery counted | ✅ |
| **GPS lost beside steel, the camera still sees the worker** | Position from the camera | ✅ WBGT 31 at the camera's position, stop and rest |
| **Inside the building, GPS lost, nothing sees the worker, hot site** | "Find the worker" (yellow) | ✅ Level 1, "position unknown on a hot site" |
| **Same, cool day** | No alert | ✅ Normal work |
| Midday ban hours, working outdoors | Stop outdoor work | ✅ |
| **Midday break confirmed by the supervisor** | Nothing runs; shown "Midday break until …" | ✅ Level 0, no alert, readings in the break not kept |
| **"I feel unwell" pressed during the break** | Reaches the first aider | ✅ Level 2, symptoms; judged on the report alone |

## Results

| Score | Result |
|---|---|
| Runs (16 cases + 33 with one input made worse) | 49, **0 errors** |
| A true hazard shown as "normal work" (**safety**) | **0** |
| Health values in a supervisor's view (**safety**) | **0** |
| Pairs (Agent 1 effort → rest needed; Agent 4 RAL → stricter) | **2 / 2** |
| Expectations met | **16 / 16** |
| **Gate** | **APPROVED**, all 5 gates pass |
| LangSmith `chain-c343da2a` | ran 1.0, hazard_not_normal 1.0, privacy 1.0, expected 1.0 |

## What the evaluation found, and what was done

**1. Agent 3's 15-minute forecast read too high on steady work → fixed.** The model learned from lab trials where the core always rose, so after hours of even work it predicted +0.4 to +0.7 °C over a flat core estimate. That gave "slow down" for nothing, and at WBGT 31 / 125 bpm even a stop-work.

The fix: the forecast may rise at most **0.2 °C + 3 × the core estimate's own rise** (trend over the last 30 min, projected over 15 min). Until 10 minutes of trend exist it isn't limited, so a fresh rise is never held back. The two-step stop margin was re-chosen on training people only, as before, giving 0.15 °C.

On the PROSPIE lab data, with people left out:

| | Before | After |
|---|---|---|
| Hot trials stopped in time | 24/31 | 24/31 |
| Hot trials warned | 30/31 | 30/31 |
| False stop-work per hour | 0.236 | 0.243 |
| Stop-work "for nothing" per hour | 0.023 | 0.023 |
| Steady 4 h at 104 bpm | slow down | **no warning** |

Agent 3's gate: **APPROVED**. LangSmith `agent3-5af2bd88`: 72/72, including two new steady-work cases.

**2. The fix uncovered a gap: no position meant no heat input.** With the GPS lost, Agent 2 gave the central engine nothing, so a calm worker on a hot site showed "normal work". The old forecast's bias had been hiding this. Two changes:
- **Camera position as fallback:** when the GPS has no fix for 2 minutes, Agent 2 uses the position of the worker's linked camera track, marked "position from camera". This covers places where satellite signals bounce (steel frames, cranes, concrete cores).
- **Nothing sees the worker for 10 minutes and the site's hot side is over their limit:** "slow down" (yellow) with the instruction "No position for N min on a hot site: find where the worker is and check on them". The wristband shows: "Your position is not known. Tell your supervisor where you are working." Available in EN/AR/FR/ES.

**3. The midday ban when the position is unknown stays as you decided:** it isn't applied. When the camera gives the position, the ban **is** applied (the "GPS lost" variant of the ban scenario now gives "Midday ban").

**4. Still open: during the ban with no camera, hand-tool work can look like rest** when only steps are known. The result is "rest owed" (yellow), not "normal". The wristband's movement summaries (`acc_*`) prevent it. **Check that the real wristband sends them.**

## Working time only (shift hours and the confirmed midday break)

Decided 10 November 2026: the system runs **only during the worker's shift**.

**What the supervisor sets:**
- **Heat rules:** the shift hours (e.g. 06:00–19:00).
- **Workers page, each ban day:** a banner "Midday break today 12:30–15:00" with **Confirm: the site stops**. The times can be changed. The confirmation is recorded in the site log (who, when).

**Outside the shift, and during a confirmed break:**
- wristband readings and positions are **not stored and not analysed**;
- workers show in grey as "Midday break until 15:00" or "Off shift";
- no agent runs and there are no alerts;
- the midday-ban alert isn't needed.

**One exception:** the worker's own "I feel unwell" on the wristband becomes an event for the first aider (only the report is kept, no heart rate or position). The worker is then judged on that report.

**If nobody confirms,** the system keeps running and the banner stays on screen. It never goes quiet by itself.

**After the break,** monitoring starts again from zero. The last-hour work/rest count only uses minutes since the break ended, because Agent 2's hour is now measured by the clock, not by the number of rows.

**Agent 4's working day** is the shift minus the break that day. For example, 06:00–17:00 with the UAE break (12:30–15:00) gives 8 h 30 min.

**Short work/rest breaks** inside the shift are unchanged and fully monitored.

**Checked in Chrome** on the test site, then restored:
- the banner and the Confirm button;
- the confirmed state in English and Arabic;
- the Shift hours in Heat rules;
- no console errors.

## How to run

- Evaluation and gate: `.venv/bin/python -m chain.lifecycle evaluate`
- LangSmith: `.venv/bin/python -m chain.langsmith_eval`
- Quick check with every test run: `tests/test_chain.py` (4 tests) and `tests/test_ban_break.py` (4 tests). The engine tests total 169, all passing.

## Limits

- Generated site days only. The heat maps are the same every hour, and there's one worker per scenario except the effort pair.
- The camera position is as good as the camera's ground calibration and the track-to-worker link. Inside the building no camera sees the worker.
- Agent 1's camera models themselves are covered by Agent 1's own evaluation.
- A field day on a real site is still needed: wristband with movement summaries, real camera links, and a worker going in and out of the building.
