# Agent 3 (physiological monitoring): fixes and evaluation (9 November 2026)

> **Second round, same day:** a stop-work in two steps (fewer false alarms) and a core-temperature model trained on
> measured core for the end-of-break check. See Tests 2 and 3.

**Agent 3** reads the wristband (heart rate, wrist skin temperature, movement, symptoms) and says how the worker's body
is coping. It gives:
- the core-temperature estimate (ECTemp);
- PSI, the strain index;
- the 15-minute core forecast;
- the published heart-rate warning signs;
- whether the body has recovered during a break.

This report covers the fixes made on 9 November and how they were tested. Results are logged in MLflow
(`agent3-physiology`, `agent3-approval`) and LangSmith (`solguard-agent3-wristband`).

## Words used

| Word | Meaning |
|---|---|
| Core temperature | Temperature inside the body. On site it is **estimated** from heart rate. In PROSPIE it was **measured** (rectal), so PROSPIE gives the truth |
| ECTemp | The method that estimates core temperature from heart rate (Buller et al. 2013). It updates its estimate once a minute |
| PSI | Physiological Strain Index 0–10, worked out from core temperature and heart rate |
| Artefact | A false heart-rate value caused by wrist movement or a loose band, not by the body |
| Reading interval | Minutes between two wristband readings. Our wristband data has one reading about every 6 min |
| Resting heart rate | The worker's heart rate at rest. PSI and the warning signs are measured from it |
| Body recovery check | At the end of a break: is the heart rate back to about 90 bpm (Brouha method) and not rising? If not, the break is made 5 min longer. It never makes a break shorter |
| Gate | A pass/fail limit the evaluation must meet before the agent is approved. A **safety** gate can never be waived |
| PROSPIE | Loughborough University lab data: 22 people, 100 treadmill trials at 25–40 °C, with measured core temperature and heart rate every minute and the work and rest periods labelled |

## What was wrong and what changed

| # | Problem found | Fix |
|---|---|---|
| 1 | **ECTemp was fed the raw 6-min readings.** The method's settings assume one heart-rate value per minute, so its estimate lagged: on PROSPIE it read 0.40 °C low and missed 55 % of the minutes when the measured core was ≥ 38.5 °C | Each reading is held on a 1-minute grid until the next one, as the forecast model already did. Now: bias −0.04 °C, 13 % missed. This is the biggest fix |
| 2 | **Checks that need a reading every minute never ran** with 6-min readings, and said nothing: the body recovery check judged 0 of 93 rests; the recovery heart rate and the "heart rate too high for 5 min" checks were also silent | Recovery check with 6-min readings: it uses the reading taken 3–6 min into the break, marked "low confidence" (92 % of breaks judged). "Too high for 5 min" now accepts two readings in a row, 6 min apart. Checks that still can't run are listed as "not run" |
| 3 | **Bad readings still drove the alerts.** Agent 3 flagged them, but ECTemp, PSI and the forecast used every reading | Cleaned once, in Agent 3 (rules below). Only good readings feed the estimates, and a bad reading keeps the last good estimate. When the signal is poor, the instruction is "Check on the worker in person and fix the wristband", never "Normal work" and never a heat alert |
| 4 | **Resting heart rate was guessed twice**, in two places, from the lowest 10 % of today's readings, which are already raised in the heat | One rule, used everywhere: (1) the register value set by health staff; else (2) the worker's own low while still, from earlier shifts (≥ 20 readings); else (3) 70 bpm, marked "assumed" |
| 5 | **Some workers' heart rate isn't a heat sign** (e.g. medicine like beta-blockers), and nothing let health staff say so | A new register option for health staff, "Heart rate not reliable for this worker": no heart-rate alerts for that worker, who is protected by the site's heat rules. Supervisors see "judged by the site's heat rules only", never why |
| 6 | **Dead code:** the vital-sign model needs blood pressure and SpO₂, which a wristband doesn't give. The engine still sent OK/Watch/Act/Urgent | Model removed from the live path (the study stays in `docs/worker`). Level names are now Normal work / Slow down / Stop and rest / Emergency |

**Heart-rate cleaning rules.** A reading is not used if:
- its PPG signal quality is below 0.6;
- it is part of a stuck sensor: the same value 6 times or more over at least 10 min (the first reading is kept);
- it jumps more than 35 bpm from the last good reading within 7 min while movement didn't explain the jump (same
  movement, or the jump went the wrong way: up when stopping, down when starting), and the next reading doesn't confirm it.

**Limit:** two artefacts on back-to-back readings look exactly like a real rise and can't be told apart.

## Test 1: ECTemp against measured core (PROSPIE, 22 people, 100 trials)

From minute 20 of each trial onwards (the estimate starts at 37.1 °C and needs time to settle).

| Fed with | Typical error (RMSE) | Bias | Within ±0.63 °C | Core ≥ 38.0: bias | Hot-core minutes read below 38.0 |
|---|---|---|---|---|---|
| 1-min readings | 0.34 °C | −0.02 | 93 % | −0.10 | 11 % |
| **6-min readings, held per minute (live now)** | **0.34 °C** | **−0.04** | **93 %** | **−0.13** | **13 %** |
| 6-min raw readings (before) | 0.51 °C | −0.40 | 79 % | −0.58 | 55 % |

The published validation (Cheuvront et al. 2014) gives 95 % within ±0.63 °C, close to what we measured. ECTemp is worst:
- in impermeable clothing (bias −0.20);
- during rest (−0.12): the estimate falls as soon as heart rate falls, while the real core cools slowly.

## Test 2: fewer false stop-work alerts (PROSPIE, out-of-fold forecast)

**First, what the "false alarms" were.** Of the 48 stop-work alerts where the measured core didn't reach 38.5 °C:
- 39 were **near misses**: the core reached ≥ 38.0 °C during the alert or in the 30 min after. ACGIH's limit for
  workers not used to heat is 38.0 °C, so stopping them was not wrong;
- 9 were **"for nothing"**: the core stayed below 38.0 °C (0.068 per worker-hour).

Both are now scored, and "for nothing" has its own gate.

**Round 1** (confirm on 2 readings, hysteresis): neither passed the rule fixed beforehand. Confirmation lost 2 hot trials.

**Round 2: a stop-work in two steps.**
- A 15-min forecast **at least 0.3 °C over** the stop line, or ECTemp ≥ 38.5 °C, stops work at once (orange).
- A forecast **less than 0.3 °C over** gives yellow first: "Slow down", reason "core temperature forecast close to
  the limit". It stops work if the next reading is still over.

How it was tested:
- The 0.3 °C margin was chosen on the training people of each fold and scored on the people left out (10 folds by
  person). Nine of the ten folds chose 0.3, one chose 0.25.
- The rule was fixed before the run (`TWO_STEP_RULE` in `physiology/eval_agent3.py`).

| On left-out people | One reading (before) | **Two steps (live now)** |
|---|---|---|
| Stop-work false alarms per hour | 0.365 | **0.236** (−35 %) |
| …"for nothing" (core stayed < 38.0) | 0.068 | **0.023** (−66 %) |
| …near misses | 39 | 28 |
| Hot trials warned in time (yellow or orange) | 30 / 31 | **30 / 31** |
| Median warning | 24.5 min | **24.5 min** |
| Hot trials reaching stop-work in time | 25 / 31 | 24 / 31 |
| Median / worst-10 % stop-work lead | 18 / 8 min | 12 / 4 min |

**Decision: adopted.** Every hot trial that was warned is still warned, just as early, and stop-work for nothing falls
by two thirds.

**The cost:** when the forecast is only just over the line, the stop-work comes one reading (6 min) later, with the
worker already told to slow down. One hot trial reached 38.5 °C during that wait; it had been on yellow.

## Test 3: body recovery at the end of each break (PROSPIE)

**The problem.** The check said "recovered" in 6 breaks where the measured core was still ≥ 38.0 °C. Heart rate comes
down long before the core does, and ECTemp is made from heart rate alone, so it falls with it.

**The fix: a "core now" model trained on measured core** (`physiology/core_now.py`).
- It is the same kind of model as the 15-min forecast: XGBoost on the wristband inputs (heart-rate history, ECTemp,
  wrist skin temperature and their trends). Its target is the measured core now.
- It needs no site weather, so Agent 3 can run it on its own.
- Typical error: 0.28 °C overall and 0.35 °C at the end of breaks.
- The break is over when heart rate is back (Brouha) **and** this estimate is below a cut.

**How the cut was chosen.** On the training people only, by a rule fixed beforehand: minimise 3 × (wrong "recovered"
with core ≥ 38) + (breaks lengthened for nothing). Every fold chose **38.0 °C**.

**Results on people the model never saw** (83 breaks judged, 28 of them with the core still ≥ 38 °C):

| Break is over when | Wrong "recovered" (core ≥ 38) | Any wrong "recovered" | Lengthened for nothing |
|---|---|---|---|
| Heart rate back (before) | 6 | 10 | 14 |
| Heart rate back + ECTemp < 38.0 | 6 | 10 | 14 |
| **Heart rate back + core model < 38.0 (live now)** | **5** | **9** | **17** |
| Heart rate back + core model < 37.75 | 2 | 5 | 31 |
| Heart rate back + core model < 37.65 | 2 | 2 | 36 |

**This is a policy choice.** With a stricter cut of 37.75 °C, wrong "recovered" falls from 6 to 2, at the cost of
about 14 more 5-minute extensions in 83 breaks. The rule fixed beforehand weighs a premature return as 3 extensions,
so it picked 38.0 °C. Weighing it more (as safety staff may prefer) gives 37.75 °C. It is one setting (`cutC` in the
model file), and the full table is in `agent3_eval.json` → `coreNow.tradeoffOutOfFold`.

**What it can't do:** reach 0. A wristband can't see the core directly. The sensors that can (chest heat-flux patch,
ingestible pill) are ruled out by the wristband-only rule. The check only ever lengthens a break, so a wrong
"recovered" leaves the break as planned.

## Test 4: generated shifts through the whole chain

Each shift goes through the strain model, Agent 3, the central engine and Agent 6, the same as on site.
- **Shifts:** 3 random seeds × 60 shifts, calm and true strain, readings every 1 or 6 min.
- **Faults planted:** motion spikes, stuck sensor, weak signal, 20-min gaps.
- **Artefact check:** each shift with artefacts is compared with its clean twin (same heart rate, no faults). An
  artefact-caused stop is a stop-work alert the twin didn't have.

| Check | Result |
|---|---|
| Stop-work alerts caused by artefacts alone (safety) | **0** (42 shifts with artefacts) |
| Untrusted or missing signal shown as "Normal work" (safety) | **0** (108 shifts) |
| True strain reaching stop-work | **100 %** (24 shifts) |
| Calm shifts with a false stop-work | **0** (120 clean twins) |
| Named cases (stuck sensor, weak signal, silent band, true strain, rest with 1- and 6-min readings, medicine, assumed baseline, checks not run) | **10 / 10** |

**LangSmith** (`solguard-agent3-wristband`, experiment `agent3-6f88c467`):
- 70 examples, every score 1.0, both safety scores included.
- Each run shows its 6 nested steps: clean, ECTemp, strain model, body signs, central engine, instruction.

## Test 5: would a one-shift calibration per worker help? (per-person offset, PROSPIE)

**The idea.** During onboarding, a worker would swallow a temperature pill for one shift. That shift measures how far
the wristband estimate is off for them (their "offset"), and every later estimate is corrected by it.

**Why test it.** Outside evidence: Lignier et al. 2026 (*Environmental Research Communications* 8:065044) tested ECTemp
with a wrist smartwatch on 102 US construction workers, against a swallowed pill:
- wrist and chest-strap heart rate gave almost the same core estimate (0.06 °C apart), so the wrist sensor is not the
  problem;
- the error comes from estimating core from heart rate: typical error 0.28 °C, with 95 % of readings between −0.63 and
  +0.45 °C;
- the authors judged it fit for group trends, not individual decisions.

The test checks whether a per-person correction would make it fit for individual decisions.

**How it was tested.**
- Each person's first trial was the calibration shift (20 people). Their other 78 trials were the later days, and only
  those were scored.
- All models were out-of-fold by person.
- Run with `.venv/bin/python -m physiology.offset_study`; results in `docs/agents/agent3_offset_study.json` and MLflow.

| On the later trials | Before | After the correction |
|---|---|---|
| ECTemp typical error | 0.343 °C | 0.328 °C |
| Core-now model typical error | 0.306 °C | 0.326 °C (worse) |
| 15-min forecast typical error | 0.323 °C | 0.383 °C (worse) |
| End-of-break check: wrong "recovered" (core ≥ 38) / lengthened for nothing | 5 / 12 | 4 / 13 |
| Stop-work: hot trials warned in time | 28 / 29 | 25 / 29 (worse) |
| Stop-work false alarms per hour | 0.255 | 0.204 |

**Why it doesn't help.**
- **The fixed per-person part is small.** It is only 23–34 % of the squared error, and that is the most a perfect
  calibration could remove.
- **A person's offset doesn't carry over to the next day.** It moves by 0.21 °C (median) from one trial to the next,
  about as much as offsets differ between people (spread 0.24 °C).
- **So most of the error changes with the day:** heat, clothing, hydration and work. One calibration shift measures
  that day's error, not the person's.

**Decision: not adopted.** One calibration shift per worker would cost a pill, consent and a medical check, and it would
make the forecast worse.

**Caveat.** PROSPIE's trials differ more from each other (20–32 °C WBGT, impermeable vs normal clothing) than a
worker's days on one site usually do. A calibration repeated in similar conditions might do better, but PROSPIE can't
test that (4–5 trials per person).

## Test 6: readings every 1 min vs every 6 min (PROSPIE, people left out)

**How it was tested.** The same procedure ran at both intervals: the forecast, the two-step margin and the end-of-break
cut were each chosen on training people only. Run with `.venv/bin/python -m physiology.cadence_study`; results in
`docs/agents/agent3_cadence_study.json` and MLflow.

**Decision rule (fixed before the run):** switch to 1 min if it is no worse on any safety measure and better on at
least one of: stop-work lead, false alarms, wrong "recovered".

| | Every 6 min (live) | Every 1 min |
|---|---|---|
| 15-min forecast typical error | 0.306 °C | 0.299 °C |
| Core-now model typical error (end of break) | 0.350 °C | 0.333 °C |
| Hot trials warned in time | 30 / 31, 24.5 min ahead | 30 / 31, 26 min ahead |
| Hot trials reaching stop-work in time | 24 / 31 | **26 / 31** |
| Median stop-work lead | 12 min | **16.5 min** |
| Stop-work false alarms per hour | **0.236** | 0.449 |
| …"for nothing" (core stayed < 38.0) | **0.023** | 0.099 |
| Breaks judged | 83 / 92 | 90 / 92 |
| Wrong "recovered" (core ≥ 38) / lengthened for nothing | 5 / **17** | **4** / 27 |

**Decision: not switched.** With 1-min readings, stop-work comes sooner and catches 2 more hot trials. But stop-work
false alarms double, and those "for nothing" are four times higher.

Why:
- Two 1-min readings in a row are almost the same reading, so "confirm on the next reading" no longer filters noise.
- The margin chosen at 1 min was only 0.1 °C.
- The estimates themselves improve only slightly (0.01–0.02 °C).

**What 1-min data is still good for:** the 1-min recovery heart-rate check, and judging more breaks. A mixed design
could keep both benefits and is worth a test: the wristband sends every minute, but stop-work is confirmed over a
longer window (e.g. still over the line after 3–6 min).

## Test 7: 1-min readings with a longer confirmation (mixed design, PROSPIE, people left out)

**The design.** Readings every minute. A forecast at least *m* over the stop line, or ECTemp ≥ 38.5 °C, stops work at
once. A forecast less than *m* over it stops work only when it stays over for *W* minutes.

**How it was tested.**
- *m* and *W* (2–6 min) were chosen together on the training people of each fold, then scored on the left-out people.
- Nine of the ten folds chose m = 0.2 °C and W = 2 min; one chose W = 6 min.
- Run with `.venv/bin/python -m physiology.mixed_study`; results in `docs/agents/agent3_mixed_study.json` and MLflow.
- Same decision rule as Test 6, against the live 6-min setup.

| | Every 6 min (live) | 1 min, confirm on next reading | **Mixed: 1 min, confirm over W min** |
|---|---|---|---|
| Hot trials warned in time | 30 / 31 | 30 / 31 | 30 / 31 |
| Hot trials reaching stop-work in time | 24 / 31 | 26 / 31 | 25 / 31 |
| Median / worst-10 % stop-work lead | 12 / 4.3 min | 16.5 / 5.5 min | 15 / 3.0 min |
| Stop-work false alarms per hour | **0.236** | 0.449 | 0.388 |
| …"for nothing" (core stayed < 38.0) | **0.023** | 0.099 | 0.068 |

**Decision: not adopted.** The mixed design brings stop-work 3 min sooner and catches 1 more hot trial. But it still
has 1.6 times the false alarms and 3 times the "for nothing" stops of the live 6-min setup, so it fails the safety
measure.

**Why the window didn't help more.** The training folds chose short windows (2 min), because longer windows lost
stop-work catches against the 1-min one-reading rule they were compared with. A 6-min window would behave like the
live 6-min setup, so there is no gain to find between the two.

**What this means:**
- Alerts keep being decided on a 6-min basis.
- The wristband can still record every minute and send in batches. That serves the 1-min recovery heart-rate check
  and judges more breaks, without changing the stop-work rule.
- If a wristband sends every minute, the live stop-work confirmation must be time-based (still over about 6 min
  later), not "the next reading". Otherwise it behaves like the 1-min column above.

## Test 8: readings every 3 min (PROSPIE, people left out)

**How it was tested.** The same procedure and decision rule as Test 6 (`.venv/bin/python -m physiology.cadence_study 3`).

| | Every 6 min (live) | **Every 3 min** | Every 1 min |
|---|---|---|---|
| Hot trials warned in time | 30 / 31 | 31 / 31 | 30 / 31 |
| Hot trials reaching stop-work in time | 24 / 31 | 25 / 31 | 26 / 31 |
| Median stop-work lead | 12 min | 15 min | 16.5 min |
| Stop-work false alarms per hour | **0.236** | 0.342 | 0.449 |
| …"for nothing" | **0.023** | 0.053 | 0.099 |
| End of break: wrong "recovered" / lengthened for nothing | 5 / **17** | 5 / 39 | **4** / 27 |

**Decision: not switched.** "For nothing" stop-work alerts are more than twice those at 6 min, and breaks are
lengthened for nothing 39 times instead of 17.

**The pattern across the three intervals is steady:** the shorter the interval, the sooner stop-work comes, and the more
false alarms there are. The estimates themselves barely change (forecast typical error 0.306 / 0.303 / 0.299 °C). The
interval decides how fast the system reacts, not how accurate it is.

## Live change after Tests 6-8: confirmation is time-based (10 November 2026)

A forecast just over the stop line now stops work only when it was also over **at least 5 min earlier, and at every
reading since**, whatever the wristband's interval (`CONFIRM_MIN` in `worker/monitor.py`).
- With readings every 6 min it behaves exactly as before.
- With a wristband sending every minute, it no longer confirms on the next reading, which would double the false
  alarms (Tests 6-8).

Checks (all pass): engine test `test_confirmation_is_time_based_not_next_reading`; generated shifts (0 artefact stops,
0 untrusted signals shown as normal, 100 % of strain caught, 0 false stops on 120 calm shifts, 10/10 named cases); gate
APPROVED; LangSmith `agent3-d8d96db9` 70/70.

**Wristband spec that follows from Tests 6-8:**
- record heart rate every minute and send in batches every 6 min;
- send immediately when the worker stops, the heart rate is high or the signal is poor;
- use Bluetooth Low Energy to site gateways;
- charge daily.

The 1-min values serve the recovery heart-rate check. Alerts keep 6-min confirmation.

## Approval gate (`.venv/bin/python -m physiology.lifecycle gate`): **APPROVED**

| Gate | Limit | Value |
|---|---|---|
| Stop-work from artefacts alone (safety) | 0 | 0 |
| Untrusted signal shown as normal work (safety) | 0 | 0 |
| Named cases failed | 0 | 0 |
| True strain caught (generated) | 100 % | 100 % |
| Hot trials warned in time, yellow or orange (PROSPIE, left-out people) | ≥ 96 % | 96.8 % |
| Hot trials reaching stop-work in time | ≥ 74 % | 77.4 % |
| Stop-work false alarms per hour | ≤ 0.30 | 0.236 |
| Stop-work "for nothing" per hour | ≤ 0.068 (before) | 0.023 |
| Hot-core minutes ECTemp reads below 38.0 | ≤ 20 % | 12.9 % |
| Wrong "recovered" with core ≥ 38 (left-out people; not safety: the check only lengthens breaks) | ≤ 6 (heart rate only) | 5 |

The generated shifts were re-run with the two-step rule: still 0 artefact stops, 0 untrusted signals shown as normal
work, 100 % of strain caught, 0 false stops on 120 calm shifts, and 10/10 named cases.

LangSmith experiment `agent3-34bfa07a`: 70/70.

## Limits

- **Generated shifts are simple:** calm workers at 110–125 bpm, strain rising steadily. Real site heart rate is
  noisier. The field check is supervisor feedback on every alert, which the platform already records.
- **Body recovery:** see Test 3. It needs a core or skin-gradient measurement to be reliable.
- **The forecast model was trained on 6-min held features.** With 1-min readings its inputs look a little different.
  No false stops appeared on generated 1-min shifts, but no lab data was tested at 1-min.
- **With 6-min readings the recovery heart rate check (1 min after stopping) can't run.** It needs the wristband to
  send a reading every minute when the worker stops or the heart rate is high (to decide when choosing the wristband).
- **PROSPIE:** 22 people in a lab, on a treadmill, not on a construction site.

## Run again

```
cd engine
.venv/bin/python -m physiology.eval_agent3 prospie      # about 5 min (MLflow agent3-physiology)
.venv/bin/python -m physiology.eval_agent3 generated    # about 1 min
.venv/bin/python -m physiology.core_now                  # about 4 min: core-now model, its cut, the trade-off table
.venv/bin/python -m physiology.lifecycle gate           # MLflow agent3-approval, docs/monitoring/agent3_gate_latest.json
.venv/bin/python -m physiology.langsmith_eval           # LangSmith solguard-agent3-wristband
```
Results: `docs/agents/agent3_eval.json`. Tests: `engine/tests/test_agents_3to6.py` (143 engine tests pass).

## Update, 10 November 2026: the forecast follows a flat core

The whole-chain evaluation (`docs/agents/chain-agents1-4.md`) found that the 15-minute core forecast reads 0.4 to 0.7 °C high after hours of steady work. The model was trained on lab trials where the core always rose.

**The fix** (`worker/monitor.trend_cap`): the forecast may rise at most 0.2 °C + 3 × the core estimate's own rise over 15 min, with the trend taken over the last 30 min. It isn't limited until 10 minutes of trend exist. The two-step stop margin was re-chosen on training people only and became 0.15 °C (was 0.3).

| PROSPIE, people left out | Before | After |
|---|---|---|
| Hot trials stopped in time | 24/31 (77.4 %) | 24/31 (77.4 %) |
| Hot trials warned | 30/31 | 30/31 |
| False stop-work per hour | 0.236 | 0.243 |
| "For nothing" per hour | 0.023 | 0.023 |
| Steady 4 h at 104 bpm (new named cases, 1-min and 6-min readings) | slow down | no warning |

- **Gate:** APPROVED (all safety gates pass).
- **LangSmith:** `agent3-5af2bd88`, 72/72.
- **Settings tried:** ×2 instead of ×3 lost one lab catch, so ×3 was kept.
