# Agent 4 (acclimatization): fixes and evaluation (10 November 2026)

**Agent 4** decides whether each worker is **used to the heat yet**. That choice picks the heat limit:
- **REL**, the normal limit, for workers who are used to the heat;
- **RAL**, the stricter limit, for workers who are not.

It also sets today's step in the gradual build-up, as a share of a full day of hot work. It works by **rules only** (NIOSH 2016 and ACGIH), with no machine learning.

Results are logged in MLflow (`agent4-acclimatization`, `agent4-approval`) and LangSmith (`solguard-agent4-acclimatization`).

## Words used

| Word | Meaning |
|---|---|
| Acclimatization | The body getting used to working in heat. It takes about 7–14 days of hot work, and is partly lost after 4 days away and lost after a week away |
| Heat day | A day with at least 60 working minutes while it was hot (WBGT in NIOSH category 1 or higher) |
| WBGT | The heat index for work: temperature, humidity, sun and wind in one number |
| REL / RAL | NIOSH's highest safe WBGT for a given effort. REL applies to workers used to the heat; RAL is the stricter one for workers who are not |
| Build-up | The NIOSH schedule. A new worker does 20 % of a full day of hot work on day 1, then 40, 60, 80 and 100 %. A worker used to similar heat, or returning, does 50, 60, 80 and 100 % |
| GPS gap | Minutes when the wristband is worn but its GPS has no fix: inside the building, under slabs, beside steel, or with the battery saving power |
| Oracle | An independent copy of the NIOSH/ACGIH rules, written separately from the agent and applied to the **true** heat days. It is used only to score the agent |
| Gate | A pass/fail limit the evaluation must meet before the agent is approved. A **safety** gate can never be waived |

## Who does what

| What | Who |
|---|---|
| Start date, "worked in similar heat", return date, "treat as not used to the heat" | **The supervisor**, in the register |
| Shift length, which sets what a "full day" is | **The supervisor**, in Heat rules (default 8 h; e.g. 10 h in the Gulf) |
| Medicine flag (heart rate is not a heat sign for this worker) | **Medical staff**, in the register |
| Counting heat days, days away, today's step and its minutes | **Rules** (Agent 4) |
| Hot minutes at the worker's position | **Physics + rules** (Agent 2, from the heat maps) |
| Heart rate at comparable work, day by day | **Rules** on Agent 3's cleaned readings |

The supervisor can only make the status **stricter**. Nobody can skip the build-up.

## What was fixed

| # | Problem | Fix |
|---|---|---|
| 1 | **Privacy:** the acclimatization page sent each worker's heart-rate trend (first and last bpm, slope) to every role | The trend goes to medical staff only. For supervisors the "heart rate rising over days" sign is handled like Agent 3's signs (which sign, never its values). A test fails if heart-rate values reach a supervisor |
| 2 | The daily heart rate used raw readings | It now uses only Agent 3's cleaned readings (motion spikes, stuck sensor and weak signal removed), including for the recovery heart rate |
| 3 | The medicine flag was ignored | For that worker no heart-rate values are kept, and the trend shows "not checked" |
| 4 | "Enough data" counted minutes, not readings (≥ 10 minutes could be just 2 readings at a 6-minute cadence) | Each day needs at least 5 cleaned **readings** in a band before it counts |
| 5 | Comparable work used workload words (light/moderate/heavy) | It now uses bands of 2 °C WBGT × 100 W of effort, from Agent 1's watts |
| 6 | The recovery-trend check never ran on 6-minute readings, and said nothing about it | It runs when readings come every 1–2 minutes; otherwise it reports "not checked" |
| 7 | GPS gaps meant no heat days, so workers inside the building stayed on the strict limit for weeks | Heat days count worn, moving minutes in a GPS gap when the site's shade WBGT is at least 3 °C into category 1 (see Test 2). These minutes are marked "estimated" and lower the confidence |
| 8 | Agent 2 keeps the last position for 10 minutes after the GPS fix is lost. Those minutes counted as measured, though the worker may already be indoors | Only minutes at a fresh fix count as measured. Held minutes are treated as gap minutes |
| 9 | A full day was always 8 h | The shift length is set per site; the NIOSH percentages apply to it (a 10 h day gives 120 min on day 1) |
| 10 | **Bug found by the evaluation:** a worker back from a week away got the faster 4-day schedule only on the day they returned. From the next day they needed 7 days again, on the new-worker schedule | A run of heat days that starts after 4 or more days away from an earlier run long enough to be acclimatized now keeps the returning schedule |
| 11 | No evaluation, gate or LangSmith | Added (below) |

**Today's budget** (the minutes of hot work allowed today) counts GPS-gap minutes in the opposite, cautious direction. Every worn minute without a fresh fix, during an hour when the site's map is hot, counts as hot work. The worker is told to stop sooner, never later.

## How it was tested

**Generated histories** (`acclimatization/histories.py`): each history is one worker over 4 weeks. Every day goes through the real code:
- Agent 2's minutes;
- the wristband readings;
- `daily_summary`;
- `assess`.

What varies between histories:
- GPS lost inside the building or in an air-conditioned office;
- hot or mild season;
- leave and returns;
- experienced workers;
- 8 h or 10 h shifts;
- readings every 1 or 6 min, with motion spikes;
- a heart rate that falls, stays flat or rises with the days;
- the medicine flag;
- the build-up followed or pushed.

The truth (true hot minutes, true heat days) is known for every day, and the oracle gives the right status.

### Test 1: 180 random histories (3 seeds × 60, 5,040 worker-days) and 15 named cases

| Result | Value |
|---|---|
| Normal limit (REL) given too early (**safety**) | **0** days |
| Today's budget below the true hot minutes (**safety**) | **0** days |
| Heart-rate values kept for a worker with the medicine flag (**safety**) | **0** |
| Air-conditioned office counted as heat (**safety**) | **0** min |
| Agent agrees with the oracle | **98.2 %** of days |
| Days left on the strict limit when the oracle says "used to the heat" | **2.9 %** (the old rule: **15.1 %**) |
| A falling heart rate seen during the build-up | **86 %** |
| "Improving" shown when the heart rate was not falling | **0 %** |
| A rising heart rate flagged for medical staff | **97 %** |
| Named cases | **15 / 15** |

### Test 2: stress test, the inside of the building cooler than the site's shade

A basement or a deep floor can be cooler than the site's shade WBGT. Counting those GPS-gap minutes as heat could make a worker "used to the heat" too early. 60 workers mostly indoors (60–90 % GPS lost) were tested, with the inside 2 °C or 3 °C cooler than the shade:

| Margin above category 1 | Inside 2 °C cooler: REL too early | Inside 3 °C cooler: REL too early | Indoor workers stuck on RAL |
|---|---|---|---|
| none (category 1 only) | 6 days | 11 days | – |
| 1 °C | 2 | 7 | 1.2 % |
| 2 °C | 0 | 5 | 1.6 % |
| **3 °C (chosen)** | **0** | **0** | **4.1 %** (old rule: 44.9 %) |

**Cost of the safe choice:** a new worker who is 90 % indoors works only the cooler morning hours during the build-up, so they reach the normal limit **3 working days later** than the truth (day 11 instead of day 8). They are never early.

### Test 3: approval gate

`.venv/bin/python -m acclimatization.lifecycle gate` gave **APPROVED** (all 5 safety gates pass, 11 of 11 gates pass):

| Gate | Limit | Result |
|---|---|---|
| REL too early (safety) | 0 | 0 |
| REL too early, cooler interiors (safety) | 0 | 0 |
| Budget below truth (safety) | 0 | 0 |
| Heart rate kept with the medicine flag (safety) | 0 | 0 |
| Air-conditioned office counted (safety) | 0 | 0 |
| Named cases failed | 0 | 0 |
| Agreement with the oracle | ≥ 95 % | 98.2 % |
| Indoor workers stuck on RAL | ≤ 10 % | 4.1 % |
| Falling heart rate seen | ≥ 80 % | 86.2 % |
| False "improving" | ≤ 5 % | 0 % |
| Rising heart rate flagged | ≥ 80 % | 96.8 % |

### Test 4: LangSmith

Experiment `agent4-53d67a28` on dataset `solguard-agent4-acclimatization`: 40 generated histories and the 15 named cases, real code, with every daily summary and assessment traced.

| Score | Result |
|---|---|
| never_rel_too_early (safety) | 1.0 |
| budget_not_below_truth (safety) | 1.0 |
| no_hr_with_medicine (safety) | 1.0 |
| agrees_with_oracle | 0.989 |
| named_case | 1.0 |

### Tests in the code

- 160 engine tests pass, including the new Agent 4 tests:
  - GPS gaps;
  - the 3 °C margin;
  - readings counted, not minutes;
  - the medicine flag;
  - "treat as not used to the heat";
  - the 10 h shift;
  - heart-rate data hidden from supervisors with real sign-ins.
- 11 dashboard tests pass, and the type check is clean.

## Limits (honest)

- **Generated data only.** The histories follow the method's own assumptions: inside the building it is about as hot as the site's shade, minus at most 3 °C. A site with deep basements or big cooled areas that aren't marked needs checking. The fix there is to mark cooled places in Heat rules.
- **An air-conditioned office counts as cool only if the last GPS fix was a cool place.** If the GPS drops before the worker reaches the office, the minutes can be counted. Mark air-conditioned rooms in Heat rules.
- **The heart-rate trend** needs Agent 1's effort in watts for comparable work. With no effort data it says "unknown", not "fine".
- **The recovery-trend check** needs 1-minute wristband readings.
- **Checked in Chrome** (signed in as supervisor):
  - Heat rules "Full working day (hours)" saves and changes today's minutes. A 10 h day gives 120 min on day 1 and 300 min for a returning worker; the test site was then set back to 8 h.
  - The register shows "Treat as not used to the heat (stricter limit)" in English and in Arabic (right to left).
  - The worker card shows the build-up step.
  - A supervisor gets no heart-rate values.
  - No console errors.
- **Not yet seen on screen:** the "estimated (GPS lost)" note, because the test site has no day with GPS gaps yet. It appears only when such a day exists.

## Files

- **Changed:**
  - `engine/acclimatization/agent.py` (version 0.2.0);
  - `engine/exposure/agent.py` (the site-wide WBGT for gaps; the fresh-fix column);
  - `engine/heatsim/analysis_api.py` (privacy, shift length, `heatHoldBack`, today's budget);
  - `engine/heatsim/workrest.py`;
  - `engine/central/engine.py`.
- **New:**
  - `engine/acclimatization/histories.py`;
  - `engine/acclimatization/eval_agent4.py`;
  - `engine/acclimatization/lifecycle.py`;
  - `engine/acclimatization/langsmith_eval.py`.
- **Results:**
  - `docs/agents/agent4_eval.json`;
  - `docs/monitoring/agent4_gate_latest.json`.
- **Dashboard:**
  - `web/src/HeatRules.tsx` (shift length);
  - `web/src/WorkerPages.tsx` (treat as not used to the heat);
  - `web/src/Assessment.tsx` (the "estimated (GPS lost)" note);
  - `i18n.ts` and `strings.ts` (EN/AR/FR/ES).
