# SOLGUARD Agents 3, 4, the Central Engine and Agent 6

All four use transparent rules from published guidance, with no new machine learning. Every number can be traced to its source. They plug into the Workers screen: the level on each tile is now the central engine's.

## Agent 3: Physiological monitoring (`engine/physiology/agent.py`)

**Question:** how is the worker's body responding to the heat and the work?

| Input | Used for |
|---|---|
| Heart rate (PPG), optional signal quality `hrq` 0–1 | heart rate now, trend, rise above the worker's baseline |
| Wrist skin temperature | skin temperature trend |
| Steps or accelerometer counts (`acc`) | is the worker moving? A high heart rate while walking is normal; the same while standing still is not |
| Symptoms: `symptom` from the device, or the supervisor's **Symptoms** button | reported symptoms; heat-stroke signs are Urgent |

| Output | Rule |
|---|---|
| Heart rate now and trend | median over 5 min; slope over 20 min (rising / steady / falling) |
| Above baseline | baseline = resting heart rate from the register, else the worker's lowest readings |
| Sustained high heart rate | above 180 − age for 5 min (ACGIH heat-strain sign; age 40 assumed if unknown) |
| Heart-rate recovery | each time the worker stops after ≥ 5 min of work: heart rate 1 min into the rest. Above 120 bpm = slow (ACGIH) |
| Skin temperature trend | slope over 30 min |
| Anomaly | sustained high, slow recovery, high while still, outside personal limits, rising fast |
| Sensor quality | coverage over the last 30 min, stuck sensor, jumps without movement (artefacts), signal quality, battery; confidence 0–1 |

The validated heat-strain model (core temperature now and in 15 min) still runs and is passed through unchanged.

## Agent 4: Acclimatization (`engine/acclimatization/agent.py`)

**Question:** is this worker used to working in this heat yet?

Three kinds of evidence, as the brief asks:

1. **Heat-exposure history.** A "heat day" is a day with at least 60 min of work at NIOSH category 1 or above (Agent 2). The agent tracks:
   - heat days in the last 14 days
   - days in a row (a weekend gap of up to 3 days doesn't break the run)
   - days away
   - whether the build-up was gradual.
2. **Body trend.** It compares heart rate during work at the same heat (2 °C bands) and the same workload, day by day, plus recovery heart rate. Getting used to the heat lowers both. A rise is flagged for health & safety staff.
3. **Profile and absences** (new register fields):
   - first day on this site
   - back from an absence on
   - worked in similar heat in the last weeks.

| Status | When | Limit used |
|---|---|---|
| Used to the heat | 7 heat days in a row (4 if experienced or returning) | NIOSH **REL** |
| New | first 14 days on site | **RAL** |
| Getting used to the heat | some heat days, not enough yet | RAL |
| Days away: partly lost | 4–6 days without heat (ACGIH: noticeable loss after 4) | RAL |
| Back from absence | a week or more away (NIOSH), or a return date in the register | RAL |

**Today's step (NIOSH 2016):**
- New workers: 20 % of a full day's heat exposure on day 1, plus 20 % a day.
- Experienced or returning workers: 50 / 60 / 80 / 100 %.
- The card shows how many minutes of hot work are left today.

**Storage:** one small summary per worker per day (derived values, no raw readings), kept 60 days in `worker_days.json`.

## Central Heat-Risk Engine (`engine/central/engine.py`)

1. **Checks the inputs.** Missing items are listed, never silently treated as OK: no wristband, no position, no camera workload, no heat history.
2. **Sets the worker's heat limit and checks it.**
   - **M:** the last hour's effort in watts (`workload/effort.py`): from the linked camera tracks (pose + speed model, Pandolf, Garg or the activity table, with this worker's register body), else the wristband movement model, else the register intensity's typical rate, else moderate (300 W). The output says which (`m_method`).
   - **Limit (NIOSH 2016):** acclimatized (Agent 4) → REL = 56.7 − 11.5·log₁₀M; not acclimatized → RAL = 59.9 − 14.1·log₁₀M.
   - **Clothing:** WBGT_eff = WBGT + CAV (clothing adjustment value, NIOSH 2016 Table 3-2): work clothes 0, cloth coveralls 0, double-layer cloth +3, SMS polypropylene coveralls +0.5, polyolefin coveralls +1, limited-use vapour-barrier coveralls +11 °C. NIOSH gives no value for a hood. Clothing comes from the worker register; a wristband upload marked "impermeable PPE" counts as vapour barrier for workers with none registered.
   - **WBGT:** Agent 2's last-hour average at the worker's position (the current value when no hour is known).
   - **Answer (`niosh`):** `below` = WBGT_eff < limit, true / false, with the sentence "The worker is below / above the NIOSH alert limit (RAL) / exposure limit (REL) under the assessed conditions", the margin (°C) and `close_to_limit` (the margin is smaller than the shift a 10 % error in M causes: about 0.6 °C for RAL, 0.5 °C for REL). No WBGT → not assessed (`below` is null).
3. **Scores each factor** 0–3 (OK / Watch / Act / Urgent):

| Factor | Source |
|---|---|
| Heat above the worker's limit while working (> 2 °C above: Act) | Agent 2 + limit |
| Cool break too short or missing | Agent 2 |
| Resting in the heat | Agent 2 |
| Not used to the heat; more hot work than today's step allows | Agent 4 |
| Heat strain (core temperature now and forecast) | existing validated model |
| Sustained high heart rate, slow recovery, core ≥ 38.0 °C for an unacclimatized worker (ACGIH) | Agent 3 |
| Symptoms (Urgent for heat-stroke signs) | Agent 3 |
| Wristband unreliable or no signal while in heat | Agent 3 |

4. **Sets the level and urgency.** The level is the highest factor, and never below the heat-strain model's level, with one exception (13 Nov 2026): a stop that comes from body signs alone needs **two kinds** of body sign together (one from the heart rate, one from the core-temperature estimate), or a heat, rule or ISO 7933 sign beside it. One kind alone becomes level 1, "cool off 5 min, the wristband checks again", marked unconfirmed. Emergencies (level 3) and "I feel unwell" are never held back. Why: the heart-rate-based core estimate alone stopped 14 to 37 safe days per 300 in SOLGUARD-Bench 2.0.0. Urgency follows the level: routine / check within 15 min / act within 10 min / now.
4b. **Preventive notes go to the supervisor only (14 Nov 2026).** On the wristband, these mild messages were right (given at a dangerous time) only 10–26 % of the time in SOLGUARD-Bench; research on warning systems shows that below 70 % people do worse with the system than without it (Wickens & Dixon 2007) and obey alerts about as often as they are right (Bliss et al. 1995). They now appear only on the supervisor's list, and the worker's level stays 0:
   - the heat-strain model's first step (level 1), unless the signal is lost, a medical personal limit was crossed, or the heat is at or over the official limit (added after the bench showed 2 days exactly at the limit told "normal work");
   - rest owed while the hour's average is still under the NIOSH limit ("plan a cool break this hour");
   - body not yet recovered at the end of a break ("extend the break"); the wristband says "keep resting", never "back to work";
   - resting in a hot place; wristband readings unreliable when it is not hot; heart rate rising over several days.
   Still sent to the worker: rest owed once the hour is over the limit, one unconfirmed body sign (cool off and re-check), no signal or unreliable readings in the heat, worker not found in the heat, symptoms, and every stop.
   A second change was tested behind a switch (`CALM_BODY_PSI`, off): a stop from the heat rules alone with a calm body (strain index below 5) becomes "take the rest owed". **Rejected (14 Nov 2026, kept off):** it cut needless stops on generated days (main 21 → 7, close calls 69 → 22, shifts 53 → 18) but turned 155 / 228 / 311 stops at dangerous times into a mild message, and on real bodies (PROSPIE) removed only 3 of 25 needless stops. Results kept in `docs/bench/2.0.0/calm_body_psi5/`.
5. **ISO 7933 second opinion (13 Nov 2026).** The body heat-balance model of ISO 7933 runs on the worker's day (site weather, Tmrt where they were, their effort, clothing). When it predicts a rectal temperature of 38.0 °C within 30 min of the present work, Agent 6 tells the supervisor only ("plan this worker's next break earlier, by {time}"); the worker's level and wristband message do not change. It never stops work on its own: some of its inputs (wind at the worker, clothing) are only estimated.
5. **Explains the level.** The factors are listed in order of severity. Supervisors see which factor applies but not the body values behind it.

## Agent 6: Preventive intervention (`engine/intervention/agent.py`)

- **Worker warning:** one short message for the device, in the worker's language (EN/AR/FR/ES). For example: take a 10-min break in the shade now; stop heavy work; no more hot work today.
- **Supervisor actions,** most important first:
  - emergency call
  - first aider
  - check the worker
  - a cool break of the length NIOSH asks for
  - lighter task
  - today's hot-work limit
  - move the break to a cool place
  - check the wristband
  - water (NIOSH, in litres)
  - buddy check.
- **Escalation:**
  - Urgent goes at once to the first aider and the site manager, plus emergency services for heat-stroke signs.
  - At Act, if no one records "Action done" or "Worker fine" within 10 min, it goes to the site manager.

## Checks

- **19 unit tests** (`engine/tests/test_agents_3to6.py`):
  - slow vs good recovery
  - 180 − age
  - movement explains heart rate
  - trends, stuck or old sensor, sparse readings
  - device and logged symptoms
  - NIOSH schedules for new, experienced and returning workers
  - weekend gaps, loss after 4 days, reset after a week
  - non-gradual build-up, heart rate falling over days
  - daily summary
  - REL/RAL values
  - the engine never goes below the strain model; symptoms Urgent
  - cool break length, lighter task, water
  - escalation after 10 min with no response; first aid and emergency.
- **All engine tests:** 74 pass. **Web tests:** 11 pass, with all new text in 4 languages.
- **Dashboard,** checked in Chrome on the test site (simulated shift, labelled "test history"):
  - W02 (back from absence, rests in the sun, dizzy): Act, with actions, the reasons, and the Arabic device message. Escalation waited, then "response recorded" after **Action done**.
  - W03 (no breaks, first day): Act, "no more hot work today".
  - W01 (used to the heat): Watch.
  - Arabic right-to-left layout checked. No console errors.

## Limits

- **Comparable heart rates need positions and heat maps.** Without GPS, Agent 4 uses the register and day counts only.
- **The thresholds come from guidance, not from our own data.** These are ACGIH and NIOSH values. A field study should check them, especially the 60-min heat day and the 1-min recovery rule with readings every 2 min.
- **Wrist skin temperature only gives a trend.** No limit is set on it except the worker's personal limits from the register.
- **The test history on site-8f0a is simulated.** It is labelled as test history on screen and never mixed with real days.
