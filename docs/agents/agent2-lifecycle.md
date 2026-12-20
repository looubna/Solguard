# SOLGUARD Agent 2: Exposure & Recovery, fixes and lifecycle (9 November 2026)

**What Agent 2 does:** for each worker, every minute, it writes down where they are, how hot it is there, whether they
are working or resting, and whether the rest is real recovery (a cool spot). It adds this up over the shift and over the
last hour, and hands the summary to the central engine, which decides whether the worker is in danger.
No machine learning: every step is a measurement, a physics model or a written rule.

## Words used

| Word | Meaning |
|---|---|
| WBGT | The standard heat index for work (air temperature, humidity, sun and wind in one number), °C |
| NIOSH category 1 | WBGT 25.6 °C: below it, no work/rest schedule is needed |
| Recovery | Rest in a cool spot. Rest in the heat ("hot rest") does not cool the body and does not count |
| Rest needed | Minutes of rest the worker needs in this hour: the strictest of NIOSH, the country's law and the site's own plan |
| Effort (W) | The worker's metabolic rate from Agent 1 (camera, or the wristband's movement model) |
| TWL | Thermal Work Limit: the most effort the body can keep up in this heat; Abu Dhabi's law sets work/rest by its zone |
| Forecast vs measured weather | The heat maps are simulated from the weather: the forecast, or the site station's measured hour |
| False rested | A minute counted as recovery that was not (the dangerous mistake: it hides missing rest) |
| Gate | A pass mark a result must meet before the agent is approved; a safety gate can never be waived |

## Workflow after the fixes

| # | Step | Input | Output | Who does it |
|---|---|---|---|---|
| 1 | Minute grid | Wristband GPS fixes | One row per minute; a position is held up to 10 min; walking speed | Measured (GPS) + rule |
| 2 | Heat at the spot | Position, time, heat maps | WBGT, radiant temperature, shade, indoors; **measured or forecast weather** | Physics (SOLWEIG), 4 m average |
| 2b | Heat indoors | Site air temperature and humidity | **Room WBGT without sun** (the roof's map value is the roof top in the sun) | Physics: 0.7 Tw + 0.3 Ta |
| 3 | Place check | Cool areas, **air-conditioned rest places** (marked by the site), risk zones | In which place | Rule (point in shape) |
| 4 | Working or resting | Agent 1 activity + confidence, wristband steps, **Agent 1 effort (W)**, GPS speed | work / rest / unknown | Agent 1 (ML) + rules |
| 5 | Minute state | Steps 2-4 | work / hot rest / recovery / unknown | Rule |
| 6 | Rest needed | Last hour: effort (W), WBGT at work and rest, limit (RAL or REL from Agent 4), clothing, **site's country rule**, planned regime | Minutes and **which rule set it** | Formula (NIOSH equations) + country rules |
| 7 | Rest done | Recovery minutes in the last hour | Done vs needed: ok / short / insufficient | Rule |
| 8 | Totals | All minutes | WBGT-hours, hot minutes, **outdoor work in the midday ban**, periods | Rule |
| 9 | Message | All of the above | `exposure-recovery` v0.2.0 to the central engine | Code |

The central engine and Agent 6 now **use Agent 2's rest number**: one number everywhere (before, the engine worked
out its own and the two could disagree).

## The 7 fixes

| # | Problem before | Fix | Who |
|---|---|---|---|
| 1 | Two different "rest needed" numbers (Agent 2: NIOSH table by effort word; engine: NIOSH equations by watts) | One function, `workrest.rest_needed`: the **strictest** of NIOSH at the worker's watts and WBGT, Qatar's WBGT stop (no work above 32.1 °C), Abu Dhabi's TWL zone (high zone + heavy work: 20/40), the site's planned regime. On a tie the law is named. The midday ban is counted separately (outdoor work minutes in the ban) | Formula + country rules |
| 2 | Agent 2 read Agent 1's workload word, not the watts | Agent 1's watts per minute; the register's rate only when nothing measured it | Agent 1 |
| 3 | A camera "idle" counted as rest even when the camera was unsure | "Idle" is rest only at confidence ≥ 0.6 and when the steps don't say moving; **effort above 200 W is never rest**; cool rest counts only in stretches of ≥ 3 min; the last minute before work is not counted; a GPS position older than 2 min cannot prove a cool spot | Rules |
| 4 | Every roofed place counted as cool | A room counts only if the site marked it **air-conditioned** (Heat rules → click on the map) or its air WBGT is below 25.6 °C | Rule + physics |
| 5 | The heat was never checked | Each WBGT says if its hour used the **station's measured weather** or the forecast; the forecast is now kept next to the measurement, so its error on this site is measured (shown as ± after 6 checked hours) | Statistics |
| 6 | Thresholds set by hand | Each sourced or marked "no published source"; tested at ×0.5 and ×1.5; the most sensitive (the 200 W effort line, the step line) are **tuned per site** from minutes the camera was sure of (≥ 120 working and idle minutes; at most 1 % of working minutes may fall on the rest side) | Statistics |
| 7 | No lifecycle | Evaluation on generated shifts with known answers, gate, daily monitoring, MLflow | Code |

## Evaluation (200 generated shifts, 46,929 minutes)

Generated shifts on a Gulf site with five places (sun, mapped shade, air-conditioned room, hot room, mild room), 3 m GPS
error and gaps, 70 % of workers with step counts, 60 % seen by a camera (75 % of periods sure; an unsure camera is wrong
35 % of the time, a sure one 5 %), 40 % of work stationary (hand tools: 5-35 steps/min), 20 % of work in the shade, wrist
effort with 38 % error. The true state of every minute is known.

| Measure | Old rules | **New rules** | Gate |
|---|---|---|---|
| Minutes counted as rest that were not recovery (**safety**) | **2,431 (6.3 %)** | **0** | 0 |
| Rest counted that no sensor could confirm (**safety**) | 0 | **0** | 0 |
| Rest counted vs true (minutes per hour) | 5.1 | **1.84** | ≤ 2 |
| Minute state right (where a sensor could know) | 87.0 % | **95.8 %** | ≥ 90 % |
| Minutes "unknown" | 11.8 % | 14.0 % | (reported) |
| Cool rest no sensor could confirm (not counted, by design) | | 1.86 min per hour | (reported) |

**Gate: APPROVED, all safety checks pass** (`python -m exposure.lifecycle gate`, MLflow `agent2-approval`).

**What the first realistic run found:** with stationary work, work in the shade and wrong camera labels added, the new
rules (fixes 1-4 only) still counted 486 working minutes as rest. The causes and what fixed them:

| Cause | Minutes | Fix |
|---|---|---|
| Stationary work with few steps, no camera, in the shade | 266 | Effort above 200 W is never rest |
| Unsure camera wrongly said idle, steps low | 103 | Same |
| Sure camera wrong (5 % of periods) | 110 | Same, and single cool minutes don't count |
| Wrist effort (38 % error) read low for a minute | 47 | Cool rest counts only in stretches ≥ 3 min |
| A held GPS position | 7 | A fix within 2 min is needed |
| The minute where rest turned into work | 1 | The last rest minute before work is not counted |
| The minute where work turned into rest (found by the LangSmith run, another seed) | 1 | An unclear first rest minute right after work (steps > 10 or effort > 150 W) is not counted |

## Thresholds: source and sensitivity (×0.5 and ×1.5)

| Threshold | Value | Source | Effect when changed |
|---|---|---|---|
| Effort line (REST_MAX_W) | 200 W | ACGIH metabolic classes (rest ≈ 115 W, light ≈ 180 W) | **Most sensitive:** at 300 W, 4 working minutes counted as rest; at 100 W, accuracy −22 points. **Tuned per site** |
| Camera sure (REST_MIN_CONF) | 0.6 | No published source; same as the live cameras' "unsure" line | Rest counted ±1.2 min/h, accuracy ±3 points |
| Shortest cool rest (MIN_RECOVERY_RUN) | 3 min | Bröde & Kampmann 2019: rest pauses ≥ 5 min | Small |
| Steps (ACTIVE_STEPS_PER_MIN) | 20/min | Tudor-Locke et al. 2018: 20 steps/min starts "sporadic movement" | Small here (the effort check covers it). **Tuned per site** |
| GPS speed | 0.5 m/s | No published source: above still-GPS drift, below slow walking | Unknown share ±2.5 points |
| Shade, GPS hold, fresh fix, adequate bout, 90 % tolerance | 0.5, 10 min, 2 min, 5 min, 90 % | Marked in `exposure/sensitivity.py` | No effect on these shifts |
| GPS circle | 4 m | GPS.gov: a phone GPS is usually within 4.9 m in the open | Not varied (generated places are 40 m wide) |

Per-site tuning ran on both real sites: no worker is linked to a camera yet, so the defaults stay
(`exposure_calibration.json` says why). It tunes itself once a site has enough sure camera minutes.

## Real data and the dashboard

- **Real site, Qatar rule (July replay):** rest needed 22-23 min per hour, set by NIOSH (the site's 45/15 plan asks for 15);
  the engine, Agent 6 and the worker card show the same 22. Outdoor work during the midday ban is counted (107-147 min per
  worker on that replay day).
- **Worker card:** "Rest needed this hour: 22 min, set by NIOSH at this effort and heat. Rest that counted (sure rest in a
  cool spot): 18 min." A country rule shows as "the law (Abu Dhabi TWL zone)". The NIOSH line says whether the heat came from
  measured or forecast weather. Checked in Chrome in English and Arabic (right to left), no console errors.
- **Heat rules:** air-conditioned rest places, added by clicking the site map; each covers about 8 m.
- **Daily monitoring** on both real sites: unknown minutes 1.3 %, positions 100 %, weather measured 100 %, no alerts.

## Added after the first report (9 November 2026)

### Body recovery from the wristband (Agent 3 + central engine + Agent 6)

"Enough rest" now has two parts:

| Part | Who | Rule |
|---|---|---|
| Enough cool rest (minutes) | Agent 2 | The strictest of NIOSH, the country law and the site's plan (above) |
| Body back to normal | Agent 3 (wristband heart rate) | After at least 3 min still: heart rate (median of the last 2 min) at or below **90 bpm** (Brouha's recovery method, used in ACGIH/NIOSH guidance) or the worker's own resting rate **+ 10 bpm** when that is higher (no published source), and not rising |

- **The wristband can only lengthen a break, never shorten it.** When the minutes are done but the heart rate is not
  back to normal, the engine raises "rest time done, body not yet recovered" and Agent 6 says "extend the break by 5 min"
  (to the worker in their language, and to the supervisor). When the minutes are not done, a calm heart does not end
  the break.
- **Supervisors** see only "Body: back to normal / not yet recovered / not checked", never the heart rate.
- **No steady signal** (sensor stuck, poor contact): "not checked", and the minutes rule alone applies.
- **Not used:** the estimated core temperature (it is computed from the same heart rate: the same beats would count twice).
- **Kept out of Agent 2:** heart rate stays in Agent 3 (health data); Agent 2 has no health data. So heart rate is not
  used to resolve "unknown" minutes; the central engine could do that later if wanted.
- **Checked by unit tests only:** no saved wristband heart-rate shift exists on this computer (sites keep alert levels,
  not raw heart rates). The first live or uploaded shift will show it on the worker card.

### "Heat maps are being updated"

When the user adds a shade sail (or another change that re-runs the heat simulation), the Workers page shows: "Heat maps
are being updated with your changes (e.g. a new shade). Until they are ready, rest is judged with the previous maps."
It disappears when the re-run ends; Agent 2 then uses the new maps (the new shade counts as a cool spot).

Tests: 130 engine tests pass (new: body recovery recovered / not yet / too early / working / own resting rate; the
engine extends a finished break but never shortens one; the maps-updating flag).

## LangSmith test (9 November 2026)

Dataset `solguard-agent2-shifts` (70 examples): 60 generated shifts (another seed than the MLflow evaluation) + 10 named
cases with one expected answer. The **real Agent 2 code runs** on each example (not a replay); each step is a nested run
in the trace view: 1 minute grid → 4 working or resting → 6 rest needed (rule) → 8 work/rest pattern → 9 message.
Generated data only: no real worker, no health data.

| Score | Result |
|---|---|
| No minute counted as recovery that was not (safety) | **70 / 70 examples** |
| Unknown minutes never counted as rest (safety) | **70 / 70** |
| Minute state right (generated shifts) | 95.5 % |
| Rest counted vs true (generated shifts) | 1.98 min per hour |
| Named cases right | **10 / 10** |

Named cases: Abu Dhabi high TWL zone + heavy work (the law's 40 min named, NIOSH alone 0); Qatar WBGT stop (60 min);
NIOSH stricter than the site's 45/15 plan; A/C room counts; hot container does not; unsure camera + no steps not counted;
sure camera counts; stationary hand-tool work in the shade is not rest; GPS gap (only the 12 minutes with a fresh fix
count); outdoor work in the midday ban counted (30 min).

**What it found:** the first run had 1 example with 1 false rest minute (where work turned into rest; see the cause
table). Fixed, then 0 across 600 generated shifts on three seeds and in LangSmith. Two expected answers were also
mine to correct (not Agent 2): in the first Abu Dhabi case NIOSH (46 min) was stricter than the law, so NIOSH was
rightly named; the GPS gap leaves 12 minutes that can count, not 10.

Experiment `agent2-c2a45deb` (earlier runs `agent2-43354f4e`, `agent2-1d532168` kept for comparison). Re-run:
`python -m exposure.langsmith_eval`.

## Lifecycle

| Stage | Command | Where |
|---|---|---|
| Evaluate | `python -m exposure.lifecycle evaluate` | MLflow `agent2-exposure` (evaluation, sensitivity, before/after) |
| Approve | `python -m exposure.lifecycle gate` | MLflow `agent2-approval`, `docs/monitoring/agent2_gate_latest.json` |
| Monitor + re-tune | `python -m exposure.lifecycle daily <site>` | MLflow `agent2-monitoring`; alert if unknown > 30 %, positions < 80 %, forecast error > 1.5 °C |

Tests: 127 engine tests pass (16 on Agent 2, including each new safety rule, the country rules, indoor rooms, the
midday ban, measured weather and the calibration).

## Honest limits

- **The evaluation uses generated shifts**, built from what is known about sensors on sites. It proves the rules do what
  they should under that noise; it does not measure a real site. A shift with labelled video and wristbands is the next test.
- **The heat is at the worker's position, not on the body.** Body heat comes from Agent 3 (heart rate).
- **The forecast's ± needs history:** it appears after 6 hours where a station replaced the forecast (from today on, the
  forecast is kept).
- **Outdoor shade still counts as cool** whatever its WBGT (NIOSH and the Gulf laws ask for shaded rest). In a Gulf summer,
  shade can stay above 30 °C WBGT; a stricter "cool shade" option is a possible next step.
- **Per-site tuning needs camera coverage.** Without it, the sourced defaults stay.
