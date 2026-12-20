# SOLGUARD Agent 2: Exposure & Recovery

**Question it answers:** how long has this worker been in hazardous heat, and have they recovered enough?

**Updated 9 November 2026:** the 7 fixes, the evaluation and the gate are in `agent2-lifecycle.md`. The sections below are updated to match.

## How it works (rules, no machine learning)

For every minute of each worker's shift:

| Step | Source |
|---|---|
| **Where** is the worker | Wristband GPS (kept 24 h, positions and steps only, no health data); a linked camera track also feeds it |
| **How hot** is it there | The site's SOLWEIG maps for that clock hour (WBGT, radiant temperature, shade), or the live simulation when it is less than 1 h old. Conditions are **averaged over 4 m**, the typical wrist GPS error |
| **Doing what** | Agent 1's activity from the camera (an "idle" only when the camera is sure, ≥ 0.6), else wristband steps (> 20/min = working), else GPS movement (> 0.5 m/s = working), else unknown. A minute with effort above 200 W (Agent 1) is never rest |
| **What kind of minute** | **work**; **hot rest** (resting but not in a cool spot: *not* recovery); **recovery** (resting in a cool spot); **unknown** |

A **cool spot** is one of:
- an air-conditioned rest place the site marked (Heat rules → click on the map)
- outdoors: below NIOSH category 1 (WBGT < 25.6 °C), inside a mapped cool area, or mostly in shade
- indoors without air conditioning: only when the room's air is below category 1 (WBGT without sun from the site's air).

Cool rest counts only in stretches of at least 3 minutes, with a GPS fix at most 2 minutes old; the last minute before
work starts is not counted.

**Rest needed** (`heatsim/workrest.rest_needed`, the same number for the central engine and Agent 6): the strictest of
- NIOSH at the worker's effort in watts (Agent 1) and the WBGT at work and at rest (the hour's averages),
- the site's country rule: Qatar's WBGT stop (no work above 32.1 °C), Abu Dhabi's TWL zone (e.g. high zone + heavy work: 20/40),
- the site's planned work/rest.
The midday ban is not a ratio: outdoor work in its hours is counted on its own.

## Outputs (to the central engine and the dashboard)

| Output | Meaning |
|---|---|
| Cumulative exposure | Σ WBGT × time (WBGT-hours), plus the part above 25.6 °C. An indicator, **not** a physiological heat dose or illness probability |
| High-risk time | Minutes at category ≥ 1 and ≥ 2, minutes in risk zones, number of hot periods ≥ 10 min, longest hot period |
| Recovery | Cool rest done in the last hour vs required; adequacy (90 % tolerance) and status: OK, too short, no cool break, or no fixed break needed; minutes since the last adequate cool break; hot-rest and recovery minutes today |
| Work/rest pattern | Bouts of work, hot rest, recovery and unknown, with times and mean WBGT |
| Current exposure | WBGT, radiant temperature, shade, indoors, zone, cool area, state |
| Data quality | Share of minutes with a position and with a known activity, and which source gave the activity |

**Dashboard:**
- **Worker tile:** a recovery chip (OK / Break too short / No cool break). It is hidden when NIOSH sets no fixed breaks.
- **Worker card:** WBGT where they are, time in heat today, the last cool break, and cool rest this hour vs required.
- **API:** `GET /analyses/{id}/exposure`.

## Checks

- **4 unit tests on scripted shifts** (`engine/tests/test_exposure.py`):
  - rest in a cool area counts, rest in the sun doesn't
  - heavier work needs more rest
  - unknown activity is never counted as recovery.
- **Real maps** (Crissier and the test site), simulated shifts:
  - breaks in the site building count (18 of 20 min, OK, last break 28 min ago)
  - breaks in the sun are counted as "hot rest", not recovery
  - continuous work gets no credit.
- **Dashboard:** checked in Chrome with no console errors.

**Two lessons came from testing on real maps:**
1. GPS error of a few metres misses small shade patches, so conditions are averaged over 4 m.
2. Open construction sites have little lasting shade, so indoor rest places had to count.

## Limits (see `agent2-lifecycle.md` for the full list after the fixes)

- **The heat map is a simulation:** it is the modelled WBGT at a GPS position, not a measurement on the worker.
- **Rooms without air conditioning** use the site's outdoor air without sun: a closed container can be hotter still.
- **The thresholds are sourced defaults** until a site has enough sure camera minutes to tune them (`exposure/calibrate.py`).
- **A daily-map caveat:** without a live run, the analysis day's maps are used by clock hour. The morning forecast is for today.
