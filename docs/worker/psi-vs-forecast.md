# PSI rules vs the 15-min core forecast (9 November 2026)

> **Re-run the same day with the fixed ECTemp** (`docs/agents/agent3-lifecycle.md`). The live code had fed ECTemp the
> raw 6-min readings, so it read 0.4 °C low. With the readings held on a 1-minute grid:
> - "PSI rising fast" catches 100 % of the events, 30 min ahead, but with 1.08 false alarms per hour (forecast alone:
>   81 %, 0.37);
> - PSI ≥ 5 still adds nothing.
>
> The decisions below are unchanged. The tables below are from the first run.

**Question:** do "PSI ≥ 5" (Watch) and "PSI rising fast" (Act) add to the 15-minute core-temperature forecast, without
adding false alarms? And does "estimated core now ≥ 38.5 °C" add anything?

## Words used

| Word | Meaning |
|---|---|
| Core temperature | Temperature inside the body. On site it is **estimated** from heart rate (ECTemp); in PROSPIE it was **measured** (rectal), so it is the truth here |
| 15-min forecast | The XGBoost model that predicts core temperature 15 minutes ahead (heart rate, ECTemp, wrist skin, WBGT, sun, clothing) |
| PSI | Physiological Strain Index 0-10 (Moran 1998), a formula of estimated core temperature and heart rate |
| PSI rising fast | PSI going up more than 0.09 per minute over 12 minutes (Davey et al. 2021) |
| Event | The first minute the measured core temperature reaches 38.5 °C (Act) or 38.0 °C (Watch) |
| Caught | An alert was on during the 30 minutes before the event |
| Lead time | Minutes between the start of that alert and the event |
| False alarm | An alert episode not followed by an event during it or within 30 minutes after it |

## How it was tested

- **Data:** PROSPIE (Loughborough University): treadmill work and rest at 25-40 °C. After keeping trials with heart rate
  most of the time: **22 people, 100 trials, 9,214 minutes**, 131.5 hours before an event.
- **As a site sees it:** heart rate and wrist skin every 6 minutes, held in between; ECTemp, PSI and its rate computed
  exactly as the live code does.
- **Fair forecast:** each person scored by a model trained without them (10 folds by person; settings and threshold
  chosen inside the training people only: thresholds 38.25-38.35 °C).
- **Decision rule written before the run:** keep "PSI rising fast" at Act only if it catches earlier (≥ 5 min) or
  catches missed events in ≥ 10 % of event trials **and** adds ≤ 0.1 false alarms per hour; catches but too many false
  alarms → Watch; no extra catches → remove. Same for PSI ≥ 5 at Watch.
- 95 % intervals by resampling people (2,000 times). Logged in MLflow `worker-alert-rules`.

## Results: Act level (event = measured core 38.5 °C, 31 trials)

| Rule set | Caught | Median lead | Worst 10 % lead | False alarms per hour |
|---|---|---|---|---|
| **A: forecast only** | 25 / 31 (81 %) | 18 min | 8 min | **0.37** |
| B: A + PSI rising fast | **30 / 31 (97 %)** | **29.5 min** | **22 min** | 1.13 |
| C: A + estimated core now ≥ 38.5 | 25 / 31 (81 %) | 18 min | 8 min | 0.37 |
| D: all (the live system today) | 30 / 31 (97 %) | 29.5 min | 22 min | 1.13 |
| PSI rising fast alone | 29 / 31 (94 %) | 29 min | 22 min | 1.06 |

**What PSI rising fast adds (B vs A):**
- 5 events caught that the forecast missed, 22 caught at least 5 min earlier (median 12 min earlier): 87 % of event trials.
- But 119 extra false alarms: **+0.9 per hour** of work (95 % interval +0.63 to +0.86).
- Caught share +16 points (95 % interval +5 to +28).

**Estimated core now ≥ 38.5 (C vs A):** no extra catch, no extra false alarm. The forecast always fires first.

## Results: Watch level (event = measured core 38.0 °C, 75 trials)

| Rule set | Caught | Median lead | False alarms per hour |
|---|---|---|---|
| **W1: forecast ≥ 38.0** | 68 / 75 (91 %) | 13.5 min | 0.36 |
| W2: W1 + PSI ≥ 5 | 68 / 75 (91 %) | 13.5 min | 0.36 |
| PSI ≥ 5 alone | 8 / 75 (11 %) | 7 min | 0.03 |

**PSI ≥ 5 adds nothing:** every event it catches, the forecast already caught earlier.

## Decisions (by the rule set before the run)

| Rule | Decision | Why |
|---|---|---|
| **PSI rising fast** | **Move from Act to Watch** | It catches more and earlier (a real early sign), but triples false alarms at Act (0.37 → 1.13 per hour, about one extra false alarm per worker per hour) |
| **PSI ≥ 5 (Watch)** | **Remove** | No extra catch at all |
| **Estimated core now ≥ 38.5 (Act)** | Rule says remove; **recommended: keep as a back-up only** | It adds nothing when the forecast runs, but costs nothing either (0 extra false alarms); it still works if the forecast model or the site's WBGT is missing |

**What it means in practice:** the 15-minute forecast stays the main Act alert (81 % caught, 18 min ahead, 0.37 false
alarms per hour). "PSI rising fast" becomes a Watch ("keep an eye, check again in 15 min"): it warns about 12 minutes
earlier in most cases, without forcing the supervisor to stop work on a false alarm.

## Limits

- **22 people, 31 trials reaching 38.5 °C:** the intervals are wide; the direction is clear (more catches, many more false alarms).
- **Lab treadmill, not construction:** work bouts start suddenly, so heart rate (and PSI) jumps at each start; on a
  site with steadier work PSI rising fast may give fewer false alarms. The field check is the supervisors' feedback on
  each alert (the platform already records it).
- **The event is a core-temperature line** (the system's own Act / Watch lines), not collapse.
- **Not part of this test:** the separate vital-sign model (XGBoost on heart rate, temperature, blood pressure and SpO₂).
  It needs blood pressure, which a wristband does not give, so it does not run in the wristband-only set-up.

Run again: `cd engine && .venv/bin/python -m worker.psi_vs_forecast` (about 2.5 min). Results: `docs/worker/psi_vs_forecast.json`.
