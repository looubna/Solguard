# Clear instructions instead of levels (9 November 2026)

**Why:** "OK / Watch / Act / Urgent" told the supervisor how bad things were, not what to do, where, for how long or
by when; a worker could do nothing with "Watch". Every alert is now **one instruction**, shown in the colour of its
urgency, with no level word.

## What an instruction contains

| Part | From | Example |
|---|---|---|
| What | Agent 6 (rules) | Stop work now |
| Where | Agent 2: the nearest cool place (an air-conditioned room the site marked, else the nearest mapped shaded area; a close A/C room is preferred) | at the site office (40 m north) |
| How long | Rest still owed this hour (the strictest of NIOSH, the country law, the site plan), at least 15 min to stop work | 22 min rest |
| By when | Supervisor presses **Done** within 10 min, else it escalates to the site manager | Press Done by 11:50 |
| Re-check | When the system looks again | Checked again at 12:12 |
| Why | The main reason, one line (the reasons list below the card) | heat strain from the wristband |

The worker's wristband gets a short version in their own language ("Stop now. Rest 22 min at the site office. Drink
water."). The supervisor sees the full sentence. Other actions are listed under "Also" (3 shown, the rest under "More").

## One instruction per worker, in this order

| Order | When | Instruction (supervisor) | Colour |
|---|---|---|---|
| 1 | Emergency (core ≥ 39 °C, heat-stroke signs) | Call the first aider (name and phone from Heat rules) and the emergency services; start cooling; stay with the worker | Red + ⚠ |
| 2 | The body is struggling (heat strain, high core, slow heart-rate recovery, symptoms) | Stop work now: N min rest at [place], drink 0.5 L; press Done by …; checked again at … | Orange |
| 3 | Qatar WBGT stop | Stop outdoor work here now; move to [place] | Orange |
| 4 | Midday ban | Outdoor work not allowed until …: move to an indoor or shaded task | Orange |
| 5 | Too much hot work for a worker getting used to heat | No more hot work today: switch to a task at [place] | Orange |
| 6 | Rest done, body not recovered (Agent 3) | Extend the break by 5 min at [place] | Yellow |
| 7 | No reliable wristband signal | Check on the worker in person and fix the wristband | Yellow |
| 8 | Not enough cool rest this hour | Give an N-min cool break at [place] this hour | Yellow |
| 9 | Resting in the heat | Move to [place]: resting in the heat does not cool down | Yellow |
| 10 | Getting used to heat | N min of hot work left today, then a task at [place] | Yellow |
| 11 | Early warning (heat strain rising fast) | Slower pace or a lighter task for 15 min, and drink water | Yellow |
| 12 | Rest finished | Rest done: back to work. Next break at … | Green |
| 13 | Nothing wrong | Normal work. Next break at … (when a work/rest schedule applies) | Green |

A body that struggles comes before the site's rules (found on the replay site: three workers in the midday ban with
heat strain were first told "move indoors"; now "stop and rest" comes first and the ban is under "Also").

## Colours (no words)

Green = normal work, yellow = slow down / do this soon, **orange = stop and rest**, **red with ⚠ and a gentle pulse =
emergency** (no pulse when the user has asked for reduced motion). Red is kept for emergencies only. Where counts are shown (top cards, alert
log, map legend, alert types), the colours are named in plain words: Normal work, Slow down, Stop and rest, Emergency.

## The PSI test applied (docs/worker/psi-vs-forecast.md)

- Stop work (red): the 15-minute core forecast; the estimated core now ≥ 38.5 °C as the back-up.
- PSI rising fast: early warning (yellow, "slow down"), no longer a stop-work alert.
- PSI ≥ 5: removed (it caught nothing the forecast had not caught first).

## Settings added

- **Heat rules → First aider for heat emergencies:** name and phone, shown on the emergency instruction.

## Checks

- 133 engine tests pass (new: one instruction with place, minutes, Done time and re-check; first aider named on an
  emergency; back to work after rest; a struggling body before the midday ban; the WBGT stop before an environmental
  "above the limit"; nearest cool place prefers a close A/C room).
- Dashboard in Chrome on the replay site: the instruction card, tiles ("Stop, rest 22 min"), top cards ("Most urgent
  now"), alert log and statistics have no level word; Arabic right to left; device message in the worker's language;
  no console errors.

## Limits

- Directions are compass directions from the worker's last GPS position; a site with signs or named zones could use
  those instead.
- The walking time assumes 1 m/s (a hot, tired worker).
- Sites without marked A/C rooms or mapped shaded areas get "a spot in the shade or indoors".
