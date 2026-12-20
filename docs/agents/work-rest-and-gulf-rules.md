# Work/rest, Thermal Work Limit and Gulf heat rules

8 November 2026.

| Part | Code |
|---|---|
| Work/rest and Gulf rules | `engine/heatsim/workrest.py` |
| Thermal Work Limit | `engine/heatsim/twl.py` |
| Central engine | `engine/central/engine.py` (v0.3.0) |
| Agent 6 | `engine/intervention/agent.py` |
| Engine API | `engine/heatsim/analysis_api.py` (`/heat-rules`, `_central`) |
| Dashboard | `web/src/HeatRules.tsx`, `web/src/Assessment.tsx` |
| Tests | `engine/tests/test_workrest.py`, `engine/tests/test_twl.py` |

## Words used

| Word | Meaning |
|---|---|
| **Work/rest regime** | How the hour is split, e.g. "45/15" = 45 min work and 15 min rest in every hour. |
| **TWA** | Time-weighted average over the hour: every minute counts once, work and rest alike. |
| **M** | Metabolic rate: heat the body makes, in watts. Work minutes have a high M; rest minutes a low one (about 115 W for a 70 kg person). |
| **RAL / REL** | NIOSH's highest safe WBGT at a given M: RAL for workers not used to heat, REL for workers used to heat. |
| **CAV** | Clothing adjustment added to the WBGT (NIOSH Table 3-2). |
| **TWL** | Thermal Work Limit, in W/m² of skin: the highest work rate a hydrated, acclimatized, self-paced worker can keep up in an environment without the core temperature passing 38.2 °C. Abu Dhabi uses it instead of WBGT. |
| **Midday ban** | A law in Gulf countries forbidding outdoor work in the sun at midday in summer. |

## 1. What changed

**Before:**
- The NIOSH check used the camera's average M over the minutes it **saw** the worker. Rest taken out of view was missing, so M came out too high.
- The WBGT average included every minute, so the two averages didn't cover the same minutes.
- The rest advice came from a table by effort word (easy, moderate, hard).

**Now (NIOSH 2016 ch. 8; ISO 7243; the same method behind Holmér 2010 Fig. 1):** every minute of the last hour counts.

| Minute (from Agent 2) | M | WBGT |
|---|---|---|
| work | that minute's camera or wristband M; else the hour's working M; else the register rate or 300 W | where the worker is |
| rest (shade, indoors, or in the heat) | the camera's value if it saw them resting; else 115 W × body mass / 70 kg (ACGIH rest) | where they rest (shade counts) |
| not known | the site's **planned regime**, e.g. 45/15 → 75 % work and 25 % rest M; with no plan, counted as work (cautious) | last known value |

**Then:**
- **The NIOSH check:** below the limit = WBGT_TWA + CAV < RAL or REL at M_TWA.
- **Work allowed per hour:** the most work minutes w (rest for the rest of the hour) that keep the hour below the limit, using the worker's working and resting M and the WBGT where they work and where they rest.
- **The regime that fits:** continuous, 45/15, 30/30, 15/45, or "no work in this heat".

**Shown to the supervisor** (example from this site's test day): "This hour: 42 min work at about 300 W, 18 min rest at 26.5 °C. Allowed: 38 min work per hour". The to-do list says "Set work/rest: 38 min work, 22 min cool rest each hour (RAL)".

**Agent 6:**
- "rest still owed this hour" now comes from this calculation, not the effort-word table;
- if the worker worked longer than allowed: "worked {n} min this hour, {a} allowed" (Watch; Act if also above the limit).

## 2. Is the method right? Checks against published charts

**ACGIH TLV work/rest table** (continuous, 75/25, 50/50, 25/75 for light to very heavy work; widely used on Gulf sites; reproduced in Joubert & Bates 2008, Table 1):

| | Cells compared | Mean difference (NIOSH equations − table) | Largest difference |
|---|---|---|---|
| Acclimatized (TLV vs REL) | 14 | +0.5 °C | 1.3 °C |
| Not acclimatized (Action Limit vs RAL) | 14 | −0.3 °C | 1.0 °C |

So the hour-average equations reproduce the published work/rest table within about 1 °C.

**Holmér 2010, Fig. 1** (your link; ISO 7243:1989 chart): 210 W/m² (about 380 W) at WBGT 30 °C → 30 min work + 30 min rest.
- The NIOSH REL equations, resting in the same heat, allow **22 min** of work: stricter than the 1989 chart.
- Holmér himself says the WBGT method is cautious. The engine uses the NIOSH equations, the current standard, as ISO 7243:2017 does.

## 3. Thermal Work Limit (Abu Dhabi)

**Source:** Brake & Bates 2002, *Appl Occup Environ Hyg* 17(3):176–186, Appendix 1. The full heat balance is coded (`twl.py`):
- skin and core temperature, with core limited to 38.2 °C;
- sweat rate;
- convection, radiation and evaporation through clothing (ASHRAE 1997);
- breathing.

**Inputs at the worker's position:**
- air temperature, humidity and wind from the site weather;
- radiant temperature (Tmrt) from the heat model at their position;
- barometric pressure from the site's elevation;
- clothing from the register.

**Checked against the paper:**

| Check | Result |
|---|---|
| Table I: 62 published TWL values (3 settings of wind, pressure and clothing) | mean error 1.8 W/m², largest 8.7 W/m² |
| Worked example: 40 °C dry, 30 °C wet bulb, 0.2 m/s | 112 (paper 110) |
| After cooling, or with wind raised to 0.7 m/s | 159 and 160 (paper 158) |
| Appendix 2: the 220 W/m² limit | 218 |
| Cells the paper marks "too extreme" | 70–101 W/m² (below the light-work level) |

**One correction to the printed formula:** the paper prints the evaporation efficiency as exp(−0.4127 (1.8 λSr/Emax − 0.46)^1.168). With the 1.8, the curve jumps at both ends and the windy cases of Table I are off by up to 110 W/m². Without it, the curve joins its neighbours exactly and all 62 values are reproduced. This reading is written in the code.

**TWL is not valid for:**
- vapour-barrier suits (encapsulating clothing): no TWL is computed, and NIOSH alone applies;
- a dew point above the skin temperature.

**Zones and rules: ADOSH-SF Technical Guideline "Safety in the Heat", version 4.0, 15 July 2024, Table 1.** This is the latest version found on the Abu Dhabi Public Health Centre site.

| TWL (W/m²) | Zone | Light work (sitting, standing, light arm work) | Heavy work (carrying, climbing, lifting, pushing, whole body) | Water per hour |
|---|---|---|---|---|
| > 140 | Low risk, unrestricted | continuous, self-paced | continuous, self-paced | 0.6–1 L |
| 115–140 | Medium risk, cautionary | continuous, self-paced | **45 work / 15 rest** | light 1–1.2 L; heavy > 1.2 L |
| < 115 | High risk | **45 / 15** | **20 work / 40 rest** | > 1.2 L |

- Below 140, no unacclimatized person may work and nobody works alone. This becomes an Act alert.
- Heavy or light work comes from the camera's activity; otherwise from the working M (300 W or more counts as heavy).

**Seen on this test site** (Swiss summer, 32 °C, 37 % humidity, wind 2.1 m/s):
- TWL is 264–267 W/m², the low-risk zone.
- Meanwhile NIOSH (WBGT) puts two unacclimatized workers above their RAL.
- The two indices really do differ: TWL counts the cooling from wind and dry air, which WBGT barely does (Joubert & Bates 2008).
- When a site turns TWL on, both are shown and both can raise alerts.

## 4. Gulf rules per site (Workers → Heat rules)

**How the setting works:**
- Choosing a country fills in its rule.
- Every field can be edited: ban dates, hours, the WBGT stop value, TWL on or off.
- The planned regime is set separately.
- Default: no country rule.

| Country | Midday outdoor-work ban | Other | Checked in |
|---|---|---|---|
| Qatar | 10:00–15:30, 1 Jun–15 Sep | **Stop work when WBGT > 32.1 °C**, at any time of year (Ministerial Decision 17/2021) | Climate Change Laws of the World; Doha News; ILO 2024 brief (the decree text itself not read) |
| UAE (federal) | 12:30–15:00, 15 Jun–15 Sep | — | MoHRE announcements; Clyde & Co 2026 |
| Abu Dhabi | as UAE | **TWL zones** (ADOSH-SF v4.0, 2024) | ADPHC PDF, read directly |
| Saudi Arabia | 12:00–15:00, 15 Jun–15 Sep | — | MHRSD announcement; Clyde & Co 2026 |
| Kuwait | 11:00–16:00, 1 Jun–31 Aug | — | Clyde & Co 2026 |
| Oman | 12:30–15:30, 1 Jun–31 Aug | — | Clyde & Co 2026 |
| Bahrain | 12:00–16:00, mid-June to end of August (set each year) | — | Clyde & Co 2026 |

**Alerts:**
- Working outdoors during the ban → Act. Supervisor: "Stop outdoor work: midday ban until 15:30". Worker's band: "Midday break: stop outdoor work until 15:30…".
- WBGT above the stop value (Qatar) → Act. The worker's band says stop and cool down.
- Workers in shade, indoors or in a cool area are not flagged during the ban.

## 5. Checks done

| Check | Result |
|---|---|
| Engine tests (work/rest, ACGIH table, Holmér, Gulf presets and bans, engine + Agent 6 actions, TWL Table I) | 104 pass |
| Web type check and tests (all texts in Arabic, French and Spanish) | pass (11) |
| Real site day (3 workers, wristband positions) | Hour minutes counted (42 work + 18 rest for W01 and W02). With rest counted, their limits rose 1.0–1.5 °C. No true/false answer changed on this day. W03 worked the full hour: unchanged. |
| Browser | Heat rules dialog (Abu Dhabi, then Qatar, saved). Worker panel shows the hour, the allowed work and "Set work/rest". Arabic right to left with the TWL line. No console errors. The test site was set back to "no country rule". |

## 6. Limits

- **Rest M** is 115 W (ACGIH rest, scaled to body mass) unless the camera sees the worker resting.
- **Unknown minutes** count as work unless the site enters its planned regime.
- **Gulf rules change from year to year:** check the dates each spring (the doc's sources are from June 2026). The Qatar decree's own text was not read.
- **TWL uses the site's wind:** a sheltered spot can have less wind than the weather station, which overestimates TWL. The site can turn TWL off.
- **The midday ban is checked against the worker's position:** shade or indoors counts as allowed. A covered but hot outdoor spot may still count as outdoor work under the law.

## Sources

- Holmér I. 2010. *Global Health Action* 3:5719 (PMC2997731).
- NIOSH 2016. *Criteria for a Recommended Standard: Occupational Exposure to Heat and Hot Environments*, ch. 8, Figs 8-1/8-2.
- Brake DJ, Bates GP 2002. *Appl Occup Environ Hyg* 17(3):176–186.
- Joubert D, Bates GP 2008. *Occup Health Southern Africa*, Sept/Oct: 21–24 (ACGIH table, TWL zones).
- ADOSH-SF Technical Guideline "Safety in the Heat", v4.0, 15 July 2024 (Abu Dhabi Public Health Centre); CoP 11.0.
- Qatar Ministerial Decision 17/2021 (via Climate Change Laws of the World, Doha News, ILO Heat and OSH policy brief 2024).
- Clyde & Co, "Understanding the GCC midday work ban", June 2026; Morgan Lewis, June 2026.
