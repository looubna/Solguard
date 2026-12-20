# SOLGUARD: Site Heat-Risk Dashboard

**[▶ Watch the walkthrough video](https://www.youtube.com/watch?v=N8rahaz_PFE)** ·
**[Live dashboard](https://web.thankfulpond-50ec0eb3.uaenorth.azurecontainerapps.io)** (sign-in required)

[![SOLGUARD walkthrough video](https://img.youtube.com/vi/N8rahaz_PFE/hqdefault.jpg)](https://www.youtube.com/watch?v=N8rahaz_PFE)



1. **Watch the video:** https://www.youtube.com/watch?v=N8rahaz_PFE
2. **Open the dashboard:** https://web.thankfulpond-50ec0eb3.uaenorth.azurecontainerapps.io
3. **Sign in** with one of these demo accounts:

| Role | Email | Password | 6-digit code |
|---|---|---|---|
| **Supervisor** (start here) | `supervisor.demo@solguard.test` | `Solguard-Eo9Lb0tp` | not needed |
| **Medical staff** | `medical.demo@solguard.test` | `Solguard-Tih6pI9f` | needed, see below |

**Code for the medical account:** in an authenticator app (Google Authenticator, Microsoft Authenticator or 1Password),
choose "enter a setup key", pick "time-based", and enter `WMAS2NSZ456CZUHS4QOKMANXTEJ65N2Z`. The app then shows the
6-digit code to type at sign-in.

The supervisor sees the site, alerts and instructions, but no individual health values. The medical account also sees each
worker's health view. These are demo accounts, not real people; please do not change their passwords, as all judges share them.

## About

Heat-risk "command centre" for a construction site, built on Kim & Ham (2023, ASCE i3CE; 2024, *Automation in
Construction* 168:105805). For one site and one day it shows the hourly heat map, the high-risk zones with their
alerts, and engineering controls (shade, rest points, schedule, sensors).

## Pipeline: one tool per step

| Step | Tool | Output |
|---|---|---|
| 1. Drone photos → 3D | **WebODM**, driven by the dashboard: the photos picked in *New analysis* are sent to WebODM (project "Heat dashboard", Detailed options) and processed there | orthophoto, DSM, DTM, point cloud, textured 3D model |
| 2. Site model | **QGIS** (headless, `engine/pipeline/qgis_site.py`) | DSM/DTM clipped to the boundary at 1 m, buildings + trees (CDSM) split by the material map, CAD/OSM buildings (`buildings.geojson`, UMEP DSM Generator), shade sails, UMEP land cover, a `.qgz` project per analysis |
| 3. Radiation | **UMEP** in QGIS: Wall Height and Aspect, Sky View Factor, **SOLWEIG** | hourly Tmrt, shadow, K↓/K↑/L↑ rasters |
| 4. Risk | `engine/pipeline/risk.py` | WBGT (paper formula: Stull wet bulb + ISO 7726 globe), UTCI, NIOSH categories → zones, alerts, controls |
| 5. Dashboard | `web/` (React + Leaflet + three.js) | heat map over the day, zones and alerts, controls, 3D model |

Weather: on-site station CSV (`time,ta,rh,ghi,ws[,pressure]`), missing hours from the Open-Meteo archive/forecast.
Users only use the dashboard; WebODM runs in the background with "Quick" settings (photos resized to 2048 px, 20 cm
terrain, 10 cm orthophoto, lowest point-cloud density): the heat model works on 1 m cells. A site is set up **once** (drone
photos, or a DSM + orthophoto exported from the drone's software in seconds) and reused for every day: another day takes
about 1.5–3 min, and sites marked "every morning" get today's forecast analysis automatically at 05:00.

## Run

**First time:**

```bash
cp engine/.env.example engine/.env                                      # then fill in the WebODM login
git clone https://github.com/OpenDroneMap/WebODM.git tools/WebODM       # only for `make webodm` (development)
brew install libomp                                                     # macOS development only
make install                                                            # development only: Python + web packages
```

Not in this repository: site data, accounts, research datasets, the video-language model and API keys. Sources and licences
of the models: `docs/agents/licences.md`.

**Everything in containers (recommended; the same setup runs on a cloud server):**

```bash
make up        # = docker compose up -d --build; dashboard on http://localhost:8090
make down
```

`compose.yaml` starts the dashboard (nginx), the engine with QGIS 4.2 + UMEP 3.0 built in (`docker/engine/`), WebODM and
its processing node. On a cloud server: copy the repo, write `engine/.env`, run `docker compose up -d --build`, and put a
web address (HTTPS) in front of port 8090. Rough size for one ~200-photo flight at a time: 8 vCPU, 32 GB RAM, 200 GB disk.

**Development on a Mac (no containers for the engine):**

```bash
make webodm    # WebODM + its processing node (Docker Desktop must be running)
make dev       # engine on :8000, dashboard on http://localhost:5173
make test      # engine (pytest) + web (vitest)
```

`engine/.env` holds `WEBODM_URL`, `WEBODM_USERNAME`, `WEBODM_PASSWORD` (written by the user; never commit it).

**QGIS + UMEP.** The official QGIS app ships NumPy 2.5, which breaks UMEP SOLWEIG. The engine runs QGIS from the conda
env `~/micromamba/envs/qgis-umep` (QGIS 4.2, NumPy 2.2, numba, pydantic, rioxarray, jaydebeapi) with
"UMEP for processing" 3.0 in the default QGIS profile. After installing or updating UMEP run
`python3 tools/patch_umep.py` (makes optional modules optional and fixes NumPy scalar casts in SOLWEIG).

## Worker monitoring (Workers tab)

Wristband readings → each worker's level (OK / Watch / Act / Urgent) and one action; supervisors see no medical values.
Heat strain: core temperature from the heart-rate series (ECTemp, Buller et al. 2013; validated bias −0.03 °C, ±0.63 °C)
and the Physiological Strain Index (Moran et al. 1998). Vital signs: XGBoost next-reading risk tier, chosen in
`engine/worker/study.py` from seven approaches on the Mou et al. (2026) wristband data; findings in `docs/worker/README.md`
(the released data has swapped blood-pressure columns; no model beats "tier stays the same" on macro-F1, XGBoost halves
false alarms). Consent is required for each upload; only derived levels are stored.

**Live wristbands:** Workers → Connect live wristbands gives a per-site device key; devices, a phone app or a gateway
(LoRaWAN network servers by webhook) post `{"readings": [{"worker", "time", "hr", "temp", "steps", "battery", "lat",
"lon", "lang"}]}` to `POST /analyses/<site>/live/readings` with header `X-Device-Key`. Levels update within ~15 s; the
tab refreshes every 30 s; raw readings are kept 24 h. Test without hardware: `tools/virtual_wristband.py`.

## Accuracy

`engine/validation/` re-runs published measurements through the same QGIS + UMEP step; results in
`docs/validation/*.json`, shown in the dashboard under **Details**:

- **V1:** Kim & Ham 2024 station, Stephenville TX.
- **V2:** Kim & Ham CRC 2024, Texas A&M lawn.
- **V3:** MaRTy cart, Guelph, 23 sites over 6 days.

Results of the retired in-engine model are kept in `docs/validation/archive/`.

**Limitations:**
- Air temperature, humidity and wind are uniform across the site.
- Shade-sail fabric heat is ignored.
- Fans and misting are advisory only.

Docs: `docs/agents/` (how each agent works and its test results), `docs/validation-methods.md`, `docs/security/roles.md`,
`docs/bench/2.0.0/report_card.md` (benchmark results), `docs/agents/licences.md`.
