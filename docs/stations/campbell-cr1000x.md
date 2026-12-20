# Connecting the Campbell Scientific CR1000X to SolGuard

SolGuard reads the station **read-only**. It never changes the logger program, its settings or its clock.

## Which way to connect

| Way | Needs | Survives a 4G outage | Choose when |
|---|---|---|---|
| **A. Logger web server (direct)** | CR1000X OS with the web API (OS 6 or newer recommended), a read-only web account, the modem forwarding the logger's web port (80 or 443) to the internet or to SolGuard's network | Yes: SolGuard asks for every record after the last one it has (record number), the logger keeps recording in memory/SD meanwhile | The modem has a public/static IP or a VPN to SolGuard |
| **B. Through LoggerNet** | LoggerNet already collecting the station on a PC; Python 3 on that PC; SolGuard's public station link | Yes: LoggerNet catches up as usual; `toa5_push.py` sends the missed lines when the internet is back | The modem only allows LoggerNet's connection (no open web port), or the carrier uses CGNAT |
| C. MQTT | Changing the logger program (MQTT instructions) and a broker | Depends on the program | Not used: it requires changing the station program |

## Before connecting: what to check on the logger (no LoggerNet needed)

With a browser on the logger's address (or the free Device Configuration Utility over USB):

- OS version and program: `http://<logger>/?command=DataQuery&uri=dl:Status&format=json&mode=most-recent`
- Tables and fields: `http://<logger>/?command=BrowseSymbols&uri=dl:&format=json`
- One table's last records with **units and process** (Avg / Smp / Max / Min):
  `http://<logger>/?command=DataQuery&uri=dl:RawData5Seconds&format=json&mode=most-recent&p1=3`

The screenshot of the station (program `OnlySensors_2.CR1X`, table `RawData5Seconds`) shows `AirTC_Max`, `RH_Max`,
`WS_ms_Max`, `BattV_Min` and `SPN1_DIF/DNI/GHI`. **Maxima are not averages**: SolGuard shows them as "maximum" and does not
use them for WBGT unless a supervisor ticks "Use the recorded maxima anyway". Best: add a 1-minute or 10-minute table with
`AirTC_Avg`, `RH` (sample) and `WS_ms_Avg` to the logger program (done by whoever maintains the station, not SolGuard).

## A. Direct (logger web server)

1. On the logger, create a **read-only** web account (Device Configuration Utility → Datalogger → Web/HTTP
   access: `.csipasswd`, access level "Read Only").
2. On the 4G modem, forward a public port to the logger's HTTP port (or connect SolGuard through the modem's VPN).
3. SolGuard → Environmental Heat → Weather → **Connect a data logger** → *Logger web server (direct)*: name, address
   (`http://<public IP>:<port>`), user, password → **Test the connection** (shows model, OS, program, tables and which
   field is used for what) → choose the table and refresh interval → **Connect this logger**.
4. The password is kept only on the SolGuard server (`station_secrets.json`, owner-only); the dashboard never receives it.

## B. Through LoggerNet

1. LoggerNet → Setup → the station → Data Files: format **ASCII Table Data (TOA5)**, "Append to end of file".
2. SolGuard → Weather → Connect a data logger → *Through LoggerNet* → **Create the upload address** (shown once).
3. On the LoggerNet PC: `python toa5_push.py "<LoggerNet data file>.dat" <upload address>` (from `tools/stations/`),
   started by Windows Task Scheduler at log-on.

## What SolGuard does with the data

- **Heat model (WBGT, as Kim & Ham 2024):** air temperature, humidity, wind and global radiation (averages or samples
  only) replace the forecast hour by hour; measured diffuse and direct radiation (SPN1) replace SOLWEIG's own split.
  Wet bulb from Ta and RH (Stull 2011); **globe temperature is calculated** from the simulated radiant temperature and
  the wind at 1.1 m (ISO 7726). It is never taken from air temperature; with a black-globe sensor (`tg`) it is checked.
- **Outages:** the station shows *Offline* (no contact) or *Stale data* (answers, but its newest record is old); stale
  values are never shown as current and the heat maps use the forecast meanwhile.
- **Wrong logger clock or time zone:** records dated in the future are not used and not skipped; they arrive once the
  clock or the station's UTC offset is corrected.
- **History:** 7 days in `station_live.csv`, older readings in `station_archive/<month>.csv` (not deleted).

## Tests

| Test | Status |
|---|---|
| A – connection to the real CR1000X | **Needs the hardware**: logger address and read-only login |
| B – values equal LoggerNet | **Needs the hardware**: compare the Weather tab with LoggerNet's Table Monitor |
| C – disconnected station | Done in `engine/tests/test_campbell.py` against a local test server speaking the documented web API |
| D – recovery without duplicates | Same (6 missed records fetched once, nothing twice); and resent LoggerNet lines (0 new) |
| E – WBGT inputs | Same: maxima-only tables give no measured air temperature (forecast stays), DIF/DNI passed to SOLWEIG |

Tests C–E check SolGuard's behaviour, not the real logger; A and B must be run on site.
