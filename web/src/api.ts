/** Engine API (engine/heatsim/analysis_api.py). The pipeline behind it: WebODM -> QGIS + UMEP SOLWEIG -> risk. */
const BASE = (import.meta.env.VITE_ENGINE_URL as string | undefined) ?? 'http://localhost:8000'
export const url = (p: string) => BASE + p

/** The 3D heat scene (engine heatsim/scene3d.py). Metres, x east, z south, y up from the lowest ground; grids are base64
 * little-endian Float32, rows × cols, north row first, NaN where nothing is shown. */
export type Scene = { cols: number; rows: number; cell: number; geo: [number[], number[]]; centre: [number, number]; ground: string
  buildings: { ring: [number, number][]; base: number; height: number }[]; trees: [number, number, number, number][]
  bars: [number, number, number][]; outline: [number, number][][]; barStep: number }
export type SceneValues = { surface?: string; surfaceRange?: [number, number]; roofs?: (number | null)[]; field?: string; bars?: (number | null)[]; breaks?: number[] }
export const floats = (b64: string) => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer) }

/** An engine answer that was not OK, with its HTTP status (401: not signed in, 403: the role does not allow it). */
export class EngineError extends Error {
  constructor(msg: string, public status: number) { super(msg) }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(BASE + path, { ...init, credentials: 'include' })  // the sign-in cookie goes with every request
  if (r.status === 401 && !path.startsWith('/auth/')) window.dispatchEvent(new Event('solguard:signed-out'))  // session ended
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try {
      const d = (await r.json()).detail
      msg = typeof d === 'string' ? d  // the engine's own message
        : Array.isArray(d) ? d.map((e: { loc?: string[]; msg?: string }) => `${e.loc?.at(-1) ?? ''}: ${e.msg ?? ''}`).join('; ')  // form field checks
          : JSON.stringify(d)
    } catch { /* keep status text */ }
    throw new EngineError(msg, r.status)
  }
  return r.json()
}
const post = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export type LatLng = { lat: number; lng: number }
export type Field = 'wbgt' | 'utci' | 'twl' | 'tmrt' | 'shade' | 'sun'

export interface Advice { workRest: string; waterQtPerH: number | null }
export interface Zone {
  id: number; label: string; category: number; areaM2: number; peakWbgt: number; peakTime: string; hoursAtRisk: number
  workers: boolean; centroid: LatLng; ring: [number, number][]; advice: Record<'easy' | 'moderate' | 'hard', Advice>
}
/** Ground where people can recover: shaded most of the hot hours; WBGT averaged over them, cooler than the sunny ground by coolerC. */
export interface CoolArea { id: number; areaM2: number; centroid: LatLng; ring: [number, number][]; shadePct: number; wbgt: number; coolerC: number | null }
export interface Alert { time: string; category: number; zones: string[]; zoneIds: number[]; wbgt: number; action: string }
export interface Control {
  kind: 'shade' | 'rest' | 'schedule' | 'sensor'; title: string; effect: string; zone?: string; zoneId?: number
  where?: LatLng; sizeM?: number; gainWbgt?: number; estimated?: boolean
  added?: boolean; shadeIndex?: number  // a sail the user added (removable)
}
export interface Hour { time: string; ta: number; rh: number; ghi: number; ws: number; hi: number; fromStation: boolean }
export interface Summary {
  peakWbgt: number; peakTime: string; category: number; hoursAtRisk: number; workHours: number; areaAtRiskPct: number; actions: number
  riskHours?: string[]; workDay?: [string, string]
}
export interface Analysis {
  weatherChoice?: { mode: 'forecast' | 'file' | 'station'; station?: string | null; saved: string }   // chosen in Site & Drone after the build
  noHeat?: boolean   // the digital twin is built, the heat simulation not run yet (Digital Twin → Simulation)
  id: string; name: string; date: string; weatherSource: string; times: string[]; hours: Hour[]
  zones: Zone[]; alerts: Alert[]; controls: Control[]; summary: Summary
  coolAreas?: CoolArea[]; coolHours?: string[]  // ground in the shade (or below category 1) through the hot hours
  twlMap?: { clothing: string; lowestTwl: number | null; source: string }   // only on sites with Abu Dhabi's TWL rules
  series: { time: string; min: number; mean: number; max: number }[]
  bounds: [[number, number], [number, number]]; boundary: GeoJSON.Feature; has3d: boolean; qgisProject: string
  shades?: { lat: number; lng: number; sizeM: number; heightM: number }[]
  grid?: { crs: string; transform: number[]; shape: number[] }  // the site model's grid (transform[0] = cell size, m)
  dailyAt?: string | null; lastRun?: string; dailyDone?: string; heatSeconds?: number; forecastOf?: string; updatedAt?: string
}
export interface AnalysisItem { id: string; name: string; date?: string; ready: boolean; summary: Summary | null; job: RunJob | null; search?: RunJob | null; forecastOf?: string; updatedAt?: string }
/** A run shown in the top bar: a site build/heat run (job) or the camera search of the site (search). */
export interface RunJob { kind?: string; noPause?: boolean; id: string; stage: string; detail: string; percent: number | null; leftS?: number; paused?: boolean; error?: string; stopped?: boolean; stopping?: boolean }
export interface WebodmTask { project: number; projectName: string; task: string; name: string; images: number | null; created: string | null; extent: [number, number, number, number] | null; done: boolean; progress: number; points?: [number, number, string][] }
export interface ModelItem { id: string; name: string; date: string | null; extent: [number, number, number, number] | null }
export interface WorkerRow {
  id: string; level: number; levelLabel: string; action: string; reason: string; last: string; peakLevel: number; signal?: 'ok' | 'lost' | 'off'; quality?: { status: string; confidence: number; flags: string[]; cadence_min: number | null }
  actionKey?: string; reasonKeys?: string[]; params?: Record<string, number>; lang?: string | null; alerts?: number[]; battery?: number | null
  series: { t: string; level: number }[]
  measurements?: { coreC: number; core15C: number | null; psi: number; hr: number; nextRisk: number | null; wbgt: number | null; trend?: TrendPoint[] }
  heatTrend?: { t: string; core: number | null; forecast15: number | null }[]
  position?: { lat: number; lon: number; at: string } | null
  workload?: WorkloadInfo | null; exposure?: ExposureInfo | null
  acclim?: AcclimInfo; assessment?: Assessment; plan?: Plan; physio?: Physio; strainLevel?: number
  schedule?: Schedule | null
  registered?: boolean; name?: string | null; trade?: string | null; crew?: string | null; device?: string | null
  offTime?: 'ban_break' | 'off_shift' | null; offUntil?: string | null  // outside working time: nothing is read or shown
  deviceType?: string | null; intensity?: string | null; photo?: boolean
}
export interface TrendPoint { t: string; hr: number; core: number; forecast15?: number | null; skin?: number | null; level?: number }
/** One worker in the site's register. Supervisors' views get only name, trade, crew, wristband, intensity and photo;
 * the register page (health & safety) has the rest. */
/** A worker's physical workload (Agent 1): from a linked camera track when fresh, else the register's default. */
export interface WorkloadInfo { class: WorkloadClass | null; activity: string | null; source: 'camera' | 'register'; track?: string; at?: string; confidence?: number | null; linkedBy?: 'gps' | 'manual'
  metabolicW?: number | null; sdW?: number | null; mMethod?: string | null
  mSeries?: { t: string; w: number; method: string }[] }   // the last hour, minute by minute (effort chart)
/** Agent 2: a worker's heat exposure and recovery (no health data). */
export interface ExposureInfo {
  wbgt: number | null; category: number; state: 'work' | 'hot_rest' | 'recovery' | 'unknown'; coolArea: boolean
  minutesHot: number; wbgtHours: number; recovery: 'ok' | 'short' | 'insufficient' | 'not_required'
  restDone: number; restRequired: number; minutesSinceRecovery: number | null; at: string
  restSource?: RestSource | null; restByLaw?: boolean; restNotCounted?: number; banWorkMin?: number; cooled?: boolean
  weather?: 'measured' | 'forecast'; wbgtErr?: number | null
}
/** The rule that set a worker's rest this hour (heatsim/workrest.rest_needed): the strictest one. */
export type RestSource = 'niosh' | 'twl_zone' | 'wbgt_stop' | 'planned'
export type WorkloadClass = 'rest' | 'light' | 'moderate' | 'heavy' | 'very_heavy'
export interface WorkloadTrack {
  track: string; run: string; camera: string; worker: string | null; activity: string | null; workload: WorkloadClass | null
  linkedBy?: 'gps' | 'manual' | null; linkConfidence?: number | null; onMap?: boolean
  classProbs: Record<WorkloadClass, number> | null; metabolicW: [number, number] | null; confidence: number | null; flags: string[]; at: string
  location: { lat?: number; lng?: number }; source: string | null  // 'appearance', 'pose', 'rules', or 'vlm+…' when the slow path checked it
  bouts: { label: string; start: string; end: string; conf: number }[]
  intensity: { speed_mps: number | null; motion_energy: number | null; repetition_per_min: number | null; trunk_flexion_pct: number | null }
}
export interface WorkloadView {
  runs: { id: string; camera: string; created: string; clip: string | null; seconds: number | null; tracks: number; model: string | null; calibrated: boolean }[]
  tracks: WorkloadTrack[]; workers: Record<string, WorkloadInfo>; cameras: CameraInfo[]
}
export interface AutoCal { status: 'ok' | 'weak' | 'failed'; reason?: string | null; reasons?: { code: string; [k: string]: string | number }[]; inliers?: number; rms_px?: number; ground_error_m?: number; fov_deg?: number; fov_given?: number | null; height_m?: number; tried?: number; at?: string }
export interface CameraInfo { camera: string; calibrated: boolean; snapshot: boolean; errorM?: number; method?: 'points' | 'auto'; auto?: AutoCal; stream?: StreamInfo }
/** A live camera stream (the address stays on the engine). state: online, offline (reconnecting), stalled, starting, stopped. */
export interface StreamInfo { state: 'online' | 'offline' | 'stalled' | 'starting' | 'stopped' | 'connecting'; fps?: number | null; fpsTarget?: number; people?: number | null; lastFrame?: number | null; reconnects?: number | null; since?: string
  simulated?: boolean; activities?: string[] }
/** The live view of one camera: each worker's box, Agent 1's activity now and effort over the last minute. */
export interface CamLive { live: boolean; w?: number; h?: number; simulated?: boolean; picture?: 'live' | 'snapshot'
  people?: { track: string; box: [number, number, number, number]; activity: string | null; p: number | null; worker?: string | null
    effort?: { lo: number; hi: number; class: string | null; ts: string } | null }[]
  truth?: { folder: string; activity: string | null; source: string } | null }
export interface LiveCams { slow?: { available: boolean; perMin: number; reasons: Record<string, number>; queue: number; dropped: number; msPerCheck: number | null } | null; at?: number }
/** What the worker wears: NIOSH 2016 Table 3-2 clothing adjustment (°C added to the measured WBGT). */
export type Clothing = 'work_clothes' | 'cloth_coveralls' | 'double_layer_cloth' | 'sms_coveralls' | 'polyolefin_coveralls' | 'vapour_barrier'
export interface CrewMember {
  id: string; name: string; trade?: string | null; crew?: string | null; device?: string | null; deviceType?: string | null; lang?: string | null
  sex?: 'F' | 'M' | 'X' | null; birthYear?: number | null; heightCm?: number | null; weightKg?: number | null
  intensity?: 'light' | 'moderate' | 'heavy' | 'very heavy' | null; clothing?: Clothing | null; hrRest?: number | null
  bloodType?: string | null; bloodPressure?: string | null   // medical staff only (like hrRest)
  hrLow?: number | null; hrHigh?: number | null; tempLow?: number | null; tempHigh?: number | null; notes?: string | null
  photo?: boolean; consent?: boolean; consentAt?: string; workload?: WorkloadInfo | null; exposure?: ExposureInfo | null
  startDate?: string | null; heatExperienced?: boolean | null; hrUnreliable?: boolean | null; returnDate?: string | null; heatHoldBack?: boolean | null; acclim?: AcclimInfo
}
/** Agent 4: is the worker used to the heat; which NIOSH limit applies; today's step of the build-up. */
export interface AcclimInfo {
  status: 'acclimatized' | 'acclimatizing' | 'new' | 'returning' | 'losing' | 'not_acclimatized' | 'held_back' | 'unknown'
  limit: 'REL' | 'RAL'; acclimatized: boolean; reasons: string[]; confidence: number; heatDays14: number; runDays: number
  simulatedDays: number; hrTrend: string | null  // medical staff only (health data)
  estimatedHeatDays?: number; estimatedMin14?: number  // hot minutes counted while the GPS had no fix
  today: { day: number; of: number; share: number; allowed_min: number; used_min: number; left_min: number; over: boolean } | null
}
/** The central heat-risk engine: level, urgency and the factors behind it (codes the dashboard translates). */
export interface Assessment {
  level: number; label: string; urgency: string; confidence: number; missing: string[]
  factors: { code: string; agent: string; severity: number; params: Record<string, string | number | string[]> }[]
  limit: { kind: 'REL' | 'RAL'; wbgt: number; metabolic_w: number; workload: string; workload_source: string; wbgt_here: number | null; excess: number | null
    m_method?: string | null; clothing?: Clothing; cav?: number; wbgt_eff?: number | null }
  /** Below the NIOSH limit under the assessed conditions: REL or RAL at M, against WBGT + the clothing adjustment. */
  niosh?: { below: boolean | null; statement: string; limit_type: 'REL' | 'RAL'; limit_c: number; metabolic_w: number; m_method: string | null
    clothing: Clothing; cav_c: number; wbgt_measured_c: number | null; wbgt_eff_c: number | null; margin_c: number | null
    close_to_limit: boolean | null; wbgt_basis: string; acclimatized: boolean; m_twa_w?: number; m_rel_err?: number }
  workRest?: WorkRest | null; siteRules?: SiteRulesNow | null
  bodyRecovery?: 'recovered' | 'not_yet' | 'unknown' | 'working' | null  // Agent 3: heart rate back to normal during this rest
}
/** Site heat rules (per site): country preset (midday ban, WBGT stop, TWL zones) and the planned work/rest. */
export interface HeatRules {
  country: 'none' | 'qatar' | 'uae' | 'abu_dhabi' | 'saudi' | 'kuwait' | 'oman' | 'bahrain'
  plannedRegime: 'continuous' | '45/15' | '30/30' | '15/45' | '20/40' | null
  ban: { from: string; to: string; start: string; end: string } | null; wbgtStop: number | null; twl: boolean; source?: string | null
  cooledRest: CooledRest[]
  firstAider?: { name: string; phone: string } | null  // named on the emergency instruction
  shiftHours?: number | null  // the full working day when no shift hours are set
  shift?: { start: string; end: string } | null  // working hours: outside them nothing is read or kept
}
/** Today's midday break: the ban's hours, the supervisor's confirmation (the site stops), what is happening now. */
export interface BanBreak {
  date: string; ban: { start: string; end: string } | null; confirmed: { start: string; end: string; by: string; at: string } | null
  shift: { start: string; end: string } | null; now: { kind: 'ban_break' | 'off_shift'; until: string } | null
}
/** An air-conditioned rest place the site marked (one point covers about a room or container). */
export interface CooledRest { name: string; lat: number; lon: number; radiusM: number }
export interface HeatRulesView { rules: HeatRules; presets: Record<HeatRules['country'], { ban: HeatRules['ban']; wbgtStop: number | null; twl: boolean; source: string | null }>; regimes: string[] }
/** The hour as NIOSH judges it, and the work allowed per hour (heatsim/workrest.py). */
export interface WorkRest { workMin: number; restMin: number; regime: string; kind: 'REL' | 'RAL'; workedMin: number; restedMin: number; unknownMin: number
  mWork: number; mRest: number; wbgtWork: number; wbgtRest: number | null; mTwa: number; wbgtTwa: number; unknownAs?: string
  restSource?: RestSource | null; restByLaw?: boolean; nioshWorkMin?: number; coolRestMin?: number }
export interface SiteRulesNow { country?: string; banActive?: boolean; banEnd?: string; wbgtStop?: number | null
  twl?: { twl: number; zone: 'low' | 'medium' | 'high'; workRest: string; waterLPerH: string } | null }
/** Agent 6: the worker's message, the supervisor's actions and escalation. */
/** Agent 6: the one instruction shown for a worker (instead of a level word): what, where, how long, by when, why. */
export interface Instruction {
  key: string; worker_key: string; what: string; tone: number; why: string | null
  params: Record<string, string | number>; confirm_by: string | null; recheck: string | null
}
export interface Plan {
  instruction?: Instruction
  worker_message: { key: string; params: Record<string, number> }
  supervisor: { key: string; params: Record<string, number> }[]
  escalation: { state: 'none' | 'waiting' | 'escalated' | 'handled'; to: string[]; reason: string | null; since: string | null; waiting_min: number | null; left_min?: number }
  check_in_min: number | null
  /** while a rest or stop is asked: what GPS + wristband show the worker doing now */
  compliance?: { state: 'on_break' | 'resting_in_sun' | 'working' | 'unknown'; restDone: number | null; restNeed: number | null; since: string | null; confirmBy: string | null } | null
}
/** Agent 3 (health & safety view only). */
export interface Physio {
  heart_rate: { now?: number; trend?: string; baseline?: number; sustained_above_limit?: boolean; movement?: string | null }
  recovery: { last?: { hr1: number | null; status: string } | null }
  skin?: { now: number | null; trend: string }
  quality: { status: 'good' | 'fair' | 'poor'; confidence: number; flags: string[] }
}
export interface Workers {
  day: string; from: string; to: string; readings: number; file?: string; clothing?: string; levels: string[]; hasRiskModel: boolean; forecastModel?: string[]
  crew: { now: number[]; byHour: { hour: string; maxLevel: number; workers: number; counts: number[] }[] }; workers: WorkerRow[]
  live?: { updated: string; readings: number; last: string }
  notConnected?: CrewMember[]
  mapsUpdating?: boolean  // the heat maps are being simulated again (e.g. a new shade sail): rest is judged on the previous ones
}
export interface Measures {
  workers: number; alertsIssued: { watch: number; act: number; urgent: number }; adherencePct: number | null; fieldFalseAlarmPct: number | null
  stopAlertsJudged: number; stopAlertsIgnored: number; ignoredPct: number | null
  supervisorAlerts: number; supervisorAlertsPerHour: number | null; alertFloods: number; alertsPerHourOk: number
  symptoms: number; escalations: number; urgentAlerts: number; lostWorkMin: number; noSignalNow: number; events: number
  validated: { medianLeadMin?: number; warnedInTime?: number; trialsReachingLimit?: number; missed?: number; falseAlarmTrials?: number; calmTrials?: number; precision?: number; recall?: number; realFieldActShare?: number }
  log: { at: string; worker: string; kind: string; minutes: number | null }[]
}
/** Agent 2's full answer per worker (GET /analyses/{id}/exposure): the day's work/rest pattern and data quality. */
export interface ExposureDetail {
  current?: { time: string; wbgt: number | null; tmrt?: number | null; zone?: string | null; state: string; category: number } | null
  cumulative?: { wbgt_hours: number; excess_c_hours: number }
  high_risk?: { minutes_cat1_plus: number; minutes_cat2_plus: number; hot_periods: number; longest_hot_period_min: number; ban_work_min?: number }
  recovery?: { required_last_hour_min: number; done_last_hour_min: number; status: string; required_source?: string; limit_kind?: string }
  pattern?: { state: 'work' | 'hot_rest' | 'recovery' | 'unknown'; start: string; end: string; minutes: number; wbgt_mean: number | null }[]
  quality?: { minutes: number; position_known_pct: number; activity_known_pct: number; position_sources?: Record<string, number> }
}
/** Agent 4's full answer per worker (GET /analyses/{id}/acclimatization): heat minutes day by day. */
export interface AcclimDetail { status: string; limit: 'REL' | 'RAL'; history?: { heat_min_by_day?: Record<string, number>; heat_days_14: number; run_days: number; days_since_heat?: number | null } }
export type Weather = { ta: number | null; rh: number | null; ghi: number | null; ws: number | null }
export type LoggerMap = Record<string, { field: string; units: string; kind: string; forHeat: boolean }>
/** A Campbell Scientific logger station: connection health and what each logger field is. */
export interface LoggerInfo {
  url?: string | null; table?: string | null; everyS?: number | null; intervalS?: number | null; model?: string | null; os?: string | null; program?: string | null
  lastOk?: string | null; lastTry?: string | null; lastError?: string | null; failures?: number | null; paused?: boolean | null
  allowMax?: Record<string, boolean> | null; mapNotes?: string[] | null; utcOffset?: number | null; format?: string | null; clockProblem?: string | null
  map: LoggerMap; state: 'live' | 'stale' | 'offline' | 'waiting' | 'paused'; ageS: number | null; staleAfterS: number
}
export type LoggerExtra = Partial<Record<'dif' | 'dni' | 'batt' | 'tg' | 'ta_max' | 'rh_max' | 'ws_max' | 'ghi_max', number | null>>
export interface StationRow {
  id: string; name: string; use: boolean; since: string; readings: number; last: ({ time: string; extra?: LoggerExtra } & Weather) | null
  source?: string | null; ref?: string | null; logger?: LoggerInfo
}
export interface LoggerTest {
  tables: string[]; table: string; model: string | null; os: string | null; program: string | null; station: string | null; intervalS: number | null
  fields: { name: string; units: string; process: string }[]; map: LoggerMap; notes: string[]
}
export interface LoggerIn { name: string; url: string; username?: string; password?: string; table?: string; everyS?: number; utcOffset?: number }
export interface StationsStatus {
  hourly: boolean; liveEveryMin?: number; stations: StationRow[]; site: (Weather & { stations: number }) | null; disagreeC: number
  warnings: { hour: string; spreadC: number; warmer: string; cooler: string }[]; warningHours: number
}
export interface NowResult {
  time: string; measured: Weather; stations: number; wbgtMax: number | null; wbgtMean: number | null; category: number; areaAtRiskPct: number
  zones: Zone[]; alerts: Alert[]; steps: number; seconds: number; ranAt: string
}
export interface NowStatus { site: string; running: boolean; possible: boolean; result: NowResult | null; error: string | null }
export interface StationLogRow extends Weather { tg?: number | null; station: string; name: string; time: string; received: string | null; via: string | null; fresh?: boolean }
export interface StationAccess { id: string; key: string; link: string; url: string | null }
export interface PhotoUpload { uploadId: string; count: number; withGps: number; extent: [number, number, number, number] | null; points: [number, number, string][] }
/** Camera Coverage Optimization (engine/camcoverage) */
export type CovLevel = 'geometric' | 'detect' | 'recognize'
export interface CovLens { key?: string; type?: 'fixed' | 'ptz' | 'panoramic'; name: string; width_px: number; height_px: number; hfov: number; vfov: number; price: number; zoom?: number; zoomAt?: number; projection?: 'cylindrical' }
export type CovAction = 'retain' | 'reorient' | 'install' | 'not needed' | 'not simulated'
export interface CovWhy { code: 'retain' | 'reorient' | 'install' | 'not_needed' | 'excluded'; uniqueM2?: number; uniqueHighM2?: number; requiredM2?: number; highActivityM2?: number
  pan?: number; tilt?: number; zoom?: number; fromPan?: number; fromTilt?: number; cost?: number; blocking?: string[] }
export interface CovFeasibility { structure: string; power: string; network: string; access: string; status: 'verified' | 'unverified'; protection: string }
export interface CovCamera {
  id: string; spotId?: number; kind: string; label: string; feasibility?: CovFeasibility | null; cost?: number
  lat: number; lon: number; heightM: number; pan: number; tilt: number; lens: CovLens; detectRangeM: number; recognizeRangeM: number
  areaM2: Record<CovLevel | 'blocked', number>; highAreaM2: number; highActivityM2?: number; medianDistanceM?: number | null
  role?: 'existing' | 'new'; action?: CovAction; type?: string; why?: CovWhy
}
export interface CovShare { areaM2: number; geometric: number; detect: number; recognize: number; uncoveredM2: number }
export interface CovSummary {
  cameras: number; weightedCoverage: Record<CovLevel, number>; criticalCoverage: Record<CovLevel, number | null>
  areaM2: { site: number; detect: number; geometricOnly: number; recognize: number; uncovered: number; criticalUncovered: number; seenTwiceOrMore: number }
  overlapShare: number; blindSpots: { areaM2: number; highAreaM2: number; lat: number; lon: number }[]; blindSpotCount: number
  byClass?: Partial<Record<'high' | 'medium' | 'normal', CovShare>>; byZone?: Record<string, CovShare>
}
export interface CovMethodRow { method: string; newCameras: number; cost: number; high: number | null; medium: number | null; normal?: number | null; seconds: number }
export interface CovRequirement { zone: 'high' | 'medium' | 'normal'; level: CovLevel; targetShare: number; achievedShare: number | null; met: boolean; reachableShare: number | null; cells: number; unreachableCells: number }
export interface CovPlan {
  totals: { existingInInventory: number; existingCandidates: number; existingKept: number; existingReoriented: number; existingNotNeeded: number; existingNotSimulated: number
    newCameras: number; newTypes: Record<string, number>; newCost: number; reorientCost: number; totalCost: number }
  existing: { id: string; action: CovAction; why: CovWhy; type?: string | null; verification: string; missing: string[]; source?: string }[]
  requirements: CovRequirement[]; phases: { phase: string; status: string; gap: number | null; seconds: number }[]
  size: { configurations: number; variables: number; constraints: number }; limits: { maxNewCameras: number | null; budget: number | null }; priceNote: string
}
export interface InvCamera {
  id: string; source: 'manual' | 'detected' | 'calibrated'; status: 'candidate' | 'confirmed' | 'rejected'; name: string
  lat: number | null; lon: number | null; heightM: number | null; type: 'fixed' | 'ptz' | 'panoramic' | null
  widthPx: number | null; heightPx: number | null; hfov: number | null; vfov: number | null; zoom: number | null; pan: number | null; tilt: number | null
  adjustable: 'no' | 'bracket' | 'motorized' | null; panMin: number | null; panMax: number | null; tiltMin: number | null; tiltMax: number | null
  nightVision: 'yes' | 'no' | null; power: 'yes' | 'no' | null; network: 'yes' | 'no' | null; constraints: string
  missing: string[]; blocking: string[]; verification: 'complete' | 'needs verification'; simulated: boolean
  detection?: { confidence: number; method: string | null; errorM: number | null; note: string | null; views: { photo: string; box: number[]; confidence: number; query: string; crop: string }[] } | null
}
export interface CovRun { J: number; weightedCoverage: number; criticalCoverage: number | null; overlap: number; cameras: number; cost?: number; seconds: number; feasible?: boolean; generations?: number; seed?: number }
export interface CovResult {
  at: string; config: Record<string, unknown>; lens: CovLens
  inputs: { input: string; available: boolean; note: string }[]
  priority: { report: { layer: string; available: boolean; note: string }[]; warnings: string[]; counts: { high: number; medium: number; normal: number } }
  spots: { id: number; kind: string; label: string; heightM: number; cost: number; feasibility: CovFeasibility; lat: number; lon: number }[]
  recommended: { method: string; objective: { J: number; feasible: boolean; cost: number }; summary: CovSummary; cameras: CovCamera[] }
  comparison: { methods?: CovMethodRow[]; greedy?: CovRun; genetic?: { runs: CovRun[]; seededWithGreedy: CovRun; stability: { meanJ: number; sdJ: number } }; curve?: (CovRun & { n: number })[] }
  existing: null | { summary: CovSummary; cameras: CovCamera[]; optimizedSameCount?: CovRun }
  plan?: CovPlan
  runtime: { visibilitySeconds: number; optimizationSeconds?: number; totalSeconds: number; configurations: number; useful?: number; cells: number; spots: number }
}
export interface CovSettings {
  mounts: { id: string; name: string; lat: number; lon: number; heightM: number; kind: string; power: string; network: string; access: string }[]
  zones: { geometry: GeoJSON.Polygon; class: 'high' | 'medium' | 'keepout' }[]; points: { lat: number; lon: number; sigma?: number }[]
  obstacles: { lat: number; lon: number; w: number; l: number; h: number }[]; config: Record<string, unknown>
}
export type AreaType = 'excavation' | 'storage' | 'loading' | 'work' | 'road'
/** A site work area (Camera Coverage): found in the drone survey (a candidate to confirm) or drawn by the supervisor. */
export interface WorkArea { id: string; type: AreaType; status: 'candidate' | 'confirmed' | 'rejected'; geometry: GeoJSON.Polygon; areaM2: number
  confidence?: number | null; why?: { code: 'below' | 'pile' | 'vehicle' | 'strip' | 'sheeting'; v?: number }; method?: 'image' | '3d' | 'both'; source?: string }
/** A heat zone's work/rest plan, confirmed by the supervisor (NIOSH's or their own). */
export interface ZonePlan { source: 'niosh' | 'custom'; work: number; rest: number; stagger: 'together' | 'staggered'; groups: number; span: 'risk' | 'shift'
  nioshRest?: number; belowNiosh?: boolean; by?: string; at?: string }
export interface BreakPlans { zones: { id: number; label: string; category: number; niosh: { work: number; rest: number } | null; hours: string[]; plan: ZonePlan | null }[]
  lunch: { start: string; end: string; by?: string; at?: string } | null; lunchProposal: { start: string; end: string } }
/** A worker's breaks today and what they should be doing now (from their zone's plan, lunch and the midday ban). */
export interface Schedule { state: 'working' | 'rest' | 'lunch' | 'ban'; until: string | null; next?: string | null; m?: number; zone: string | null
  blocks: { start: string; end: string; kind: 'rest' | 'lunch' | 'ban'; zone?: string; m: number }[] }
export interface CovState { result: CovResult | null; settings: CovSettings; lenses: Record<string, CovLens>; defaults: Record<string, unknown>; running: Job[]
  areas?: WorkArea[]; areaSearch?: { at: string; candidates: number; proposals: number } | null; areaSearching?: Job[]
  inventory: InvCamera[]; priceNote: string; detecting: Job[]
  sitePhotos?: { count: number; source: 'upload' | 'webodm' | null; lastSearch: { at: string; photos: number; candidates: number; source: string } | null } }

export interface Job { stage: string; detail: string; analysisId: string; error?: string; position?: number; waitS?: number; reused?: boolean }

export type Role = 'supervisor' | 'medical'
export type Cap = 'view' | 'act' | 'manage' | 'health' | 'users' | 'medical_users'
/** The signed-in user (engine heatsim/auth.py): role and what they may do on each site they belong to. */
export type Me = { id: string; email: string; name: string; sites: Record<string, Role>; mustChange?: boolean
  needsCode: boolean; totp: boolean; roles: Record<string, Role | null>; caps: Record<string, Cap[]>; capsAnywhere: Cap[]
  grants: Role[] }  // the roles this person may give: supervisors add supervisors, medical staff add medical staff
export type UserRow = { id: string; email: string; name: string; sites: Record<string, Role>; disabled?: boolean
  mustChange?: boolean; created?: string; totp: boolean; needsCode: boolean }
export type NewSecret = { tempPassword?: string; totpKey?: string; totpUri?: string }
export type AccessRequestIn = { name: string; email: string; authority: string; licence: string; expiry: string | null; privacy: boolean }
export type AccessRequest = { id: string; name: string; email: string; authority: string; authorityName: string; licence: string
  expiry?: string | null; created: string; nameFromId?: string | null; verifiedBy?: { name: string; level: string } | null }
/** National digital identities (engine heatsim/national_id.py): UAE PASS, eKey, Nafath, THEQA, Tawtheeq, Kuwait Mobile ID. */
export type NationalIdOption = { key: string; name: string; country: string; available: boolean; env: string | null; kind: string }
export type NationalIdentity = { verified: boolean; provider?: string; name?: string; email?: string; level?: string }
/** Health authorities that license medical staff where the sites are (engine heatsim/auth.py AUTHORITIES). */
export const AUTHORITIES: Record<string, string> = {
  DHA: 'Dubai Health Authority', DOH: 'Department of Health – Abu Dhabi', MOHAP: 'UAE Ministry of Health and Prevention',
  DHP: 'Qatar Ministry of Public Health – Department of Healthcare Professions', SCFHS: 'Saudi Commission for Health Specialties',
  NHRA: 'Bahrain National Health Regulatory Authority', 'MOH-KW': 'Kuwait Ministry of Health', 'MOH-OM': 'Oman Ministry of Health',
}
export type AuditLine = { at: string; event: string; by?: string; [k: string]: unknown }

export const authApi = {
  me: () => call<Me>('/auth/me'),
  login: (email: string, password: string, code?: string) => call<Me>('/auth/login', post({ email, password, code: code || null })),
  logout: () => call<{ ok: boolean }>('/auth/logout', { method: 'POST' }),
  password: (current: string, next: string) => call<{ ok: boolean }>('/auth/password', post({ current, new: next })),
  users: () => call<UserRow[]>('/auth/users'),
  addUser: (u: { email: string; name: string; sites: Record<string, Role> }) => call<UserRow & NewSecret>('/auth/users', post(u)),
  updateUser: (id: string, u: Partial<Pick<UserRow, 'name' | 'sites' | 'disabled'>>) =>
    call<UserRow & NewSecret>(`/auth/users/${id}`, { ...post(u), method: 'PUT' }),
  deleteUser: (id: string) => call<{ ok: boolean }>(`/auth/users/${id}`, { method: 'DELETE' }),
  resetPassword: (id: string) => call<NewSecret>(`/auth/users/${id}/reset`, { method: 'POST' }),
  newKey: (id: string) => call<NewSecret>(`/auth/users/${id}/totp`, { method: 'POST' }),
  audit: () => call<AuditLine[]>('/auth/audit'),
  requestAccess: (r: AccessRequestIn) => call<{ ok: boolean; verifiedBy: string | null }>('/auth/requests', post(r)),
  requests: () => call<AccessRequest[]>('/auth/requests'),
  approve: (id: string, site: string, checked: boolean) => call<UserRow & NewSecret>(`/auth/requests/${id}/approve`, post({ site, checked })),
  reject: (id: string) => call<{ ok: boolean }>(`/auth/requests/${id}/reject`, { method: 'POST' }),
  nationalIds: () => call<NationalIdOption[]>('/auth/national'),
  nationalIdentity: () => call<NationalIdentity>('/auth/national/identity'),
  nationalStart: (key: string, intent: 'login' | 'request') => url(`/auth/national/${key}/start?intent=${intent}`),
  siteAudit: (aid: string) => call<AuditLine[]>(`/analyses/${aid}/audit`),
}

/** Agent 5 (engine/simsettings): every SOLWEIG setting, who chose it and why. */
export interface SimSetting {
  key: string; group: string; name: string; unit: string; meaning: string; value: number | boolean; default: number | boolean
  current: number | boolean | null; changed: boolean; how: 'rule' | 'fit' | 'fixed' | 'site'; why: string; source: string
  agent?: { value: number | boolean; why: string; sources: string[] }
  user?: { value: number | boolean }; editable?: boolean; min?: number; max?: number; boolean?: boolean
}
export interface SimSettings {
  groups: Record<string, string>; settings: SimSetting[]; checks: { ok: boolean; text: string; action?: { kind: 'widen_survey' | 'add_globe'; marginM?: number } }[]
  expected: { tmrtRmse: number; basis: string; tests?: { id: string; place: string; n: number; rmse: number; bias: number; papers?: { label: string; url: string }[]; data?: { label: string; url: string | null } }[] }; changes: number; applied: boolean; heatDone?: boolean
  agentAvailable: boolean; agentModel: string; agentBudget?: { usedThisMonth: number; monthLimit: number }; run: { running: boolean; stage?: string; error?: string | null; queued?: boolean; position?: number; waitS?: number; jobId?: string; startedAt?: number | null }
  agent: null | { at: string; model: string; summary: string | null; changes: { key: string; value: number | boolean; why: string; sources: string[] }[]
    refused: string[]; searches: string[]; sources: { url: string; title: string }[]; stop: string | null
    headline?: string | null; findings?: { text: string; tone: 'good' | 'warn' | 'info' }[]
    trials: { label: string; changes?: Record<string, number>; meanChangeC?: number; largestP95AbsChangeC?: number; hottestHour?: { meanChangeC?: number; siteMeanTmrtC?: number } }[]
    validations?: ({ changes: Record<string, number> } & Record<string, unknown>)[] }
  pointResults: { id: number; name: string; time: string; tmrt: number; pet: number; utci: number }[]
}

export const api = {
  analyses: () => call<AnalysisItem[]>('/analyses'),
  analysis: (id: string) => call<Analysis>(`/analyses/${id}`),
  webodmTasks: () => call<WebodmTask[]>('/webodm/tasks'),
  models: () => call<ModelItem[]>('/models'),
  newUpload: (bytes = 0) => call<PhotoUpload>(`/photo-uploads?bytes=${Math.round(bytes)}`, { method: 'POST' }),  // engine checks the disk first
  addPhotos: (uid: string, files: File[]) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f))
    return call<PhotoUpload>(`/photo-uploads/${uid}`, { method: 'POST', body: fd })
  },
  photoUrl: (uid: string, name: string) => url(`/photo-uploads/${uid}/photo/${encodeURIComponent(name)}`),
  taskPhotoUrl: (project: number, task: string, name: string) => url(`/webodm/photo/${project}/${task}/${encodeURIComponent(name)}`),
  uploadModel: (files: File[]) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f))
    return call<{ uploadId: string; extent: [number, number, number, number]; hasDtm: boolean }>('/model-uploads', { method: 'POST', body: fd })
  },
  start: (body: { name: string; boundary: GeoJSON.Feature; date: string; photoUpload?: string; modelUpload?: string; fromSite?: string; dailyAt?: string; webodmTask?: { project: number; task: string }; modelId?: string; analysisId?: string; stationCsv?: string; logger?: LoggerIn; publicStation?: { source: string; ref: string; name: string }; twinOnly?: boolean }) =>
    call<{ jobId: string; analysisId: string }>('/analyses', post(body)),
  job: (id: string) => call<Job>(`/analysis-jobs/${id}`),
  jobStop: (id: string, mode: 'pause' | 'discard' = 'discard') => call<{ state: 'stopped' | 'stopping' }>(`/analysis-jobs/${id}/stop?mode=${mode}`, { method: 'POST' }),
  resumeRun: (aid: string) => call<{ jobId: string }>(`/analyses/${aid}/resume`, { method: 'POST' }),
  discardRun: (aid: string) => call<{ discarded: string }>(`/analyses/${aid}/discard`, { method: 'POST' }),
  jobLog: (id: string) => call<{ lines: string[] }>(`/analysis-jobs/${id}/log`),
  addShade: (id: string, s: { lat: number; lng: number; sizeM: number; heightM: number }) => call<{ jobId: string; analysisId: string }>(`/analyses/${id}/shades`, post(s)),
  simSettings: (id: string) => call<SimSettings>(`/analyses/${id}/simsettings`),
  surveyArea: (id: string, marginM: number) => call<GeoJSON.Feature>(`/analyses/${id}/survey-area?margin=${marginM}`),
  simValue: (id: string, key: string, value: number | boolean | null) => call<SimSettings>(`/analyses/${id}/simsettings/value`, { ...post({ key, value }), method: 'PUT' }),
  simAgent: (id: string) => call<{ running: boolean }>(`/analyses/${id}/simsettings/agent`, { method: 'POST' }),
  simApply: (id: string, agent: boolean) => call<{ jobId: string; analysisId: string }>(`/analyses/${id}/simsettings/apply`, post({ agent })),
  removeShade: (id: string, i: number) => call<{ jobId: string; analysisId: string }>(`/analyses/${id}/shades/${i}`, { method: 'DELETE' }),
  point: (id: string, lat: number, lng: number, hour: string) =>
    call<Partial<Record<Field, number | null>> & { category?: number }>(`/analyses/${id}/point?lat=${lat}&lng=${lng}&hour=${encodeURIComponent(hour)}`),
  layerUrl: (id: string, field: Field, hour: string) => url(`/analyses/${id}/layer/${field}/${hour.replace(':', '')}`),
  orthoUrl: (id: string) => url(`/analyses/${id}/ortho`),
  coverage: (id: string) => call<CovState>(`/analyses/${id}/coverage`),
  coverageSettings: (id: string, st: CovSettings) => call<CovSettings>(`/analyses/${id}/coverage/settings`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(st) }),
  inventorySave: (id: string, cam: Partial<InvCamera>) => call<InvCamera>(`/analyses/${id}/coverage/inventory`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(cam) }),
  inventoryDelete: (id: string, cid: string) => call<{ deleted: string }>(`/analyses/${id}/coverage/inventory/${cid}`, { method: 'DELETE' }),
  detectCameras: (id: string, files: File[]) => { const fd = new FormData(); for (const f of files) fd.append('files', f); return call<{ jobId: string }>(`/analyses/${id}/coverage/detect`, { method: 'POST', body: fd }) },
  areaSearch: (id: string) => call<{ jobId: string }>(`/analyses/${id}/coverage/areas/search`, { method: 'POST' }),
  areaSave: (id: string, a: Partial<WorkArea>) => call<WorkArea>(`/analyses/${id}/coverage/areas`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(a) }),
  areaDelete: (id: string, aid: string) => call<{ deleted: string }>(`/analyses/${id}/coverage/areas/${aid}`, { method: 'DELETE' }),
  detectResume: (id: string) => call<{ jobId: string }>(`/analyses/${id}/coverage/detect-resume`, { method: 'POST' }),
  detectDiscard: (id: string) => call<{ discarded: string }>(`/analyses/${id}/coverage/detect-discard`, { method: 'POST' }),
  detectSitePhotos: (id: string) => call<{ jobId: string; photos: number }>(`/analyses/${id}/coverage/detect-site`, { method: 'POST' }),
  detectionCropUrl: (id: string, name: string) => url(`/analyses/${id}/coverage/detections/${name}`),
  coverageRun: (id: string, over: Record<string, unknown> = {}) => call<{ jobId: string }>(`/analyses/${id}/coverage/run`, post(over)),
  coverageEvaluate: (id: string, cameras: { id?: string; lat: number; lon: number; heightM: number; pan: number; tilt: number; lens?: string }[], config: Record<string, unknown> = {}) =>
    call<{ summary: CovSummary; cameras: CovCamera[]; layers: { coverage: { png: string; bounds: [[number, number], [number, number]] } } }>(`/analyses/${id}/coverage/evaluate`, post({ cameras, config })),
  /** A coverage map layer as an object URL with its bounds (sent in the X-Bounds header). */
  coverageLayer: async (id: string, name: 'coverage' | 'priority') => {
    const r = await fetch(`${BASE}/analyses/${id}/coverage/layer/${name}?t=${Date.now()}`, { credentials: 'include' })
    if (!r.ok) throw new EngineError(`${r.status}`, r.status)
    return { url: URL.createObjectURL(await r.blob()), bounds: JSON.parse(r.headers.get('X-Bounds') ?? 'null') as [[number, number], [number, number]] }
  },
  orthoBounds: (id: string) => call<[[number, number], [number, number]]>(`/analyses/${id}/ortho-bounds`),
  pointcloudUrl: (id: string) => url(`/analyses/${id}/pointcloud.bin`),
  contoursUrl: (id: string, step = 1) => url(`/analyses/${id}/contours.geojson?step=${step}`),
  contoursDxfUrl: (id: string, step = 1) => url(`/analyses/${id}/contours.dxf?step=${step}`),
  building: (id: string) => call<{ name: string; boundary: GeoJSON.Feature | null; points: [number, number, string][] }>(`/analyses/${id}/building`),
  saveWeather: (id: string, body: { date: string; mode: 'forecast' | 'file' | 'station'; stationCsv?: string; publicStation?: { source: string; ref: string; name: string }; logger?: LoggerIn }) =>
    call<{ ok: boolean }>(`/analyses/${id}/weather`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  packageUrl: (id: string) => url(`/analyses/${id}/package`),   // the whole project as one ZIP
  deleteProject: (id: string) => call<{ deleted: string }>(`/analyses/${id}`, { method: 'DELETE' }),
  importProject: (f: File) => { const fd = new FormData(); fd.append('file', f); return call<{ analysisId: string; name: string }>('/projects/import', { method: 'POST', body: fd }) },
  glbUrl: (id: string) => url(`/analyses/${id}/model.glb`),
  workload: (id: string) => call<WorkloadView>(`/analyses/${id}/workload`),
  workloadVideo: (id: string, file: File, camera: string) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('camera', camera)
    return call<{ jobId: string; analysisId: string }>(`/analyses/${id}/workload/video`, { method: 'POST', body: fd })
  },
  workloadLink: (id: string, track: string, worker: string | null) =>
    call<Record<string, string>>(`/analyses/${id}/workload/link`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ track, worker }) }),
  cameraSnapshotUrl: (id: string, cam: string, v: number) => url(`/analyses/${id}/cameras/${cam}/snapshot?v=${v}`),
  calibrateCamera: (id: string, cam: string, body: { image: number[][]; lonlat: number[][]; size: number[] }) =>
    call<{ errorM: number }>(`/analyses/${id}/cameras/${cam}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  autoCalibrate: (id: string, cam: string, pin: [number, number] | null, fovDeg: number | null) =>
    call<{ jobId: string }>(`/analyses/${id}/cameras/${cam}/auto-calibrate`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ pin, fov_deg: fovDeg }) }),
  autoCalibration: (id: string, cam: string) => call<AutoCal>(`/analyses/${id}/cameras/${cam}/auto-calibrate`),
  autoOverlayUrl: (id: string, cam: string, v: number) => url(`/analyses/${id}/cameras/${cam}/auto-overlay?v=${v}`),
  confirmAutoCalibration: (id: string, cam: string) => call<{ errorM: number }>(`/analyses/${id}/cameras/${cam}/auto-calibrate/confirm`, { method: 'PUT' }),
  heatRules: (id: string) => call<HeatRulesView>(`/analyses/${id}/heat-rules`),
  banBreak: (id: string) => call<BanBreak>(`/analyses/${id}/ban-break`),
  confirmBanBreak: (id: string, b: { start: string; end: string }) => call<BanBreak>(`/analyses/${id}/ban-break`, post(b)),
  saveHeatRules: (id: string, body: Partial<HeatRules> & { custom: boolean }) =>
    call<HeatRulesView>(`/analyses/${id}/heat-rules`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  setStream: (id: string, cam: string, url: string, fps: number) =>
    call<{ camera: string; stream: boolean }>(`/analyses/${id}/cameras/${cam}/stream`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url, fps }) }),
  simcamOptions: (id: string) => call<{ options: { folder: string; activity: string | null; clips: number }[]; note: string }>(`/analyses/${id}/cameras-simulate`),
  simcamStart: (id: string, cam: string, folders: string[]) => call<{ camera: string; seconds: number; clips: number }>(`/analyses/${id}/cameras/${cam}/simulate`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ folders }) }),
  cameraLive: (id: string, cam: string) => call<CamLive>(`/analyses/${id}/cameras/${cam}/live`),
  cameraLiveJpg: (id: string, cam: string, v: number) => url(`/analyses/${id}/cameras/${cam}/live.jpg?v=${v}`),
  deleteStream: (id: string, cam: string) => call<{ camera: string; stream: boolean }>(`/analyses/${id}/cameras/${cam}/stream`, { method: 'DELETE' }),
  camerasLive: (id: string) => call<LiveCams>(`/analyses/${id}/cameras-live`),
  workloadDelete: (id: string, run: string) => call<{ deleted: string }>(`/analyses/${id}/workload/${run}`, { method: 'DELETE' }),
  scene: (id: string) => call<Scene>(`/analyses/${id}/scene`),
  sceneValues: (id: string, field: Field, hour: string | null, live: string | null) =>
    call<SceneValues>(`/analyses/${id}/scene/${field}?${live ? `live=1&v=${encodeURIComponent(live)}` : `hour=${encodeURIComponent(hour ?? '')}`}`),
  files: (id: string) => call<{ key: string; group: string; label: string; size: number | null }[]>(`/analyses/${id}/files`),
  fileUrl: (id: string, key: string) => url(`/analyses/${id}/files/${key}`),
  workers: (id: string, detail = false, forecast = false) => {
    const q = [detail && 'detail=true', forecast && 'forecast=true'].filter(Boolean).join('&')
    return call<Workers>(`/analyses/${id}/workers${q ? `?${q}` : ''}`)
  },
  uploadWorkers: (id: string, file: File, consent: boolean, clothing: string) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('consent', String(consent))
    fd.append('clothing', clothing)
    return call<Workers>(`/analyses/${id}/workers`, { method: 'POST', body: fd })
  },
  liveKey: (id: string, consent: boolean, clothing: string) => {
    const fd = new FormData()
    fd.append('consent', String(consent))
    fd.append('clothing', clothing)
    return call<{ key: string; endpoint: string; header: string; columns: string[]; note: string }>(`/analyses/${id}/live/key`, { method: 'POST', body: fd })
  },
  wristsim: (id: string) => call<{ workers: Record<string, { scenario: 'normal' | 'strain' | 'emergency' | 'unwell' | 'lost' | 'obeys' | 'ignores' | 'sun_rest'; since: string }>; stepS: number; airC: number }>(`/analyses/${id}/wristsim`),
  wristsimSet: (id: string, wid: string, on: boolean, scenario: 'normal' | 'strain' | 'emergency' | 'unwell' | 'lost' | 'obeys' | 'ignores' | 'sun_rest' = 'normal') => call<unknown>(`/analyses/${id}/wristsim/${encodeURIComponent(wid)}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ on, scenario }) }),
  wristsimStop: (id: string, clear: boolean) => call<{ stopped: string[] }>(`/analyses/${id}/wristsim?clear=${clear}`, { method: 'DELETE' }),
  liveStatus: (id: string) => call<{ active: boolean; since?: string; simulatedOnly?: boolean; live: { updated: string; readings: number; last: string } | null }>(`/analyses/${id}/live`),
  liveStop: (id: string) => call<{ stopped: boolean }>(`/analyses/${id}/live`, { method: 'DELETE' }),
  measures: (id: string) => call<Measures>(`/analyses/${id}/workers/measures`),
  addEvent: (id: string, e: { worker: string; kind: string; minutes?: number }) => call<Measures>(`/analyses/${id}/workers/events`, post(e)),
  deleteWorkers: (id: string) => call<{ deleted: boolean }>(`/analyses/${id}/workers`, { method: 'DELETE' }),
  crew: (id: string) => call<CrewMember[]>(`/analyses/${id}/crew`),
  putCrew: (id: string, m: CrewMember, isNew = false) => call<CrewMember[]>(`/analyses/${id}/crew${isNew ? '?new=true' : ''}`, { ...post(m), method: 'PUT' }),
  workerLog: (id: string, wid: string) => call<{ health: boolean; rows: Record<string, string | number | null>[]; total: number }>(`/analyses/${id}/workers/${encodeURIComponent(wid)}/log`),
  workerLogCsvUrl: (id: string, wid: string) => url(`/analyses/${id}/workers/${encodeURIComponent(wid)}/log?csv=true`),
  breaks: (id: string) => call<BreakPlans>(`/analyses/${id}/breaks`),
  breaksZone: (id: string, zid: number, q: ZonePlan) => call<ZonePlan>(`/analyses/${id}/breaks/zones/${zid}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(q) }),
  breaksZoneDelete: (id: string, zid: number) => call<unknown>(`/analyses/${id}/breaks/zones/${zid}`, { method: 'DELETE' }),
  breaksLunch: (id: string, start: string, end: string) => call<unknown>(`/analyses/${id}/breaks/lunch`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ start, end }) }),
  breaksLunchDelete: (id: string) => call<unknown>(`/analyses/${id}/breaks/lunch`, { method: 'DELETE' }),
  workerMessages: (id: string, wid: string) => call<{ messages: { at: string; kind: string; key: string; params: Record<string, string | number>; lang?: string | null }[] }>(`/analyses/${id}/workers/${encodeURIComponent(wid)}/messages`),
  deleteReadings: (id: string, wid: string) => call<{ deleted: number }>(`/analyses/${id}/live/readings/${encodeURIComponent(wid)}`, { method: 'DELETE' }),
  deleteCrew: (id: string, wid: string) => call<CrewMember[]>(`/analyses/${id}/crew/${encodeURIComponent(wid)}`, { method: 'DELETE' }),
  crewPhotoUrl: (id: string, wid: string, v = 0) => url(`/analyses/${id}/crew/${encodeURIComponent(wid)}/photo?v=${v}`),
  putCrewPhoto: (id: string, wid: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('consent', 'true')
    return call<CrewMember>(`/analyses/${id}/crew/${encodeURIComponent(wid)}/photo`, { method: 'PUT', body: fd })
  },
  deleteCrewPhoto: (id: string, wid: string) => call<{ deleted: boolean }>(`/analyses/${id}/crew/${encodeURIComponent(wid)}/photo`, { method: 'DELETE' }),
  importCrew: (id: string, file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('consent', 'true')
    return call<CrewMember[]>(`/analyses/${id}/crew/import`, { method: 'POST', body: fd })
  },
  twinEstimate: (photos: number) => call<{ seconds: number; measured: number }>(`/twin-estimate?photos=${photos}`),
  runEstimate: (site?: string) => call<{ seconds: number; basis: 'this site' | 'other sites' | 'default' }>(`/run-estimate${site ? `?site=${encodeURIComponent(site)}` : ''}`),
  setDaily: (id: string, at: string | null) => call<{ dailyAt: string | null; seconds: number; basis: string }>(`/analyses/${id}/daily`, { ...post({ at }), method: 'PUT' }),
  stations: (id: string) => call<StationsStatus>(`/analyses/${id}/stations`),
  addStation: (id: string, name: string) => call<StationAccess>(`/analyses/${id}/stations`, post({ name })),
  stationKey: (id: string, sid: string) => call<StationAccess>(`/analyses/${id}/stations/${sid}/key`, { method: 'POST' }),
  editStation: (id: string, sid: string, e: { name?: string; use?: boolean }) => call<StationsStatus>(`/analyses/${id}/stations/${sid}`, { ...post(e), method: 'PUT' }),
  stationsLiveEvery: (id: string, liveEveryMin: number) => call<StationsStatus>(`/analyses/${id}/stations`, { ...post({ liveEveryMin }), method: 'PUT' }),
  stationsHourly: (id: string, hourly: boolean) => call<StationsStatus>(`/analyses/${id}/stations`, { ...post({ hourly }), method: 'PUT' }),
  removeStation: (id: string, sid: string) => call<StationsStatus>(`/analyses/${id}/stations/${sid}`, { method: 'DELETE' }),
  publicStations: (id: string) => call<{ source: string; ref: string; name: string; km: number }[]>(`/analyses/${id}/public-stations`),
  addPublicStation: (id: string, p: { source: string; ref: string; name: string }) => call<StationsStatus>(`/analyses/${id}/stations/public`, post(p)),
  now: (id: string) => call<NowStatus>(`/analyses/${id}/now`),
  nowLayerUrl: (id: string, field: Field, v: string) => url(`/analyses/${id}/now/layer/${field}?v=${encodeURIComponent(v)}`),
  publicNear: (lat: number, lon: number) => call<{ source: 'meteoswiss' | 'metar'; ref: string; name: string; km: number; measures: string[] }[]>(`/stations/public/near?lat=${lat}&lon=${lon}`),
  publicHours: (source: string, ref: string, date: string, utcOffset: number) =>
    call<{ hours: { time: string; ta: number | null; rh: number | null; ws: number | null; ghi: number | null }[] }>(`/stations/public/hours?source=${source}&ref=${ref}&date=${date}&utcOffset=${utcOffset}`),
  probeLogger: (q: LoggerIn) => call<LoggerTest>('/stations/logger/test', post(q)),
  weatherForecast: (lat: number, lon: number, date: string) =>
    call<{ source: string; utcOffset: number; hours: { time: string; ta: number; rh: number; ghi: number; ws: number }[] }>(`/weather/forecast?lat=${lat}&lon=${lon}&date=${date}`),
  testLogger: (id: string, q: LoggerIn) => call<LoggerTest>(`/analyses/${id}/stations/logger/test`, post(q)),
  addLogger: (id: string, q: LoggerIn) => call<StationsStatus>(`/analyses/${id}/stations/logger`, post(q)),
  editLogger: (id: string, sid: string, e: { everyS?: number; paused?: boolean; allowMax?: Record<string, boolean>; table?: string }) =>
    call<StationsStatus>(`/analyses/${id}/stations/${sid}/logger`, { ...post(e), method: 'PUT' }),
  pullLogger: (id: string, sid: string) => call<{ stored?: number; records?: number; error?: string }>(`/analyses/${id}/stations/${sid}/logger/pull`, { method: 'POST' }),
  stationEvents: (id: string, sid: string) => call<{ time: string; level: string; text: string }[]>(`/analyses/${id}/stations/${sid}/events`),
  stationSeries: (id: string, sid: string, hours = 24) => call<{ stepS: number | null; rows: { time: string; [k: string]: number | string | null }[] }>(`/analyses/${id}/stations/${sid}/series?hours=${hours}`),
  stationsLog: (id: string, limit = 100) => call<StationLogRow[]>(`/analyses/${id}/stations/log?limit=${limit}`),
  stationsLiveUrl: (id: string) => url(`/analyses/${id}/stations/live`).replace(/^http/, 'ws'),
  exposure: (id: string) => call<{ workers: Record<string, ExposureDetail>; computedAt: string }>(`/analyses/${id}/exposure`),
  acclimatization: (id: string) => call<{ workers: Record<string, AcclimDetail> }>(`/analyses/${id}/acclimatization`),
  tmrtSeries: (id: string) => call<{ time: string; mean: number; max: number }[]>(`/analyses/${id}/tmrt-series`),
  accuracy: () => call<{ id: string; title: string; reference: string; highlights: string[]; rows: { label: string; rmse: number; bias: number; r2: number; n: number }[] }[]>('/validation'),
}

/** Poll a pipeline job until it ends; reports each stage. Rides out an engine restart (the engine resumes the job
 * under the same id), so a short outage shows "Reconnecting…" instead of failing. */
export async function follow(jobId: string, onStage: (j: Job) => void): Promise<Job> {
  let lost = 0
  for (;;) {
    await new Promise((r) => setTimeout(r, 1500))
    let j: Job
    try {
      j = await api.job(jobId)
      lost = 0
    } catch (e) {
      if (++lost > 200) throw new Error(`Lost the engine for 5 minutes (${(e as Error).message}). Is it running?`)
      onStage({ stage: 'reconnecting', detail: '', analysisId: '' })
      continue
    }
    onStage(j)
    if (j.stage === 'done') return j
    if (j.stage === 'error') throw new Error(j.error ?? 'Analysis failed')
  }
}

/** Drone Operations (engine/flight): the drone catalogue, a planned mission with its options and checks, its files. */
export type FlightApp = 'pilot2' | 'dji_fly' | 'mavlink' | 'litchi'
export type FlightFormat = 'dji_pilot2' | 'dji_fly' | 'qgc' | 'litchi' | 'kml' | 'geojson'
export type Objective = 'heat' | 'mapping' | '3d' | 'progress' | 'inspection' | 'repeat'
export interface DroneSpec {
  id: string; name: string; maker: string; max_speed: number; max_wind: number; flight_min: number; temp_min: number; temp_max: number
  rtk: 'built-in' | 'optional' | 'no'; apps: FlightApp[]; max_waypoints: number; water: boolean; notes: string[]; sources: string[]
  formats: FlightFormat[]
  camera: { width_px: number; height_px: number; diag_fov_deg: number | null; sensor_w_mm: number | null; focal_mm: number | null; mechanical: boolean; min_interval_s: number; gsd100: number }
}
export interface CustomDrone {
  name: string; width_px: number; height_px: number; diag_fov_deg?: number | null; sensor_w_mm?: number | null; focal_mm?: number | null
  mechanical: boolean; min_interval_s: number; max_speed: number; max_wind: number; flight_min: number; temp_min: number; temp_max: number; apps: ('mavlink' | 'litchi')[]
}
export type Coded = { code: string; params: Record<string, unknown> }
export type Reason = Coded & { field: string }
export type Check = Coded & { status: 'pass' | 'warn' | 'block' }
export interface MissionPhoto { pass: number; line: number; lon: number; lat: number; rel: number; agl: number; pitch: number; heading: number }
export interface Mission {
  version: number; objective: Objective; drone: string; droneName: string; app: string; name: string; site: string | null
  settings: { gsdCm: number; heightM: number; front: number; side: number; angle: number; speed: number; lineGap: number; photoGap: number; footprint: [number, number]; stopAtPhotos: boolean; obliquePitch?: number | null }
  reasons: Reason[]; warnings: string[]; takeoff: [number, number]; takeoffGround: number | null; terrain: 'model' | 'flat'; tallestM: number | null
  boundary: GeoJSON.Polygon; inspect: GeoJSON.Geometry[]; restricted: GeoJSON.Feature[]
  passes: { name: string; pitch: number; angle: number; lines: [number, number][][] }[]
  photos: MissionPhoto[]; sorties: { index: number; first: number; last: number; photos: number; seconds: number; distance: number }[]
  coverage: { minViews: number; coveredPct: number | null; medianViews?: number; gaps: GeoJSON.Geometry | null }
  stats: { areaM2: number; photos: number; minutes: number; distanceM: number; batteries: number; gsdCm: number; nadirPhotos?: number; obliquePhotos?: number }
  formats: FlightFormat[]
}
export interface MissionOption { option: 'faster' | 'recommended' | 'finer'; settings: Mission['settings']; stats: Mission['stats']; coveredPct: number | null; warnings: string[] }
export interface PlanIn {
  boundary: GeoJSON.Feature; objective: Exclude<Objective, 'repeat'>; drone: string; custom?: CustomDrone | null; app?: string | null
  gsdCm?: number | null; front?: number | null; side?: number | null; angle?: number | null; legalMax?: number
  oblique?: 'auto' | 'on' | 'off'; pitch?: number | null
  takeoff?: [number, number] | null; inspect?: GeoJSON.Feature[]; restricted?: GeoJSON.Feature[]; date?: string | null; start?: string | null
  permit?: string | null; name?: string | null; site?: string | null
}
export interface MissionRecord {
  id: string; site: string | null; name: string; objective: Objective; drone: string; droneName: string
  status: 'draft' | 'approved'; verdict: 'pass' | 'warn' | 'block'; createdBy: { id: string; name: string }; createdAt: string
  approvedBy?: { id: string; name: string } | null; approvedAt?: string | null; permit?: string | null; repeatOf?: string | null
  flights: { upload: string; analysis?: string; photos?: number; at: string }[]; stats: Mission['stats']; date: string | null
}
export interface QPhoto {
  name: string; size?: [number, number]; sharpness?: number; over?: number; under?: number; brightness?: number
  gps?: [number, number] | null; relAlt?: number | null; pitch?: number | null; yaw?: number | null; time?: string | null
  camera?: string | null; error?: string; flags: ('blurred' | 'overexposed' | 'underexposed' | 'no_gps' | 'unreadable')[]
}
export interface Quality {
  summary: { photos: number; leftOut: number; withGps: number; blurred: number; exposure: number; unreadable: number; medianSharpness: number
    nearSite?: number; planned?: number; missing?: number }
  photos: QPhoto[]; leftOut: string[]; missing: { n: number; lon: number; lat: number; pitch: number }[]
  coverage: Mission['coverage'] | null
}
export interface PlanOut {
  record?: MissionRecord; request?: PlanIn
  mission: Mission; options: MissionOption[]; checks: Check[]; verdict: 'pass' | 'warn' | 'block'
  weather: { source: string; hours: { time: string; ta: number; rain: number; ws10: number; ws80: number; ws120: number; gust: number }[] } | null
  weatherError: string | null
}
export interface LinkStatus {
  connected: boolean; kind: 'sitl' | 'mavlink' | null; address?: string; by?: { id: string; name: string }
  mission?: { id: string; sortie: number; count: number } | null; lastSeenS?: number | null
  armed?: boolean; mode?: string; autopilot?: string; lat?: number; lon?: number; alt?: number; heading?: number | null
  battery?: number | null; voltage?: number; gpsFix?: number; satellites?: number; speed?: number; missionItem?: number
  texts?: { at: number; text: string; severity: number }[]
  /** The flight record the link is writing (engine/flight/link.py), and live events from it. */
  flight?: { id: string; mission: string; sortie: number } | null; reached?: number; triggers?: number
}
/** Independent check of one flight against its approved mission (engine/flight/validate.py). */
export interface FlightCheckItem { id: string; name: string; status: 'PASS' | 'FAIL' | 'UNVERIFIED'; value: string | number | null; criterion: string | null; cause: string | null; acceptance: boolean }
export interface DevStats { n: number; mean: number; median: number; max: number }
export interface FlightResult {
  overall: 'PASS' | 'FAIL'; simulated?: boolean; checkedAt?: number
  counts: { checks: number; passed: number; failed: number; unverified: number; plannedWaypoints: number; reachedWaypoints: number
    plannedTriggers: number; executedTriggers: number | null; matchedTriggers: number; extraTriggers: number }
  deviation: { waypoints: DevStats | null; triggers: DevStats | null }
  checks: FlightCheckItem[]
  waypoints: { i: number; seq: number; lat: number; lon: number; reached: boolean; execLat?: number; execLon?: number; devM?: number }[]
  triggers: { i: number; lat: number; lon: number; matched: boolean; trigger?: number; execLat?: number; execLon?: number; devM?: number }[]
  extraTriggers: { trigger: number; lat: number; lon: number; nearest: number | null; devM: number | null }[]
  track: [number, number, number][]
}
/** Ground-target GSD check (engine/flight/gsdcheck.py): a known checkerboard measured in a photo vs the planned GSD. */
export interface GsdResult {
  id: string; status: 'PASS' | 'FAIL' | 'INCONCLUSIVE'; reasons: string[]; warnings: string[]; limitPct: number; uncertaintyPct?: number
  plannedGsdCm: number; achievedGsdCm?: number; errorPct?: number; detection?: 'automatic' | 'manual'; photoName?: string; at?: number
  inputs: { target: { widthM: number; heightM: number; squares: [number, number] }; planned: { gsdCm: number; heightM: number }
    camera: { widthPx: number; heightPx: number; sensorWidthMm?: number; focalMm?: number; diagFovDeg?: number }
    image: { widthPx: number; heightPx: number }; photoMeta: { relAlt?: number | null; pitch?: number | null }; targetElevationM: number | null }
  measured?: { widthPx: number; heightPx: number; gsdAxis1Cm: number; gsdAxis2Cm: number; anisotropyPct: number; tiltDeg: number
    distanceImpliedM: number; radial: number; edgeRmsPx: number; edgesPx: Record<'top' | 'bottom' | 'left' | 'right', number> }
  expectedAtPhotoHeight?: { heightAboveTargetM: number; gsdCm: number } | null; approxWidthPx?: number
}
export interface GsdSummary { id: string; status: GsdResult['status']; plannedGsdCm: number; achievedGsdCm: number | null; errorPct: number | null; reasons: string[]; photo: string | null; at: number }
export interface FlightRun {
  id: string; sortie: number; kind: 'sitl' | 'mavlink'; uploadedAt: number; items: number; readback: boolean
  state: 'uploaded' | 'executing' | 'validated' | 'failed'; completed: 'PASS' | 'FAIL' | 'UNVERIFIED' | null
  check: Pick<FlightResult, 'overall' | 'counts' | 'deviation' | 'checkedAt'> | null
}
export interface DjiDevice { sn: string; kind: 'gateway' | 'drone'; model: string | null; gateway: string | null; online: boolean; lastSeenS: number | null
  telemetry: { latitude?: number; longitude?: number; elevation?: number; horizontal_speed?: number; attitude_head?: number; mode?: string; battery?: number; satellites?: number; rtk?: boolean } }
export interface DjiStatus {
  setup: { missing: string[]; appId: string | null; publicUrl: string | null; pilotUrl: string | null; mqtt: string | null; storage: string | null; workspace: string | null }
  messageServer: { connected: boolean; error: string | null }; devices: DjiDevice[]
  photoSets: { upload: string; drone: string; day: string; count: number; failed: number; last?: string }[]
}
export const flight = {
  drones: () => call<{ drones: DroneSpec[]; objectives: { id: Objective; passes: string[] }[]; link: { connected: boolean; reason: string } }>('/flight/drones'),
  plan: (site: string | null, q: PlanIn) => call<PlanOut>(site ? `/analyses/${site}/flight/plan` : '/flight/plan', post(q)),
  save: (q: PlanIn) => call<PlanOut & { record: MissionRecord }>('/flight/missions', post(q)),
  missions: (site: string | null) => call<MissionRecord[]>(`/flight/missions${site ? `?site=${encodeURIComponent(site)}` : ''}`),
  mission: (id: string) => call<PlanOut & { record: MissionRecord; request: PlanIn }>(`/flight/missions/${id}`),
  approve: (id: string, confirm: boolean, permit: string | null) =>
    call<{ record: MissionRecord; checks: Check[]; verdict: PlanOut['verdict'] }>(`/flight/missions/${id}/approve`, post({ confirm, permit })),
  repeat: (id: string, date: string | null, start: string | null) => call<PlanOut & { record: MissionRecord; request: PlanIn }>(`/flight/missions/${id}/repeat`, post({ date, start })),
  quality: (upload: string, mission: string | null, boundary: GeoJSON.Feature | null) => call<Quality>(`/photo-uploads/${upload}/quality`, post({ mission, boundary })),
  leaveOut: (upload: string, names: string[], back = false) => call<{ ok: boolean }>(`/photo-uploads/${upload}/leave-out`, post({ names, back })),
  built: (id: string, upload: string, analysis: string) => call<MissionRecord>(`/flight/missions/${id}/built`, post({ upload, analysis })),
  link: () => call<LinkStatus>('/flight/link'),
  dji: () => call<DjiStatus>('/flight/dji/status'),
  connect: (kind: 'sitl' | 'mavlink', address: string | null, site: string | null = null) => call<LinkStatus>('/flight/link/connect', post({ kind, address, site })),
  disconnect: () => call<LinkStatus>('/flight/link/disconnect', { method: 'POST' }),
  send: (mission: string, sortie: number) => call<LinkStatus>('/flight/link/mission', post({ mission, sortie })),
  command: (what: 'start' | 'pause' | 'resume' | 'rth' | 'land', confirm = false) => call<LinkStatus>('/flight/link/command', post({ do: what, confirm })),
  flights: (mission: string) => call<FlightRun[]>(`/flight/missions/${mission}/flights`),
  gsdChecks: (mission: string) => call<GsdSummary[]>(`/flight/missions/${mission}/gsd-checks`),
  gsdCheck: (mission: string, form: FormData) => call<GsdResult>(`/flight/missions/${mission}/gsd-checks`, { method: 'POST', body: form }),
  gsdResult: (mission: string, cid: string) => call<GsdResult>(`/flight/missions/${mission}/gsd-checks/${cid}`),
  gsdImage: (mission: string, cid: string, kind: 'overview' | 'zoom') => `${BASE}/flight/missions/${mission}/gsd-checks/${cid}/image/${kind}`,
  checkFlight: (mission: string, fid: string) => call<FlightRun & { result: FlightResult }>(`/flight/missions/${mission}/flights/${fid}/validate`, { method: 'POST' }),
  flightResult: (mission: string, fid: string) => call<FlightRun & { result: FlightResult | null }>(`/flight/missions/${mission}/flights/${fid}`),
  /** The mission file(s) for one app: one file, or a zip with one file per battery. Flight files need an approved
   * mission (by its id); the area and lines (KML, GeoJSON) also come from a mission not saved yet. */
  download: async (fmt: FlightFormat, mission: Mission | string, custom?: CustomDrone | null) => {
    const r = typeof mission === 'string'
      ? await fetch(BASE + `/flight/missions/${mission}/export/${fmt}`, { credentials: 'include' })
      : await fetch(BASE + `/flight/export/${fmt}`, { ...post({ mission, custom: custom ?? null }), credentials: 'include' })
    if (!r.ok) {
      let msg = `${r.status} ${r.statusText}`
      try { const d = (await r.json()).detail; if (typeof d === 'string') msg = d } catch { /* keep status text */ }
      throw new EngineError(msg, r.status)
    }
    const name = /filename="([^"]+)"/.exec(r.headers.get('content-disposition') ?? '')?.[1] ?? `mission.${fmt}`
    return { name, blob: await r.blob() }
  },
}

/** Digital Twin validation, Section B (engine/twinval). Each run says whether its evidence is synthetic or real-world. */
export type TvTest = 'b1' | 'b2' | 'b3' | 'b4'
export type TvVerdict = 'PASS' | 'FAIL' | 'INCONCLUSIVE'
export interface TvRule { rule: string; text: string; status: TvVerdict; why: string; numbers: Record<string, number | null> }
export interface TvBrief { id: string; test: string; at: string; verdict: TvVerdict; validationType: 'synthetic' | 'real-world'; label: string; dataset: Record<string, unknown> }
export interface TvRun {
  test: string; at: string; dataset: Record<string, unknown>; validationType: 'synthetic' | 'real-world'; label: string
  software: { twinvalSha256: string }; config: Record<string, number | boolean | null>; rules: TvRule[]; verdict: TvVerdict
  metrics: Record<string, any>; measurements: Record<string, any>[]; warnings: string[]; errors: string[]  // eslint-disable-line @typescript-eslint/no-explicit-any
}
export interface TvFile { name: string; bytes: number }
export interface TvSynCase { test: string; case: string; kind: string; expected: string; got: string; match: boolean }
export interface TvOverview {
  testSite?: boolean   // a test site: every run on it is labelled synthetic
  tests: { id: TvTest; rules: Record<string, string>; config: Record<string, number | boolean | null>; runs: TvBrief[] }[]
  approved: { date: string; by: string; pending: Record<string, string> }
  synthetic: { label: string; totals: Record<string, { cases: number; matching: number }>; software: { twinvalSha256: string }; cases: TvSynCase[] } | null
  siteFiles: Record<string, boolean>; cameras: { id: string; method: string; validatable: boolean }[]
  b4: { prepared: boolean; points?: number; annotators?: { name: string; labelled: number; submitted: boolean; simulated: boolean }[]; resolved?: number; tool?: string }
  software: string
}
export interface TvDetail { run: TvRun; files: TvFile[]; truth?: Record<string, any> | null; generation?: Record<string, any> | null }  // eslint-disable-line @typescript-eslint/no-explicit-any
export const twinApi = {
  overview: (aid: string) => call<TvOverview>(`/analyses/${aid}/twin-validation`),
  run: (aid: string, test: TvTest, rid: string) => call<TvDetail>(`/analyses/${aid}/twin-validation/runs/${test}/${rid}`),
  synthetic: (aid: string, test: TvTest, name: string) => call<TvDetail>(`/analyses/${aid}/twin-validation/synthetic/${test}/${name}`),
  fileUrl: (aid: string, test: TvTest, src: { kind: 'real' | 'syn'; id: string }, name: string) =>
    url(`/analyses/${aid}/twin-validation/${src.kind === 'real' ? 'runs' : 'synthetic'}/${test}/${encodeURIComponent(src.id)}/file/${encodeURIComponent(name)}`),
  start: (aid: string, test: TvTest, form?: FormData) =>
    call<TvBrief>(`/analyses/${aid}/twin-validation/${test}`, { method: 'POST', body: form ?? new FormData() }),
}

/** Automatic quality check of a site's digital twin (engine/twinval/quality.py): what users see. */
export interface TwinQualityItem { area: string; state: 'ok' | 'action' | 'unverified'; critical: boolean; code?: string; params?: Record<string, string>; text?: string; where?: { dir: string; lat: number; lon: number } }
export interface TwinQuality { status: 'READY' | 'ACTION_REQUIRED' | 'UNABLE_TO_VERIFY'; blocking: boolean; items: TwinQualityItem[]; checkedAt: string }
export const twinQuality = (aid: string) => call<TwinQuality>(`/analyses/${aid}/twin-quality`)

/** Company settings (Settings page; engine heatsim/settings_api.py). */
export interface Contact { name: string; role: string; phone: string; email: string; what: 'emergency' | 'all' }
export interface CompanySettings {
  company: { name: string; country: string }; display: { language: 'en' | 'ar' | 'fr' | 'es'; theme: 'dark' | 'light' }
  notifications: { contacts: Contact[] }
  retention: { readingsDays: number | null; healthDays: number | null; by: string | null; at: string | null; lastRun: string | null; removed: { readings: number; healthValues: number; days: number } | null }
  licence: { plan: string | null; users: number; sites: number; workers: number }; canEdit: boolean; canRetention: boolean
}
export interface PrivacyView {
  sites: { site: string; name: string; workers: { id: string; name: string; consent: boolean; since: string | null }[]; healthViews: { at: string; by: string; worker: string | null; what: string | null }[] }[]
}
export const settingsApi = {
  get: () => call<CompanySettings>('/settings'),
  save: (b: Pick<CompanySettings, 'company' | 'display' | 'notifications'>) => call<CompanySettings>('/settings', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) }),
  retention: (readingsDays: number, healthDays: number) => call<CompanySettings>('/settings/retention', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ readingsDays, healthDays }) }),
  privacy: () => call<PrivacyView>('/settings/privacy'),
}
