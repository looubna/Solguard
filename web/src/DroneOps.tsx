import { useCallback, useEffect, useState, type ReactNode } from 'react'
import {
  Battery, Box, Building2, Camera, Check as CheckIcon, ChevronDown, CircleAlert, CircleCheck, CircleX, CloudSun, Download, Eye,
  FileUp, Layers, Lock, MapPin, Plane, Route, Ruler, ShieldAlert, ShieldCheck, Target, Timer, Upload, Wind,
X, CheckCircle2 } from 'lucide-react'
import { api, flight, type Analysis, type Check, type CustomDrone, type DroneSpec, type FlightFormat, type Mission, type DjiStatus, type FlightResult, type LinkStatus, type MissionRecord, type Objective, type PlanOut, type Quality, type Reason, type AnalysisItem } from './api'
import { Handoff, PhotoQuality, readiness, type Upload as PhotoUpload } from './DronePhotos'
import { useInterval, useStoredState } from './hooks'
import { ConnectPanel, FlightCheck, FlightControl } from './DroneLink'
import { GsdCheck } from './GsdCheck'
import { useT } from './lang'
import { BLUE, Card, GREEN, Info, ORANGE, Pill, RED, Skeleton, card } from './kit'
import { MissionMap, SORTIE, type DrawMode, type MapLayers } from './MissionMap'

type T = (s: string, p?: Record<string, string | number>) => string
const STEPS = ['site', 'drone', 'survey', 'planner', 'preview', 'checks', 'flight', 'quality', 'handoff'] as const
type Step = typeof STEPS[number]
const LATER: Step[] = []
const anyId = (x: unknown): x is string => typeof x === 'string'
const tomorrow = () => { const d = new Date(Date.now() + 864e5); return d.toLocaleDateString('en-CA') }
const STATUS_C = { pass: GREEN, warn: ORANGE, block: RED }
const blankCustom: CustomDrone = { name: '', width_px: 0, height_px: 0, diag_fov_deg: null, sensor_w_mm: null, focal_mm: null, mechanical: false,
  min_interval_s: 2, max_speed: 10, max_wind: 10, flight_min: 25, temp_min: 0, temp_max: 40, apps: ['mavlink', 'litchi'] }

function stepName(s: Step, t: T) {
  return { site: t('Site'), drone: t('Drone'), survey: t('Survey'), planner: t('Mission planner'), preview: t('Mission preview'), checks: t('Checks'),
    flight: t('Flight & files'), quality: t('Photo quality'), handoff: t('Digital Twin hand-off') }[s]
}
function objName(o: Objective, t: T) {
  return { heat: t('Heat Exposure Survey'), mapping: t('Site mapping'), '3d': t('High-detail 3D reconstruction'), progress: t('Construction progress'),
    inspection: t('Structural inspection'), repeat: t('Repeat survey (change detection)') }[o]
}
export function formatName(f: FlightFormat, t: T) {
  return { dji_pilot2: t('DJI Pilot 2 mission (KMZ)'), dji_fly: t('DJI Fly mission (KMZ)'), qgc: t('QGroundControl plan'), litchi: t('Litchi mission (CSV)'),
    kml: t('Area and flight lines (KML)'), geojson: t('GIS file (GeoJSON)') }[f]
}
function formatHow(f: FlightFormat, t: T): string[] {
  return {
    dji_pilot2: [t('Copy the file to the remote controller (USB or SD card).'), t('DJI Pilot 2 → Flight Route → Import Route → choose the file.'),
      t('Open the route, check it on the map, then fly. One file per battery.')],
    dji_fly: [t('In DJI Fly, make any waypoint flight once and save it.'), t('Connect the controller to a computer and open Android/data/dji.go.v5/files/waypoint.'),
      t('Replace the .kmz in that flight\'s folder with this file, keeping the old file name.'), t('Restart DJI Fly, open the flight and check it before flying.'),
      t('This is not a DJI feature: a DJI Fly update can stop it working.')],
    qgc: [t('QGroundControl → Plan → Open → choose the file.'), t('Check the route, then upload it to the drone.')],
    litchi: [t('Litchi Mission Hub → Missions → Import → choose the CSV.'), t('Litchi missions have at most 99 waypoints: one file per part.')],
    kml: [t('For apps that build their own route from an area (for example DJI Pilot 2 mapping): import the KML and use the site boundary.')],
    geojson: [t('For QGIS or other map software: site, lines and photo positions.')],
  }[f]
}

/** cm per pixel at 100 m for a camera (the same formula as the engine's Camera.gsd) */
function gsd100Of(c: { width_px: number; height_px: number; diag_fov_deg?: number | null; sensor_w_mm?: number | null; focal_mm?: number | null }): number | null {
  if (!c.width_px) return null
  const tw = c.sensor_w_mm && c.focal_mm ? c.sensor_w_mm / (2 * c.focal_mm)
    : c.diag_fov_deg ? Math.tan(c.diag_fov_deg * Math.PI / 360) * c.width_px / Math.hypot(c.width_px, c.height_px) : null
  return tw ? 2 * 100 * tw / c.width_px * 100 : null
}
const HEAT_DEFAULT = { gsdCm: 2.0, front: 0.80, side: 0.70, tilt: 30 }   // engine planner.OBJECTIVES['heat'], OBLIQUE_PITCH -60

function reasonText(r: Reason, t: T): string {
  const p = r.params as Record<string, number>
  switch (r.code) {
    case 'gsd.mapping': case 'gsd.progress': return t('{cm} cm per pixel: enough for the heat map and the surface model (WebODM mapping guidance).', p)
    case 'gsd.3d': return t('{cm} cm per pixel: finer detail for edges and walls in the 3D model.', p)
    case 'gsd.inspection': return t('{cm} cm per pixel: close enough to see cracks and fixings.', p)
    case 'gsd.heat': return t('{cm} cm per pixel: fine enough for the 3D model, building edges and surface types used by the shadow and radiation model.', p)
    case 'overlap.heat': return t('{front} % front, {side} % side: every point seen in several photos, so heights and walls reconstruct cleanly (WebODM: 75–85 % for buildings).', p)
    case 'pattern.heat_vertical': return t('Tilted cross pass added: the site model has objects up to {tallest} m (over {limit} m), and their walls cast shade and radiate heat.', p)
    case 'pattern.heat_unknown_heights': return t('Tilted cross pass added: there is no 3D model of this area yet, so the heights of walls and structures are unknown.', p)
    case 'pattern.heat_flat': return t('Straight-down photos only: nothing in the site model is taller than {limit} m, so a tilted pass would add photos without new walls.', p)
    case 'pattern.heat_operator_on': return t('Tilted cross pass added, as you chose.', p)
    case 'pattern.heat_operator_off': return t('Straight-down photos only, as you chose.', p)
    case 'gsd.operator': return t('{cm} cm per pixel, set by you.', p)
    case 'height.from_gsd': return t('{m} m gives {cm} cm per pixel with this camera.', p)
    case 'height.raised_for_clearance': return t('Raised to {m} m: the tallest object in the site model is {tallest} m, plus {margin} m of clearance.', p)
    case 'height.minimum': return t('Raised to {m} m, the lowest height planned without a 3D model.', p)
    case 'height.capped_legal': return t('Kept at {m} m, the legal maximum you set ({max} m).', p)
    case 'overlap.mapping': case 'overlap.progress': return t('{front} % front, {side} % side: WebODM asks for at least 75 % / 60 % for mapping.', p)
    case 'overlap.3d': return t('{front} % front, {side} % side: more overlap for a clean 3D model (WebODM: up to 85 % for buildings).', p)
    case 'overlap.inspection': return t('{front} % front, {side} % side: every detail seen from several photos.', p)
    case 'overlap.operator': return t('{front} % front, {side} % side, set by you.', p)
    case 'angle.long_side': return t('Lines run along the long side of the site ({deg}°): fewer turns, shorter flight.', p)
    case 'angle.operator': return t('Lines at {deg}°, set by you.', p)
    case 'speed.stop_each_photo': return t('The drone stops at each photo (DJI Fly runs one action per waypoint), {ms} m/s in between.', p)
    case 'speed.drone_max': return t('{ms} m/s, this drone\'s normal top speed.', p)
    case 'speed.photo_interval': return t('{ms} m/s: the camera needs {interval} s between photos taken {gap} m apart.', p)
    case 'speed.smear': return t('{ms} m/s: faster would smear photos by more than half a pixel.', p)
    case 'speed.rolling_shutter': return t('{ms} m/s at most: this camera has no mechanical shutter, so moving photos bend.', p)
    case 'pattern.grid': return t('Straight-down photos on back-and-forth lines. No orbits or 360° photos: not needed for this objective.')
    case 'pattern.3d': return t('Straight-down grid plus one cross grid with the camera tilted 30°, so walls are seen (ODM guidance).', p)
    case 'pattern.inspection': return t('Two crossing passes with the camera tilted 30°, only over the areas you marked.', p)
    case 'battery.usable': return r.params.wind != null
      ? t('{minutes} min planned per battery: 70 % of the rated {rated} min, less for {wind} m/s wind.', p)
      : t('{minutes} min planned per battery: 70 % of the rated {rated} min, with a margin for unknown wind.', p)
    case 'battery.split': return t('Cut into {n} files, one per battery (and per camera angle).', p)
    default: return r.code
  }
}

function warningText(w: string, t: T): string {
  return {
    'terrain.flat': t('No 3D model of this area: heights assume flat ground and the tallest object is unknown. Check obstacles on site.'),
    'height.clearance_over_legal': t('The tallest object needs more height than the legal limit allows: the mission cannot clear it.'),
    'facades.not_captured': t('The site has tall objects but no tilted photos: walls will be poorly reconstructed. Set the tilted pass to Automatic or Always.'),
    'dji_fly.unofficial': t('DJI Fly does not import missions officially: the file replaces one DJI Fly made (see the steps with the file).'),
    'dji_fly.untested_model': t('This file method is reported working on the Mini 4 Pro; not yet confirmed on this drone. Test it on a small area first.'),
    'battery.flight_time_without_payload': t('DJI publishes this flight time without the camera: real flights are shorter. Check against your own battery logs.'),
    'drone.custom_limits': t('Limits you typed in (or cautious defaults) are used for this drone.'),
    'obstacles.moving': t('Cranes, booms and other moving tall objects are not in the 3D model: check them on site before flying.'),
  }[w] ?? w
}

function checkText(c: Check, t: T): { title: string; detail: string; fix?: string } {
  const p = Object.fromEntries(Object.entries(c.params).map(([k, v]) => [k, Array.isArray(v) ? v.join(', ') : (v as string | number)]))
  switch (c.code) {
    case 'boundary': return c.status === 'pass'
      ? { title: t('Flight area'), detail: t('Every photo position is within {margin} m of the site.', p) }
      : { title: t('Flight area'), detail: t('{outside} photo positions are far outside the site.', p), fix: t('Redraw the site or plan again.') }
    case 'height.legal': return c.status === 'pass'
      ? { title: t('Legal height'), detail: t('Highest point {m} m above ground; limit {max} m.', p) }
      : { title: t('Legal height'), detail: t('{m} m is above your limit of {max} m.', p), fix: t('Choose coarser photos or ask for a higher limit.') }
    case 'clearance': return c.status === 'pass'
      ? { title: t('Clearance'), detail: t('Flying at {m} m; the tallest object in the 3D model is {tallest} m (needs {need} m).', p) }
      : { title: t('Clearance'), detail: t('Flying at {m} m but {need} m is needed above the {tallest} m object.', p), fix: t('Raise the legal limit with a permit, or fly the low part separately.') }
    case 'clearance.no_model': return { title: t('Clearance'), detail: t('No 3D model of this area: the tallest object is unknown.'), fix: t('Walk the site and note cranes, masts and buildings first.') }
    case 'obstacles.moving': return { title: t('Moving obstacles'), detail: t('Cranes and booms move and are not in the 3D model.'), fix: t('Agree the flight time with the crane operators.') }
    case 'camera.known': return { title: t('Camera'), detail: t('{name}: specifications from the manufacturer.', p) }
    case 'camera.typed_in': return { title: t('Camera'), detail: t('Typed in by hand.'), fix: t('Check the values against the drone\'s specification sheet.') }
    case 'app.unsupported': return { title: t('Flight app'), detail: t('This drone cannot fly this kind of file.'), fix: t('Choose another flight app in Advanced settings.') }
    case 'app.files_only': return { title: t('Flight app'), detail: t('No ready-to-fly file for this drone yet: you get the area and lines (KML) to plan in its own app.') }
    case 'app.dji_fly_unofficial': return { title: t('Flight app'), detail: t('DJI Fly flies the file only by replacing a mission it made itself.'), fix: t('Follow the steps with the file; test on a small area first.') }
    case 'battery': return {
      title: t('Batteries'),
      detail: p.usable != null
        ? t('{batteries} battery/batteries; longest flight {longest} min of {usable} min usable per battery; {total} min in the air in total.', p)
        : t('{batteries} battery/batteries; longest flight {longest} min; {total} min in the air in total.', p),
      fix: c.status === 'pass' ? undefined : c.status === 'block'
        ? t('A battery leg is longer than one battery allows (wind lengthens the flight): plan again for this time, or fly when it is calmer.')
        : t('Close to the battery limit: fly early and watch the charge.') }
    case 'wind': return {
      title: t('Wind'), detail: t('Up to {wind} m/s at flight height, gusts {gust} m/s; this drone handles {max} m/s.', p),
      fix: c.status === 'pass' ? undefined : c.status === 'block' ? t('Too windy: choose another time or day.') : t('Close to the limit: fly early, watch the battery.') }
    case 'rain': return c.status === 'pass' ? { title: t('Rain'), detail: t('No rain forecast during the flight.') }
      : { title: t('Rain'), detail: t('{mm} mm of rain forecast.', p), fix: c.status === 'block' ? t('This drone is not rated for rain: choose a dry time.') : t('Rated for rain, but wet lenses blur photos.') }
    case 'temperature': return {
      title: t('Temperature'), detail: t('{cold} to {hot} °C during the flight; batteries work from {min} to {max} °C.', p),
      fix: c.status === 'pass' ? undefined : c.status === 'block' ? t('Outside the battery range: fly in the early morning.') : t('Close to the battery limit: keep batteries in the shade, fly early.') }
    case 'sun': return c.status === 'pass' ? { title: t('Sunlight'), detail: t('Sun {deg}° above the horizon: good light.', p) }
      : { title: t('Sunlight'), detail: t('Sun only {deg}° high: long shadows and darker photos.', p), fix: t('Fly when the sun is higher.') }
    case 'weather.none': return { title: t('Weather'), detail: t('No forecast for the flight time.'), fix: t('Pick the flight day and start time, then plan again.') }
    case 'weather.unavailable': return { title: t('Weather'), detail: t('The weather service (Open-Meteo) did not answer, so wind, rain and heat are not checked.'), fix: t('Plan again in a minute.') }
    case 'restricted': return c.status === 'pass' ? { title: t('No-fly areas'), detail: t('The flight stays out of the no-fly areas you marked.') }
      : { title: t('No-fly areas'), detail: t('The flight crosses: {zones}.', p), fix: t('Shrink the site, move the no-fly area, or split the flight.') }
    case 'restricted.none_marked': return { title: t('No-fly areas'), detail: t('None marked.'), fix: t('Mark neighbours, roads, crane swing areas and anything you must not fly over.') }
    case 'airspace.permit': return { title: t('Airspace permission'), detail: t('Permit {ref} recorded by you. SOLGUARD does not check it with the authority.', p) }
    case 'airspace.no_permit': return { title: t('Airspace permission'), detail: t('SOLGUARD has no official airspace map: it cannot tell whether you may fly here.'), fix: t('Get the permit from the aviation authority (e.g. GCAA, DCAA) and enter its number below.') }
    default: return { title: c.code, detail: '' }
  }
}

function centre(f: GeoJSON.Feature | null): [number, number] | null {
  const g = f?.geometry
  if (!g || g.type !== 'Polygon') return null
  const r = g.coordinates[0].slice(0, -1)
  return [r.reduce((a, p) => a + p[0], 0) / r.length, r.reduce((a, p) => a + p[1], 0) / r.length]
}

/** Find the construction site: an address or place name (OpenStreetMap search) or coordinates "lat, lon". */
function PlaceSearch({ onPick }: { onPick: (lat: number, lon: number) => void }) {
  const { t, lang } = useT()
  const [q, setQ] = useState('')
  const [hits, setHits] = useState<{ name: string; lat: number; lon: number }[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const go = async () => {
    const s = q.trim()
    if (!s) return
    setErr(''); setHits(null)
    const m = /^\s*(-?\d+(?:\.\d+)?)\s*[,; ]\s*(-?\d+(?:\.\d+)?)\s*$/.exec(s)
    if (m && Math.abs(+m[1]) <= 90 && Math.abs(+m[2]) <= 180) return onPick(+m[1], +m[2])
    setBusy(true)
    try {
      const r = await fetch(`https://nominatim.openstreetmap.org/search?format=jsonv2&limit=5&accept-language=${lang}&q=${encodeURIComponent(s)}`)
      const j = (await r.json()) as { display_name: string; lat: string; lon: string }[]
      const list = j.map((x) => ({ name: x.display_name, lat: +x.lat, lon: +x.lon }))
      if (!list.length) setErr(t('No place found: try another name, or type coordinates (latitude, longitude).'))
      else if (list.length === 1) onPick(list[0].lat, list[0].lon)
      else setHits(list)
    } catch { setErr(t('The place search is not reachable: type coordinates (latitude, longitude) instead.')) } finally { setBusy(false) }
  }
  return (
    <div className="grid gap-1">
      <span className="text-mute">{t('Where is the construction site?')}</span>
      <div className="flex gap-1.5">
        <input className="min-w-0 flex-1" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && go()}
          placeholder={t('Address, place name or latitude, longitude')} aria-label={t('Where is the construction site?')} />
        <button onClick={go} disabled={busy || !q.trim()}>{busy ? t('Searching…') : t('Find')}</button>
      </div>
      {hits && <ul className="m-0 grid list-none gap-0.5 p-0">{hits.map((h) => (
        <li key={`${h.lat},${h.lon}`}><button className="w-full truncate border-0 bg-transparent p-0 text-start text-meta text-sky" title={h.name}
          onClick={() => (setHits(null), onPick(h.lat, h.lon))}>{h.name}</button></li>))}</ul>}
      {err && <small className="text-bad">{err}</small>}
    </div>
  )
}

/** A boundary from a file: GeoJSON (first polygon) or KML (first <coordinates> ring). */
async function readBoundary(file: File): Promise<GeoJSON.Feature> {
  const text = await file.text()
  if (/\.kml$/i.test(file.name) || text.trimStart().startsWith('<')) {
    const doc = new DOMParser().parseFromString(text, 'application/xml')
    const c = [...doc.getElementsByTagName('coordinates')].find((e) => e.closest('Polygon'))?.textContent ?? ''
    const ring = c.trim().split(/\s+/).map((s) => s.split(',').slice(0, 2).map(Number)).filter((p) => p.length === 2 && p.every(Number.isFinite))
    if (ring.length < 4) throw new Error('no polygon')
    return { type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [ring] } }
  }
  const js = JSON.parse(text)
  const feats: GeoJSON.Feature[] = js.type === 'FeatureCollection' ? js.features : js.type === 'Feature' ? [js] : [{ type: 'Feature', properties: {}, geometry: js }]
  const f = feats.find((x) => x.geometry?.type === 'Polygon' || x.geometry?.type === 'MultiPolygon')
  if (!f) throw new Error('no polygon')
  const geometry = f.geometry.type === 'MultiPolygon' ? { type: 'Polygon' as const, coordinates: (f.geometry as GeoJSON.MultiPolygon).coordinates[0] } : f.geometry
  return { type: 'Feature', properties: {}, geometry }
}

/** Drone Operations (Site & Drone page): choose the drone and the objective, mark the site, let SOLGUARD plan the
 * mission (rules and geometry, engine/flight), look at it on the map, check it and download the file for the flight
 * app. SOLGUARD never flies the drone itself and never pretends a drone is connected. */
export function DroneOps({ site, canManage, onStarted, onOpen, onOpenWeather, initialArea, building }: {
  site: Analysis | null; canManage: boolean; onStarted: () => void; onOpen: (id: string) => void; onOpenWeather: (id: string) => void
  building?: AnalysisItem | null   // a digital twin being built right now (its photos are already with WebODM)
  initialArea?: GeoJSON.Feature | null   // an area handed over by another page (e.g. the site widened for shadows)
}) {
  const { t, lang } = useT()
  const [step, setStep] = useState<Step>('site')
  const [fit, setFit] = useState<{ b: [number, number, number, number]; n: number } | null>(null)
  const [ownPhotos, setOwnPhotos] = useState(false)   // "I already have photos": the planning and flight steps are skipped
  const [built, setBuilt] = useState<Awaited<ReturnType<typeof api.building>> | null>(null)   // the build in progress: its area and photos
  const buildId = building?.id ?? site?.id ?? null   // the twin being built, or the site it built
  const builtDone = !building && !!site
  useEffect(() => {
    setBuilt(null)
    if (!buildId) return
    api.building(buildId).then(setBuilt, () => !building ? setBuilt(null) :   // older engine: the WebODM task of the same name has the photo positions
      api.webodmTasks().then((ts) => {
        const tk = ts.find((x) => x.name.startsWith(`${building.name} · `) && !x.done)
        setBuilt(tk?.points?.length ? { name: building.name, boundary: null, points: tk.points } : null)
      }, () => setBuilt(null)))
  }, [buildId])   // eslint-disable-line react-hooks/exhaustive-deps
  const [siteName, setSiteName] = useStoredState<string>('flight-site-name', '', anyId)   // the construction site being set up
  const [cat, setCat] = useState<DroneSpec[] | null>(null)
  const [catErr, setCatErr] = useState('')
  const [droneId, setDroneId] = useStoredState<string>('flight-drone', '', anyId)
  const [custom, setCustom] = useState<CustomDrone>(blankCustom)
  const [fovBy, setFovBy] = useState<'fov' | 'sensor'>('fov')
  // one mission for every site: what a good 3D model and 3D heat map need (straight-down lines + one tilted cross pass, 2 cm)
  const objective: Exclude<Objective, 'repeat'> = 'heat'
  const [source, setSource] = useState<'site' | 'new'>('new')   // a new survey starts from a new area, not the last site
  const [drawn, setDrawn] = useState<GeoJSON.Feature | null>(initialArea ?? null)
  const [restricted, setRestricted] = useState<GeoJSON.Feature[]>([])
  const [inspect, setInspect] = useState<GeoJSON.Feature[]>([])
  const [takeoff, setTakeoff] = useState<[number, number] | null>(null)
  const [date, setDate] = useState(tomorrow())
  const [start, setStart] = useState('07:00')
  const [legalMax, setLegalMax] = useState(120)
  const [permit, setPermit] = useState('')
  const [adv, setAdv] = useState<{ gsdCm?: number | null; front?: number | null; side?: number | null; angle?: number | null; app?: string | null; oblique?: 'auto' | 'on' | 'off'; pitch?: number | null }>({})
  const [drawing, setDrawing] = useState<DrawMode>(null)
  const [layers, setLayers] = useState<MapLayers>({ lines: true, photos: true, gaps: true })
  const [res, setRes] = useState<PlanOut | null>(null)
  const [planned, setPlanned] = useState('')   // the inputs the current plan was made from
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [seen, setSeen] = useState<Set<Step>>(new Set(['drone']))
  const [got, setGot] = useState<FlightFormat[]>([])
  const [dl, setDl] = useState<FlightFormat | null>(null)
  const [record, setRecord] = useState<MissionRecord | null>(null)   // the saved copy of the mission shown
  const [locked, setLocked] = useState(false)                         // shown from a saved mission, not from the inputs
  const [records, setRecords] = useState<MissionRecord[]>([])
  const [confirm, setConfirm] = useState(false)
  const [saving, setSaving] = useState(false)
  const [upload, setUpload] = useState<PhotoUpload | null>(null)
  const [quality, setQuality] = useState<Quality | null>(null)
  const showBuild = !!built && !upload && !quality   // nothing new chosen here: show the build in progress
  const [qMission, setQMission] = useState('')
  const [link, setLink] = useState<LinkStatus | null>(null)   // the live drone link (engine/flight/link.py)
  const [flown, setFlown] = useState<FlightResult | null>(null)   // the checked flight shown on the map (Fly step)
  const [focus, setFocus] = useState<{ lat: number; lon: number; n: number } | null>(null)
  const [place, setPlace] = useState<{ lat: number; lon: number; n: number } | null>(null)   // the searched site location
  const pollLink = useCallback(() => { flight.link().then(setLink, () => undefined) }, [])
  useEffect(pollLink, [pollLink])
  useInterval(pollLink, link?.kind ? 1500 : null)
  const [dji, setDji] = useState<DjiStatus | null>(null)   // DJI Pilot 2 link (engine/djicloud)
  const pollDji = useCallback(() => { flight.dji().then(setDji, () => undefined) }, [])
  useEffect(pollDji, [pollDji])
  useInterval(pollDji, 4000)
  const djiDrone = dji?.devices.find((d) => d.kind === 'drone' && d.online && d.telemetry.latitude != null)

  useEffect(() => { flight.drones().then((c) => setCat(c.drones), (e: Error) => (setCat([]), setCatErr(e.message))) }, [])
  // the work here is kept (also when the site it built opens) until "New analysis" starts a blank one
  const loadRecords = useCallback(() => { flight.missions(site?.id ?? null).then(setRecords, () => setRecords([])) }, [site?.id])
  useEffect(loadRecords, [loadRecords])
  const go = (s: Step) => { setStep(s); setSeen((x) => new Set(x).add(s)); setDrawing(null) }

  const drone = cat?.find((d) => d.id === droneId) ?? null
  const isCustom = droneId === 'custom'
  const customOk = custom.width_px > 100 && custom.height_px > 100 && (fovBy === 'fov' ? (custom.diag_fov_deg ?? 0) > 10 : (custom.sensor_w_mm ?? 0) > 1 && (custom.focal_mm ?? 0) > 1)
  const customSent = isCustom ? { ...custom, diag_fov_deg: fovBy === 'fov' ? custom.diag_fov_deg : null, sensor_w_mm: fovBy === 'sensor' ? custom.sensor_w_mm : null, focal_mm: fovBy === 'sensor' ? custom.focal_mm : null } : null
  const acq = { gsdCm: adv.gsdCm ?? HEAT_DEFAULT.gsdCm, front: adv.front ?? HEAT_DEFAULT.front, side: adv.side ?? HEAT_DEFAULT.side,
    tilt: adv.pitch != null ? 90 + adv.pitch : HEAT_DEFAULT.tilt, oblique: adv.oblique ?? 'auto' }
  const acqOk = acq.gsdCm >= 0.5 && acq.gsdCm <= 10 && acq.front >= 0.6 && acq.front <= 0.95 && acq.side >= 0.5 && acq.side <= 0.9 && acq.tilt >= 15 && acq.tilt <= 60
  const g100 = isCustom ? gsd100Of(customSent ?? custom) : drone ? drone.camera.gsd100 : null
  const heightFromGsd = g100 ? acq.gsdCm / g100 * 100 : null   // m: the camera's height for that pixel size
  const boundary: GeoJSON.Feature | null = locked && res ? { type: 'Feature', properties: {}, geometry: res.mission.boundary } : source === 'site' && site ? site.boundary : drawn
  const inputs = JSON.stringify([droneId, customSent, objective, boundary?.geometry, restricted, inspect, takeoff, date, start, legalMax, permit, adv])
  const stale = !!res && !locked && planned !== inputs
  const mission = res?.mission ?? null

  const run = useCallback(async () => {
    if (!boundary) return
    setBusy(true); setErr('')
    try {
      const out = await flight.plan(source === 'site' && site ? site.id : null, {
        boundary, objective, drone: droneId, custom: customSent, restricted, inspect, takeoff, date, start, legalMax, permit: permit || null,
        name: `${siteName.trim() || (site && source === 'site' ? site.name : 'site')} ${objName(objective, (s) => s)} ${date}`.replace(/[^\w.-]+/g, '-').slice(0, 80), ...adv,
      })
      setRes(out); setPlanned(inputs); setRecord(null); setLocked(false); setConfirm(false); setGot([])
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }, [boundary, objective, droneId, customSent, restricted, inspect, takeoff, date, start, legalMax, permit, adv, site, source, inputs])

  const body = () => ({
    boundary: boundary!, objective, drone: droneId, custom: customSent, restricted, inspect, takeoff, date, start, legalMax, permit: permit || null,
    name: `${siteName.trim() || (site && source === 'site' ? site.name : 'site')} ${objName(objective, (s) => s)} ${date}`.replace(/[^\w.-]+/g, '-').slice(0, 80), ...adv,
    site: source === 'site' && site ? site.id : null,
  })
  const show = (out: PlanOut & { record: MissionRecord }, to: Step) => {
    setRes(out); setRecord(out.record); setLocked(true); setConfirm(false); setGot([]); setQMission(out.record.id); go(to)
  }
  const save = async () => {
    setSaving(true); setErr('')
    try { const out = await flight.save(body()); setRes(out); setRecord(out.record); setLocked(true); setQMission(out.record.id); loadRecords() }
    catch (e) { setErr((e as Error).message) } finally { setSaving(false) }
  }
  const approve = async () => {
    if (!record) return
    setSaving(true); setErr('')
    try {
      const r = await flight.approve(record.id, confirm, permit || null)
      setRecord(r.record); setRes((x) => (x ? { ...x, checks: r.checks, verdict: r.verdict } : x)); loadRecords()
    } catch (e) { setErr((e as Error).message) } finally { setSaving(false) }
  }
  const open = async (id: string, repeat = false) => {
    setErr('')
    try { show(repeat ? await flight.repeat(id, date, start) : await flight.mission(id), 'checks'); if (repeat) loadRecords() }
    catch (e) { setErr((e as Error).message) }
  }

  const onDrawn = useCallback((mode: Exclude<DrawMode, null>, v: GeoJSON.Feature | [number, number] | null) => {
    setDrawing(null)
    if (mode === 'takeoff') setTakeoff(v as [number, number])
    else if (mode === 'boundary') { setDrawn(v as GeoJSON.Feature); setSource('new') }
    else if (mode === 'restricted') setRestricted((x) => [...x, { ...(v as GeoJSON.Feature), properties: { name: t('No-fly area {n}', { n: x.length + 1 }) } }])
    else setInspect((x) => [...x, v as GeoJSON.Feature])
  }, [t])

  const download = async (f: FlightFormat) => {
    if (!mission) return
    setDl(f); setErr('')
    try {
      const { name, blob } = await flight.download(f, record ? record.id : mission, customSent)
      const a = document.createElement('a')
      a.href = URL.createObjectURL(blob); a.download = name; a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 4000)
      setGot((x) => (x.includes(f) ? x : [...x, f]))
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setDl(null)
    }
  }

  const status = (s: Step): 'done' | 'todo' | 'block' | 'later' => {
    if (LATER.includes(s)) return 'later'
    if ((ownPhotos || (quality && !qMission)) && STEPS.indexOf(s) < STEPS.indexOf('quality')) return 'done'
    if (showBuild && (builtDone || s !== 'handoff')) return 'done'   // photos checked and sent: the twin is being built (or built)
    if (s === 'site') return siteName.trim() ? 'done' : 'todo'
    if (s === 'drone') return droneId && (!isCustom || customOk) ? 'done' : 'todo'
    if (s === 'survey') return boundary ? 'done' : 'todo'
    if (s === 'planner') return res && !stale ? 'done' : 'todo'
    if (s === 'preview') return res && !stale && seen.has('preview') ? 'done' : 'todo'
    if (s === 'checks') return !res || stale ? 'todo' : res.verdict === 'block' ? 'block' : seen.has('checks') ? 'done' : 'todo'
    if (s === 'flight') return record?.status === 'approved' && got.length ? 'done' : 'todo'
    if (s === 'quality') return quality && quality.summary.photos >= 5 ? 'done' : 'todo'
    return readiness(quality, boundary, !!qMission, t).some((i) => i.status === 'block') ? 'todo' : 'done'
  }
  const doneN = STEPS.filter((s) => status(s) === 'done').length

  if (!canManage) return (
    <div className="grid flex-1 place-items-center bg-bg p-6"><p className="m-0 max-w-[460px] text-center text-mute">{t('Planning drone flights is for supervisors. Ask a supervisor of this site.')}</p></div>
  )

  const Next = ({ to, label, disabled }: { to: Step; label?: string; disabled?: boolean }) => (
    <button className="primary justify-self-start" disabled={disabled} onClick={() => go(to)}>{label ?? t('Next: {s}', { s: stepName(to, t) })}</button>
  )

  const panel: Record<Step, ReactNode> = {
    site: (
      <>
        <Card title={t('Construction site')} icon={<Building2 size={17} />}>
          <div className="grid gap-3 text-body">
            <label className="grid gap-1"><span className="text-mute">{t('Site or project name')}</span>
              <input value={siteName} onChange={(e) => setSiteName(e.target.value)} maxLength={80} placeholder={t('e.g. Block C, east yard')} autoFocus /></label>
            <PlaceSearch onPick={(lat, lon) => (setSource('new'), setPlace({ lat, lon, n: Date.now() }))} />
            <small className="text-mute">{t('You draw the exact area to fly in the Survey step.')}</small>
          </div>
        </Card>
        <Next to="drone" disabled={!siteName.trim()} />
      </>
    ),
    drone: (
      <>
        <Card title={t('Drone')} icon={<Plane size={17} />}>
          {!cat ? <Skeleton h={58} /> : catErr ? <p className="error m-0">{catErr}</p> : (
            <div className="grid gap-2 text-body">
              <div className="flex flex-wrap items-end gap-2">
                <label className="grid min-w-[220px] flex-1 gap-0.5">{t('Choose your drone')}
                  <select value={droneId} onChange={(e) => setDroneId(e.target.value)}>
                    <option value="">{t('Choose…')}</option>
                    {cat.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                    <option value="custom">{t('Other drone')}</option>
                  </select>
                </label>
              </div>
              {drone && drone.maker === 'DJI' && <small className="text-mute">{drone.apps.includes('pilot2') ? t('Connect it through DJI Pilot 2: choose "DJI drone (DJI Pilot 2)" below.')
                : drone.apps.includes('dji_fly') ? t('DJI Fly drones get the mission as a file: DJI gives them no live link.')
                  : t('DJI has not published this drone\'s mission codes yet: it gets the area file only.')}</small>}
              <ConnectPanel link={link} setLink={setLink} onErr={setErr} dji={dji} site={site?.id ?? null}
                allowed={isCustom ? ['mavlink', 'sitl'] : !drone ? [] : [...(drone.apps.includes('pilot2') ? ['dji' as const] : []),
                  ...(drone.apps.includes('mavlink') ? ['mavlink' as const] : []), 'sitl' as const]} />
              {isCustom && <CustomForm v={custom} set={setCustom} fovBy={fovBy} setFovBy={setFovBy} />}
            </div>
          )}
        </Card>
        <Next to="survey" disabled={status('drone') !== 'done'} />
      </>
    ),
    survey: (
      <>
        <Card title={t('Heat Exposure Survey')} icon={<Target size={17} />}
          extra={<Info>{t('Drone photos give the site geometry: heights, walls, shade and surface appearance for the digital twin and the radiation model. They do not measure air temperature, humidity, wind, globe temperature or WBGT: those come from weather data and on-site sensors, and the heat values from validated physical models.')}</Info>}>
          <p className="m-0 text-body">{t('One mission for every site: straight-down photos on back-and-forth lines, plus a tilted cross pass when the site has walls and structures.')}</p>
        </Card>
        <Card title={t('Drone and camera')} icon={<Camera size={17} />}>
          {drone || (isCustom && customOk) ? (() => {
            const c = isCustom ? customSent! : drone!.camera
            const lim = isCustom ? custom : drone!
            return (
              <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-body">
                <dt className="text-mute">{t('Drone')}</dt><dd className="m-0">{isCustom ? custom.name || t('Custom drone') : drone!.name}</dd>
                <dt className="text-mute">{t('Camera')}</dt><dd className="m-0" dir="ltr">{c.width_px} × {c.height_px} px · {c.sensor_w_mm && c.focal_mm ? `${c.sensor_w_mm} mm sensor, ${c.focal_mm} mm lens` : `${c.diag_fov_deg}° FOV`}{c.mechanical ? ` · ${t('mechanical shutter')}` : ''}</dd>
                <dt className="text-mute">{t('Battery')}</dt><dd className="m-0">{t('{m} min rated; 70 % planned per battery', { m: lim.flight_min })}</dd>
                <dt className="text-mute">{t('Limits')}</dt><dd className="m-0">{t('wind {w} m/s · {a}–{b} °C · one photo every {s} s', { w: lim.max_wind, a: lim.temp_min, b: lim.temp_max, s: c.min_interval_s })}</dd>
              </dl>
            )
          })() : <p className="m-0 text-mute">{t('Choose the drone first: its camera fills in these values.')}</p>}
          <button className="link small justify-self-start" onClick={() => go('drone')}>{t('Change drone')}</button>
        </Card>
        <Card title={t('Photo requirements')} icon={<Ruler size={17} />}>
          {(() => {
            const field = (label: string, v: number, set: (x: number) => void, min: number, max: number, step: number, unit: string) => (
              <label className="grid min-w-0 content-start gap-0.5 text-meta text-mute">{label}
                <span className="flex min-w-0 items-center gap-1.5"><input type="number" min={min} max={max} step={step} value={Math.round(v * 100) / 100}
                  aria-invalid={v < min || v > max} onChange={(e) => set(+e.target.value)} className={`min-w-0 flex-1 text-body text-ink ${v < min || v > max ? '!border-bad' : ''}`} /><span className="flex-none text-mute">{unit}</span></span>
              </label>)
            return (
              <div className="grid gap-2 text-body">
                <div className="grid grid-cols-[repeat(auto-fit,minmax(110px,1fr))] gap-2">
                  {field(t('Photo detail (GSD)'), acq.gsdCm, (x) => setAdv((a) => ({ ...a, gsdCm: x === HEAT_DEFAULT.gsdCm ? null : x })), 0.5, 10, 0.1, t('cm/px'))}
                  {field(t('Front overlap'), acq.front * 100, (x) => setAdv((a) => ({ ...a, front: x === Math.round(HEAT_DEFAULT.front * 100) ? null : x / 100 })), 60, 95, 1, '%')}
                  {field(t('Side overlap'), acq.side * 100, (x) => setAdv((a) => ({ ...a, side: x === Math.round(HEAT_DEFAULT.side * 100) ? null : x / 100 })), 50, 90, 1, '%')}
                </div>
                <div className="grid grid-cols-[minmax(0,1fr)_minmax(110px,150px)] gap-2 max-[460px]:grid-cols-1">
                  <label className="grid min-w-0 content-start gap-0.5 text-meta text-mute">{t('Tilted cross pass')}
                    <select className="w-full min-w-0 text-body text-ink" value={acq.oblique} onChange={(e) => setAdv((a) => ({ ...a, oblique: e.target.value === 'auto' ? undefined : e.target.value as 'on' | 'off' }))}>
                      <option value="auto">{t('Automatic')}</option>
                      <option value="on">{t('Always')}</option>
                      <option value="off">{t('Never')}</option>
                    </select>
                    <small className="text-mute">{acq.oblique === 'auto' ? t('Added when the site has walls or their heights are unknown.') : acq.oblique === 'on' ? t('Always flown, even on a flat site.') : t('Straight-down photos only: walls are poorly reconstructed.')}</small></label>
                  {acq.oblique !== 'off' && field(t('Camera tilt'), acq.tilt, (x) => setAdv((a) => ({ ...a, pitch: x === HEAT_DEFAULT.tilt ? null : x - 90 })), 15, 60, 1, '°')}
                </div>
                <p className="m-0 flex flex-wrap items-baseline gap-x-2 rounded-lg bg-card2 px-2.5 py-2">
                  <span className="text-mute">{t('Flight height from the camera and photo detail')}</span>
                  <b dir="ltr">{heightFromGsd ? `${Math.round(heightFromGsd)} m` : '–'}</b>
                  {heightFromGsd != null && heightFromGsd > legalMax && <span className="text-warn">{t('above your {m} m limit: the mission flies at {m} m, so photos are finer and more numerous', { m: legalMax })}</span>}
                  {heightFromGsd != null && heightFromGsd < 20 && <span className="text-warn">{t('below 20 m: the mission flies higher for safety')}</span>}
                </p>
                <small className="text-mute">{t('2 cm per pixel is the recommended target; coarser is faster, finer gives sharper edges. The height is raised to clear the tallest object in the site model by 10 m.')}</small>
                {Object.values(adv).some((v) => v != null) && <button className="link small justify-self-start" onClick={() => setAdv(() => ({}))}>{t('Back to the recommendation')}</button>}
              </div>
            )
          })()}
        </Card>
        {records.length > 0 && (
          <Card title={t('Saved missions')} icon={<Route size={17} />}>
            <ul className="m-0 grid list-none gap-1 p-0 text-body">
              {records.slice(0, 12).map((r) => (
                <li key={r.id} className={`flex flex-wrap items-center gap-2 rounded-md px-1.5 py-1 ${record?.id === r.id ? 'bg-accent/10' : ''}`}>
                  <Pill c={r.status === 'approved' ? GREEN : '#64748b'}>{r.status === 'approved' ? t('Approved') : t('Draft')}</Pill>
                  <span className="min-w-0 flex-1 truncate" dir="auto">{r.name}</span>
                  <span className="text-mute">{r.status === 'approved' && r.approvedBy ? t('by {n}', { n: r.approvedBy.name }) : r.createdAt.slice(0, 10)}</span>
                  <button className="small" onClick={() => open(r.id)}>{t('Open')}</button>
                  {r.status === 'approved' && <button className="small" onClick={() => open(r.id, true)} title={t('Same heights and photo positions, on the day chosen below')}>{t('Repeat')}</button>}
                </li>
              ))}
            </ul>
          </Card>
        )}
        <Card title={t('Site')} icon={<Building2 size={17} />}>
          <div className="grid gap-2 text-body">
            {site && (
              <div className="flex flex-wrap gap-1.5">
                <button className={source === 'site' ? 'primary' : ''} onClick={() => setSource('site')}>{t('Use the boundary of {s}', { s: site.name })}</button>
                <button className={source === 'new' ? 'primary' : ''} onClick={() => setSource('new')}>{t('A new area')}</button>
              </div>
            )}
            {source === 'new' && (
              <div className="flex flex-wrap gap-1.5">
                <button onClick={() => setDrawing('boundary')}><MapPin size={14} className="me-1 inline" />{drawn ? t('Redraw the area') : t('Draw the area on the map')}</button>
                <label className="file inline-flex cursor-pointer items-center gap-1 rounded-md border border-solid border-line bg-card2 px-2.5 py-1.5">
                  <FileUp size={14} />{t('Import a boundary (GeoJSON or KML)')}
                  <input type="file" accept=".geojson,.json,.kml" className="hidden" onChange={async (e) => {
                    const f = e.target.files?.[0]
                    if (!f) return
                    try { setDrawn(await readBoundary(f)); setErr('') } catch { setErr(t('No area found in {f}: use a GeoJSON or KML file with a polygon.', { f: f.name })) }
                    e.target.value = ''
                  }} />
                </label>
              </div>
            )}
            {boundary ? (
              <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
                <dt className="text-mute">{t('Centre')}</dt><dd className="m-0" dir="ltr">{centre(boundary)?.[1].toFixed(5)}, {centre(boundary)?.[0].toFixed(5)}</dd>
                <dt className="text-mute">{t('Area')}</dt><dd className="m-0">{mission && !stale ? t('{ha} ha', { ha: (mission.stats.areaM2 / 1e4).toFixed(2) }) : t('shown after planning')}</dd>
                <dt className="text-mute">{t('3D model')}</dt><dd className="m-0">{source === 'site' && site ? t('Yes: heights follow the ground and the tallest object is checked.') : t('No: the ground is taken as flat.')}</dd>
              </dl>
            ) : <p className="m-0 text-mute">{t('No area yet: draw it on the map or import a file.')}</p>}
            <Zones title={t('No-fly areas')} hint={t('Neighbours, roads, crane swing areas, anything you must not fly over.')} items={restricted}
              add={() => setDrawing('restricted')} remove={(i) => setRestricted((x) => x.filter((_, j) => j !== i))} label={(i) => t('No-fly area {n}', { n: i + 1 })} />
            <div className="flex flex-wrap items-center gap-1.5">
              <b className="font-semibold">{t('Take-off point')}</b>
              <span className="text-mute">{takeoff ? `${takeoff[1].toFixed(5)}, ${takeoff[0].toFixed(5)}` : t('site centre')}</span>
              <button onClick={() => setDrawing('takeoff')}>{t('Set take-off point')}</button>
              {takeoff && <button className="link" onClick={() => setTakeoff(null)}>{t('Back to the centre')}</button>}
            </div>
          </div>
        </Card>
        <Card title={t('Flight day and limits')} icon={<CloudSun size={17} />}>
          <div className="grid grid-cols-2 gap-2 text-body max-[500px]:grid-cols-1">
            <label className="grid gap-0.5">{t('Day')}<input type="date" value={date} onChange={(e) => setDate(e.target.value)} /></label>
            <label className="grid gap-0.5">{t('Take-off time')}<input type="time" value={start} onChange={(e) => setStart(e.target.value)} /></label>
            <label className="col-span-2 grid gap-0.5 max-[500px]:col-span-1">{t('Highest you may fly (m above ground)')}
              <input type="number" min={20} max={500} value={legalMax} onChange={(e) => setLegalMax(Math.max(20, Math.min(500, +e.target.value || 120)))} />
              <small className="text-mute">{t('120 m (400 ft) is the usual limit; use the one in your permit.')}</small></label>
          </div>
        </Card>
        <button className="primary justify-self-start" disabled={status('survey') !== 'done' || status('drone') !== 'done' || !acqOk || !heightFromGsd || busy}
          onClick={async () => { await run(); go('planner') }}>{busy ? t('Planning…') : t('Generate optimal mission')}</button>
        {status('drone') !== 'done' ? <small className="text-mute">{t('Choose the drone first.')}</small>
          : !boundary ? <small className="text-mute">{t('Draw or import the survey area first.')}</small>
          : !acqOk ? <small className="text-bad">{t('Check the photo requirements: a value is outside the allowed range.')}</small> : null}
      </>
    ),
    planner: !res ? <Empty go={() => go('survey')} t={t} /> : (
      <>
        {stale && <Stale run={run} busy={busy} t={t} />}
        <Card title={t('Recommended mission')} icon={<Route size={17} />} extra={<Info>{t('Rules and geometry, no AI model: you review and approve.')}</Info>}>
          <Settings m={res.mission} t={t} />
        </Card>
        <Card title={t('Compare configurations')} icon={<Layers size={17} />}>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-body">
              <thead><tr className="text-mute">{['', t('Pixel size'), t('Height'), t('Photos'), t('Time'), t('Batteries'), t('Covered'), ''].map((h, i) => <th key={i} className="border-0 border-b border-solid border-line px-1.5 py-1 text-start font-semibold">{h}</th>)}</tr></thead>
              <tbody>
                {res.options.map((o) => {
                  const cur = Math.abs(o.settings.gsdCm - res.mission.settings.gsdCm) < 0.01
                  return (
                    <tr key={o.option} className={cur ? 'bg-accent/10' : ''}>
                      <td className="border-0 border-b border-solid border-line px-1.5 py-1 font-semibold">{{ faster: t('Faster'), recommended: t('Recommended'), finer: t('Finer detail') }[o.option]}</td>
                      <td className="border-0 border-b border-solid border-line px-1.5 py-1" dir="ltr">{o.settings.gsdCm} cm</td>
                      <td className="border-0 border-b border-solid border-line px-1.5 py-1" dir="ltr">{o.settings.heightM} m</td>
                      <td className="border-0 border-b border-solid border-line px-1.5 py-1">{o.stats.photos}</td>
                      <td className="border-0 border-b border-solid border-line px-1.5 py-1" dir="ltr">{o.stats.minutes} min</td>
                      <td className="border-0 border-b border-solid border-line px-1.5 py-1">{o.stats.batteries}</td>
                      <td className="border-0 border-b border-solid border-line px-1.5 py-1">{o.coveredPct ?? '–'} %</td>
                      <td className="border-0 border-b border-solid border-line px-1.5 py-1 text-end">{cur ? <CheckIcon size={15} className="text-good" />
                        : <button className="small" onClick={() => setAdv((a) => ({ ...a, gsdCm: o.option === 'recommended' ? null : o.settings.gsdCm }))}>{t('Use')}</button>}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Card>
        <Advanced m={res.mission} drone={drone} adv={adv} setAdv={setAdv} t={t} />
        {res.mission.warnings.length > 0 && (
          <Card title={t('Good to know')} icon={<CircleAlert size={17} />} tone={ORANGE}>
            <ul className="m-0 grid list-disc gap-1 ps-5 text-body">{res.mission.warnings.map((w) => <li key={w}>{warningText(w, t)}</li>)}</ul>
          </Card>
        )}
        <Next to="preview" />
      </>
    ),
    preview: !res ? <Empty go={() => go('survey')} t={t} /> : (
      <>
        {stale && <Stale run={run} busy={busy} t={t} />}
        <Card title={t('What the map shows')} icon={<Eye size={17} />}>
          <ul className="m-0 grid list-none gap-1.5 p-0 text-body">
            <Toggle on={layers.lines} set={(v) => setLayers((l) => ({ ...l, lines: v }))} label={t('Flight path and direction (arrows)')} />
            <Toggle on={layers.photos} set={(v) => setLayers((l) => ({ ...l, photos: v }))} label={t('Photo positions (tilted photos show where the camera looks)')} />
            <Toggle on={layers.gaps} set={(v) => setLayers((l) => ({ ...l, gaps: v }))} label={t('Likely blind spots (seen by fewer than {n} photos)', { n: res.mission.coverage.minViews })} />
          </ul>
        </Card>
        <Card title={t('Coverage')} icon={<Target size={17} />}>
          <p className="m-0 text-body">{res.mission.coverage.coveredPct == null ? t('Only tilted photos: coverage is not computed for them.')
            : t('{p} % of the site is seen by at least {n} straight-down photos (typically {v}).', { p: res.mission.coverage.coveredPct, n: res.mission.coverage.minViews, v: res.mission.coverage.medianViews ?? 0 })}</p>
          {res.mission.coverage.gaps && <p className="m-0 mt-1 text-body text-bad">{t('Red patches: likely holes in the 3D model. Raise the overlap in Advanced settings, or choose high-detail 3D.')}</p>}
        </Card>
        <Card title={t('Batteries')} icon={<Battery size={17} />}>
          <ul className="m-0 grid list-none gap-1 p-0 text-body">
            {res.mission.sorties.map((s) => (
              <li key={s.index} className="flex items-center gap-2">
                <i className="inline-block h-3 w-3 rounded-full" style={{ background: SORTIE[s.index % SORTIE.length] }} />
                <b className="font-semibold">{t('Battery {n}', { n: s.index + 1 })}</b>
                <span className="text-mute">{t('{p} photos · {m} min · {d} m', { p: s.photos, m: (s.seconds / 60).toFixed(1), d: s.distance })}</span>
                <span className="text-mute">· {res.mission.photos[s.first].pitch === -90 ? t('camera straight down') : t('camera tilted {d}°', { d: 90 + res.mission.photos[s.first].pitch })}</span>
              </li>
            ))}
          </ul>
        </Card>
        <Next to="checks" />
      </>
    ),
    checks: !res ? <Empty go={() => go('survey')} t={t} /> : (
      <>
        {stale && <Stale run={run} busy={busy} t={t} />}
        <div className={`${card} flex items-center gap-3 px-4 py-3`} style={{ borderColor: STATUS_C[res.verdict] }}>
          {res.verdict === 'block' ? <CircleX size={26} style={{ color: RED }} /> : res.verdict === 'warn' ? <CircleAlert size={26} style={{ color: ORANGE }} /> : <CircleCheck size={26} style={{ color: GREEN }} />}
          <div className="grid">
            <b className="text-title">{res.verdict === 'block' ? t('Not ready: fix the red items first') : res.verdict === 'warn' ? t('Ready, with points for you to decide') : t('Ready to fly')}</b>
            <small className="text-mute">{res.weather ? t('Weather: Open-Meteo forecast for {d} from {s}.', { d: date, s: start }) : res.weatherError ? t('No forecast: the weather service did not answer.') : t('No flight day chosen: no weather check.')}</small>
          </div>
        </div>
        <ul className="m-0 grid list-none gap-1.5 p-0">
          {res.checks.filter((c) => c.status !== 'pass').sort((a, b) => (a.status === 'block' ? -1 : 0) - (b.status === 'block' ? -1 : 0)).map((c, i) => {
            const x = checkText(c, t)
            return (
              <li key={i} className={`${card} flex gap-2.5 px-3 py-2`}>
                {c.status === 'pass' ? <CircleCheck size={18} className="mt-0.5 flex-none" style={{ color: GREEN }} /> : c.status === 'warn' ? <CircleAlert size={18} className="mt-0.5 flex-none" style={{ color: ORANGE }} /> : <CircleX size={18} className="mt-0.5 flex-none" style={{ color: RED }} />}
                <div className="grid gap-0.5 text-body"><b className="text-body">{x.title}</b><span className="text-ink/85">{x.detail}</span>{x.fix && <span style={{ color: STATUS_C[c.status] }}>{x.fix}</span>}</div>
              </li>
            )
          })}
          {res.checks.some((c) => c.status === 'pass') && (
            <li><details className={`${card} px-3 py-2 text-body`}>
              <summary className="flex cursor-pointer list-none items-center gap-2"><CircleCheck size={18} style={{ color: GREEN }} /><b className="text-body">{t('{n} checks passed', { n: res.checks.filter((c) => c.status === 'pass').length })}</b><ChevronDown size={14} className="text-mute" /></summary>
              <ul className="m-0 mt-1.5 grid list-none gap-1 p-0 ps-6">{res.checks.filter((c) => c.status === 'pass').map((c, i) => { const x = checkText(c, t); return <li key={i}><b className="font-semibold">{x.title}</b> <span className="text-mute">{x.detail}</span></li> })}</ul>
            </details></li>
          )}
        </ul>
        <Card title={t('Airspace permit')} icon={<ShieldAlert size={17} />}>
          <div className="flex flex-wrap items-end gap-2 text-body">
            <label className="grid flex-1 gap-0.5">{t('Permit or approval number')}<input value={permit} onChange={(e) => setPermit(e.target.value)} placeholder={t('e.g. GCAA-2026-0412')} maxLength={120} /></label>
            <button onClick={run} disabled={busy || !stale}>{busy ? t('Planning…') : t('Check again')}</button>
          </div>
        </Card>
        <Next to="flight" disabled={res.verdict === 'block' || stale} label={res.verdict === 'block' ? t('Fix the red items to continue') : undefined} />
      </>
    ),
    flight: !res ? <Empty go={() => go('survey')} t={t} /> : (
      <>
        {stale && <Stale run={run} busy={busy} t={t} />}
        <Card title={t('Approve mission')} icon={<CircleCheck size={17} />}>
          <div className="grid gap-2 text-body">
            {!record ? (
              <>
                <p className="m-0 text-ink/85">{t('Save the mission first: it is kept with your name, the checks and the inputs, so it can be approved, flown again and traced.')}</p>
                <button className="primary justify-self-start" disabled={saving || stale || res.verdict === 'block'} onClick={save}>{saving ? t('Saving…') : t('Save mission')}</button>
              </>
            ) : record.status === 'approved' ? (
              <p className="m-0 flex items-center gap-2"><CircleCheck size={16} style={{ color: GREEN }} />{t('Approved by {n} on {d}.', { n: record.approvedBy?.name ?? '', d: record.approvedAt ? new Date(record.approvedAt).toLocaleString(lang, { dateStyle: 'medium', timeStyle: 'short' }) : '' })}{record.permit ? ` ${t('Permit {p}.', { p: record.permit })}` : ''}</p>
            ) : (
              <>
                <p className="m-0 text-ink/85">{t('Saved as a draft by {n}. Approving runs the checks again with the latest forecast.', { n: record.createdBy.name })}</p>
                <label className="grid gap-0.5">{t('Permit or approval number')}<input value={permit} onChange={(e) => setPermit(e.target.value)} placeholder={t('e.g. GCAA-2026-0412')} maxLength={120} /></label>
                <label className="flex items-start gap-2"><input type="checkbox" className="mt-0.5" checked={confirm} onChange={(e) => setConfirm(e.target.checked)} />
                  <span>{t('I have the permission to fly here, I checked the site and the moving obstacles, and the pilot keeps the drone in sight.')}</span></label>
                <button className="primary justify-self-start" disabled={!confirm || saving || res.verdict === 'block'} onClick={approve}>{saving ? t('Checking…') : t('Approve mission')}</button>
              </>
            )}
          </div>
        </Card>
        {record?.status === 'approved' && drone?.apps.includes('pilot2') && (
          <p className="m-0 rounded-lg bg-good/10 px-3 py-2 text-body">{t('With DJI Pilot 2 signed in to SOLGUARD, this mission is already in Flight Route → cloud library: no download needed. The files below are for working without the link.')}</p>
        )}
        <Card title={t('Mission files')} icon={<Download size={17} />}>
          {res.verdict === 'block' ? <p className="m-0 text-body text-bad">{t('Fix the red checks before downloading: the file would fly a mission that failed a check.')}</p> : (
            <ul className="m-0 grid list-none gap-2 p-0">
              {res.mission.formats.map((f) => (
                <li key={f} className="rounded-lg border border-solid border-line bg-card2 p-2.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <b className="text-body">{formatName(f, t)}</b>
                    {got.includes(f) && <Pill c={GREEN}>{t('Downloaded')}</Pill>}
                    <span className="flex-1" />
                    {['dji_pilot2', 'dji_fly', 'qgc', 'litchi'].includes(f) && record?.status !== 'approved' && <span className="text-meta text-mute"><Lock size={11} className="me-0.5 inline" />{t('after approval')}</span>}
                    <button className="primary small" disabled={dl !== null || stale || (['dji_pilot2', 'dji_fly', 'qgc', 'litchi'].includes(f) && record?.status !== 'approved')} onClick={() => download(f)}><Download size={13} className="me-1 inline" />{dl === f ? t('Preparing…') : res.mission.sorties.length > 1 && ['dji_pilot2', 'dji_fly', 'qgc', 'litchi'].includes(f) ? t('Download ({n} files, zip)', { n: res.mission.sorties.length }) : t('Download')}</button>
                  </div>
                  <details className="mt-1 text-meta"><summary className="cursor-pointer text-sky">{t('How to load it')}</summary>
                    <ol className="m-0 mt-1 grid gap-0.5 ps-5 text-ink/85">{formatHow(f, t).map((s, i) => <li key={i}>{s}</li>)}</ol></details>
                </li>
              ))}
            </ul>
          )}
        </Card>
        <Card title={t('Flight control')} icon={<Plane size={17} />}>
          <FlightControl link={link} setLink={setLink} record={record} mission={res.mission} onErr={setErr} />
        </Card>
        <Card title={t('Flight check')} icon={<ShieldCheck size={17} />}>
          <FlightCheck link={link} record={record} onShow={setFlown} onFocus={(p) => setFocus((f) => ({ ...p, n: (f?.n ?? 0) + 1 }))} />
        </Card>
        <Next to="quality" label={t('Next: after the flight')} />
      </>
    ),
    quality: (
      <>
        {showBuild && builtDone && <BuiltCard name={built!.name} photos={built!.points.length} onOpen={() => onOpen(site!.id)} />}
        {showBuild && building?.job && (
          <div className="grid gap-1.5 rounded-xl border border-solid border-accent/40 bg-accent/8 p-3 text-body">
            <b>{t('{n} is being built', { n: built!.name })}</b>
            <div className="h-1.5 overflow-hidden rounded-full bg-line"><div className="h-full rounded-full bg-accent transition-[width] duration-500" style={{ width: `${building.job.percent ?? 0}%` }} /></div>
            <span className="text-meta text-mute">{t('{n} photos are with WebODM. Follow it in the top bar (Logs, Stop). To start another site, add its photos below.', { n: built!.points.length })}</span>
          </div>
        )}
        <PhotoQuality upload={upload} setUpload={setUpload} quality={quality} setQuality={setQuality} missionId={qMission} setMissionId={setQMission}
          records={records} boundary={boundary} locked={false} onErr={setErr} inbox={dji?.photoSets ?? []} />
        <GsdCheck missionId={qMission || record?.id || null} records={records} />
        <Next to="handoff" disabled={status('quality') !== 'done'} />
      </>
    ),
    handoff: (
      <>
        {showBuild && builtDone && <BuiltCard name={built!.name} photos={built!.points.length} onOpen={() => onOpen(site!.id)} />}
        <Handoff key={showBuild && builtDone ? site!.id : 'new'} site={showBuild && builtDone ? site : null} upload={upload} quality={quality}
          boundary={showBuild && builtDone ? (boundary ?? built!.boundary ?? site!.boundary) : boundary} missionId={qMission} onStarted={onStarted} onOpen={onOpen} onOpenWeather={onOpenWeather}
          siteName={siteName || (site && source === 'site' ? site.name : '')} setSiteName={setSiteName}
          onDraw={() => setDrawing('boundary')} onBoundary={(f) => { setDrawn(f); setSource('new') }} onFit={(b) => setFit({ b, n: Date.now() })} />
      </>
    ),
  }

  return (
    <div className="grid min-h-0 flex-1 grid-rows-[auto_minmax(0,1fr)] gap-2.5 overflow-hidden bg-bg p-2.5 max-[1000px]:overflow-auto">
      <nav aria-label={t('Drone operation steps')} className={`${card} flex items-center gap-1 overflow-x-auto px-2 py-1.5`}>
        {STEPS.map((s, i) => {
          const st = status(s), on = step === s
          return (
            <button key={s} onClick={() => go(s)} aria-current={on ? 'step' : undefined}
              className={`flex flex-none items-center gap-1.5 rounded-lg border-0 px-2.5 py-1.5 text-body ${on ? 'bg-accent text-white' : 'bg-transparent text-ink/85 hover:bg-card2'}`}>
              <span className={`grid h-5 w-5 place-items-center rounded-full text-cap font-bold ${on ? 'bg-white/25' : st === 'done' ? 'bg-good text-white' : st === 'block' ? 'bg-bad text-white' : 'bg-card2 text-mute'}`}>
                {st === 'done' && !on ? <CheckIcon size={12} /> : st === 'later' ? <Lock size={10} /> : i + 1}</span>
              <span className="whitespace-nowrap">{stepName(s, t)}</span>
            </button>
          )
        })}
        <span className="flex-1" />
        <span className="flex-none whitespace-nowrap px-2 text-meta text-mute">{t('{n} of {m} done', { n: doneN, m: STEPS.length - LATER.length })}</span>
        <button className="flex-none whitespace-nowrap" onClick={() => (setOwnPhotos(true), go('quality'))} title={t('Upload photos you already have, check them and build the Digital Twin')}><Upload size={13} className="me-1 inline" />{t('I already have photos')}</button>
      </nav>
      <div className="grid min-h-0 grid-cols-[minmax(380px,0.72fr)_minmax(0,1.5fr)] gap-2.5 max-[1000px]:grid-cols-1">
        <div className="grid min-h-0 content-start gap-2.5 overflow-auto pe-0.5">
          <h2 className="m-0 text-title font-bold">{stepName(step, t)}</h2>
          {err && <p className="error m-0">{err} <button className="link small" onClick={() => setErr('')} aria-label={t('Dismiss')}><X size={13} aria-hidden /></button></p>}
          <div key={step} className="sg-fade grid content-start gap-2.5">{panel[step]}</div>
        </div>
        <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] gap-2 max-[1000px]:min-h-[480px]">
          <div className="flex flex-wrap items-center gap-2">
            {mission && !stale ? (
              <>
                <Stat icon={<Ruler size={14} />} v={`${mission.settings.gsdCm} cm`} l={t('per pixel')} />
                <Stat icon={<Box size={14} />} v={`${mission.settings.heightM} m`} l={t('height')} />
                <Stat icon={<Camera size={14} />} v={mission.stats.photos} l={mission.stats.obliquePhotos ? t('photos ({n} tilted)', { n: mission.stats.obliquePhotos }) : t('photos')} />
                <Stat icon={<Layers size={14} />} v={`${Math.round(mission.settings.front * 100)}/${Math.round(mission.settings.side * 100)} %`} l={t('overlap')} />
                <Stat icon={<Timer size={14} />} v={`${mission.stats.minutes} min`} l={t('in the air')} />
                <Stat icon={<Battery size={14} />} v={mission.stats.batteries} l={t('batteries')} />
                {mission.coverage.coveredPct != null && <Stat icon={<Target size={14} />} v={`${mission.coverage.coveredPct} %`} l={t('covered')} />}
                {res && <Stat icon={<Wind size={14} />} v={res.verdict === 'pass' ? t('Ready') : res.verdict === 'warn' ? t('Check warnings') : t('Blocked')} l={t('checks')} c={STATUS_C[res.verdict]} />}
              </>
            ) : (step === 'quality' || step === 'handoff') && !mission
              ? <span className="text-body text-mute">{showBuild ? (builtDone ? t('{n}: the area and the {k} photos of its digital twin.', { n: built!.name, k: built!.points.length }) : t('{n}: the area and the {k} photos being built.', { n: built!.name, k: built!.points.length })) : upload || quality ? t('{n} photos: each dot is where one was taken.', { n: quality?.summary.photos ?? upload?.count ?? 0 }) : t('Choose your drone photos: the map moves to where they were taken.')}</span>
              : <span className="text-body text-mute">{stale ? t('Something changed: generate the mission again to update the map.') : t('The mission appears here once it is generated.')}</span>}
            <span className="flex-1" />
            {drawing && <button className="small" onClick={() => setDrawing(null)}>{t('Cancel drawing')}</button>}
          </div>
          <MissionMap siteId={source === 'site' && site ? site.id : null} home={site?.boundary ?? null} boundary={boundary ?? ((step === 'quality' || step === 'handoff') && showBuild ? built!.boundary : null)} restricted={restricted} inspect={inspect} takeoff={takeoff}
            mission={stale ? null : mission} layers={(step === 'quality' || step === 'handoff') && quality ? { lines: true, photos: false, gaps: false } : layers}
            drawing={drawing} onDrawn={onDrawn} drone={link?.connected && link.lat != null ? { lat: link.lat, lon: link.lon!, heading: link.heading ?? 0, sim: link.kind === 'sitl' }
              : djiDrone ? { lat: djiDrone.telemetry.latitude!, lon: djiDrone.telemetry.longitude!, heading: djiDrone.telemetry.attitude_head ?? 0, sim: false } : null}
            flown={step === 'flight' && !stale ? flown : null} focus={step === 'flight' ? focus : null} place={source === 'new' ? place : null} fit={fit}
            check={(step === 'quality' || step === 'handoff') && quality ? {
              taken: quality.photos.filter((p) => p.gps).map((p) => ({ lat: p.gps![0], lon: p.gps![1], name: p.name, flagged: p.flags.length > 0 })),
              missing: quality.missing.map((m) => [m.lon, m.lat] as [number, number]), gaps: quality.coverage?.gaps ?? null }
              : (step === 'quality' || step === 'handoff') && showBuild ? { taken: built!.points.map(([lat, lon, name]) => ({ lat, lon, name, flagged: false })), missing: [], gaps: null } : null} />
        </div>
      </div>
    </div>
  )
}

function CustomForm({ v, set, fovBy, setFovBy }: { v: CustomDrone; set: (v: CustomDrone) => void; fovBy: 'fov' | 'sensor'; setFovBy: (x: 'fov' | 'sensor') => void }) {
  const { t } = useT()
  const num = (k: keyof CustomDrone, label: string, step = 1) => (
    <label className="grid gap-0.5">{label}<input type="number" step={step} value={(v[k] as number | null) ?? ''} onChange={(e) => set({ ...v, [k]: e.target.value === '' ? null : +e.target.value })} /></label>
  )
  return (
    <div className="mt-1.5 grid grid-cols-2 gap-2 rounded-lg border border-solid border-line p-2.5 text-meta max-[500px]:grid-cols-1">
      <label className="col-span-2 grid gap-0.5 max-[500px]:col-span-1">{t('Name')}<input value={v.name} onChange={(e) => set({ ...v, name: e.target.value })} maxLength={80} /></label>
      {num('width_px', t('Photo width (pixels)'))}{num('height_px', t('Photo height (pixels)'))}
      <div className="col-span-2 flex gap-1.5 max-[500px]:col-span-1">
        <button className={fovBy === 'fov' ? 'primary small' : 'small'} onClick={() => setFovBy('fov')}>{t('Field of view')}</button>
        <button className={fovBy === 'sensor' ? 'primary small' : 'small'} onClick={() => setFovBy('sensor')}>{t('Sensor and lens')}</button>
      </div>
      {fovBy === 'fov' ? num('diag_fov_deg', t('Diagonal field of view (°)'), 0.1) : <>{num('sensor_w_mm', t('Sensor width (mm)'), 0.1)}{num('focal_mm', t('Focal length (mm, real, not 35 mm equivalent)'), 0.1)}</>}
      {num('min_interval_s', t('Shortest time between photos (s)'), 0.1)}{num('flight_min', t('Flight time per battery (min)'))}
      {num('max_wind', t('Wind limit (m/s)'), 0.1)}{num('max_speed', t('Mission speed limit (m/s)'), 0.1)}
      {num('temp_min', t('Lowest temperature (°C)'))}{num('temp_max', t('Highest temperature (°C)'))}
      <label className="col-span-2 flex items-center gap-2 max-[500px]:col-span-1"><input type="checkbox" checked={v.mechanical} onChange={(e) => set({ ...v, mechanical: e.target.checked })} />{t('Mechanical shutter')}</label>
      <small className="col-span-2 text-mute max-[500px]:col-span-1">{t('Take the values from the drone\'s specification sheet. Unknown limits keep cautious values.')}</small>
    </div>
  )
}

function Settings({ m, t }: { m: Mission; t: T }) {
  const by = (f: string) => m.reasons.filter((r) => r.field === f).map((r) => reasonText(r, t))
  const tilt = m.passes.filter((p) => p.pitch !== -90)
  const rows: [string, string, string[]][] = [
    [t('Photo detail (GSD)'), `${m.settings.gsdCm} cm`, by('gsd')],
    [t('Flight height'), `${m.settings.heightM} m`, by('height')],
    [t('Overlap'), t('{f} % front · {s} % side', { f: Math.round(m.settings.front * 100), s: Math.round(m.settings.side * 100) }), by('overlap')],
    [t('Flight pattern'), tilt.length ? t('Grid + tilted passes') : t('Grid'), by('pattern')],
    [t('Camera angle'), tilt.length ? t('straight down and tilted {d}°', { d: 90 + tilt[0].pitch }) : t('straight down'), []],
    [t('Line direction'), `${m.settings.angle}°`, by('angle')],
    [t('Speed'), `${m.settings.speed} m/s`, by('speed')],
    [t('Photo every'), t('{d} m (lines {l} m apart)', { d: m.settings.photoGap, l: m.settings.lineGap }), []],
    [t('Time in the air'), `${m.stats.minutes} min`, []],
    [t('Photos'), `${m.stats.photos}`, []],
    [t('Batteries'), `${m.stats.batteries}`, by('battery')],
  ]
  return (
    <dl className="m-0 grid gap-0">
      {rows.map(([k, v, why]) => (
        <div key={k} className="grid grid-cols-[150px_1fr] items-center gap-x-3 border-0 border-b border-dashed border-line py-1 text-body max-[500px]:grid-cols-1">
          <dt className="text-mute">{k}</dt>
          <dd className="m-0 flex items-center gap-1"><b dir="auto" className="font-semibold">{v}</b>{why.length > 0 && <Info label={t('Why?')}>{why.map((w, i) => <span key={i}>{w}</span>)}</Info>}</dd>
        </div>
      ))}
    </dl>
  )
}

function Advanced({ m, drone, adv, setAdv, t }: { m: Mission; drone: DroneSpec | null; adv: Record<string, unknown>; setAdv: (f: (a: Record<string, unknown>) => Record<string, unknown>) => void; t: T }) {
  const [open, setOpen] = useState(false)
  const field = (k: string, label: string, val: number, scale = 1, step = 1) => (
    <label className="grid gap-0.5">{label}
      <input type="number" step={step} value={adv[k] != null ? Math.round((adv[k] as number) * scale * 100) / 100 : ''} placeholder={String(Math.round(val * scale * 100) / 100)}
        onChange={(e) => setAdv((a) => ({ ...a, [k]: e.target.value === '' ? null : +e.target.value / scale }))} /></label>
  )
  const apps = drone?.apps ?? []
  const touched = Object.values(adv).some((v) => v != null)
  return (
    <section className={`${card} px-3.5 py-2.5`}>
      <button className="flex w-full items-center gap-2 border-0 bg-transparent p-0 text-start" onClick={() => setOpen(!open)} aria-expanded={open}>
        <b className="text-title font-semibold">{t('Advanced settings')}</b><span className="text-meta text-mute">{touched ? t('changed by you') : t('optional')}</span>
        <span className="flex-1" /><ChevronDown size={16} className={open ? 'rotate-180' : ''} />
      </button>
      {open && (
        <div className="mt-2 grid grid-cols-2 gap-2 text-meta max-[500px]:grid-cols-1">
          {field('gsdCm', t('Photo detail (cm per pixel)'), m.settings.gsdCm, 1, 0.1)}
          {field('angle', t('Line direction (°)'), m.settings.angle)}
          {field('front', t('Front overlap (%)'), m.settings.front, 100)}
          {field('side', t('Side overlap (%)'), m.settings.side, 100)}
          {apps.length > 1 && (
            <label className="col-span-2 grid gap-0.5 max-[500px]:col-span-1">{t('Flight app')}
              <select value={(adv.app as string) ?? m.app} onChange={(e) => setAdv((a) => ({ ...a, app: e.target.value }))}>
                {apps.map((a) => <option key={a} value={a}>{{ pilot2: 'DJI Pilot 2', dji_fly: 'DJI Fly', mavlink: 'QGroundControl', litchi: 'Litchi' }[a]}</option>)}
              </select></label>
          )}
          <small className="col-span-2 text-mute max-[500px]:col-span-1">{t('Empty fields keep the recommendation. Change a value, then generate the mission again.')}</small>
          {touched && <button className="justify-self-start" onClick={() => setAdv(() => ({}))}>{t('Back to the recommendation')}</button>}
        </div>
      )}
    </section>
  )
}

function Zones({ title, hint, items, add, remove, label }: { title: string; hint: string; items: GeoJSON.Feature[]; add: () => void; remove: (i: number) => void; label: (i: number) => string }) {
  const { t } = useT()
  return (
    <div className="grid gap-1">
      <div className="flex items-center gap-1"><b className="font-semibold">{title}</b><Info>{hint}</Info><span className="flex-1" /><button className="small" onClick={add}>{t('Add on the map')}</button></div>
      {items.length > 0 && <ul className="m-0 grid list-none gap-0.5 p-0">{items.map((_, i) => <li key={i} className="flex items-center gap-2">{label(i)}<button className="link small" onClick={() => remove(i)}>{t('Remove')}</button></li>)}</ul>}
    </div>
  )
}

const Toggle = ({ on, set, label }: { on: boolean; set: (v: boolean) => void; label: string }) => (
  <li><label className="flex items-center gap-2"><input type="checkbox" checked={on} onChange={(e) => set(e.target.checked)} />{label}</label></li>
)
const Stat = ({ icon, v, l, c }: { icon: ReactNode; v: ReactNode; l: string; c?: string }) => (
  <span className="flex items-center gap-1.5 rounded-lg bg-card px-2.5 py-1 text-body shadow-card"><span style={{ color: c ?? BLUE }}>{icon}</span><b dir="ltr" style={c ? { color: c } : undefined}>{v}</b><span className="text-mute">{l}</span></span>
)
const Empty = ({ go, t }: { go: () => void; t: T }) => (
  <div className={`${card} grid gap-2 p-4 text-body`}><p className="m-0">{t('No mission yet: choose the drone and the survey, then generate the mission.')}</p><button className="justify-self-start" onClick={go}>{t('Go to the survey')}</button></div>
)
const Stale = ({ run, busy, t }: { run: () => void; busy: boolean; t: T }) => (
  <div className={`${card} flex items-center gap-2 border-warn px-3 py-2 text-body`}><CircleAlert size={16} className="text-warn" />{t('You changed something: this mission is out of date.')}<span className="flex-1" /><button className="primary small" onClick={run} disabled={busy}>{busy ? t('Planning…') : t('Recalculate')}</button></div>
)

/** Site & Drone after the build: the photos were checked and handed off, the digital twin is ready. */
function BuiltCard({ name, photos, onOpen }: { name: string; photos: number; onOpen: () => void }) {
  const { t } = useT()
  return (
    <div className="grid gap-1.5 rounded-xl border border-solid border-good/40 bg-good/10 p-3 text-body">
      <b className="flex items-center gap-1.5 text-good"><CheckCircle2 size={16} />{t('Digital Twin built: {n}', { n: name })}</b>
      <span className="text-meta text-mute">{t('{n} photos checked and handed off. To start another site, click New analysis.', { n: photos })}</span>
      <button className="primary justify-self-start" onClick={onOpen}>{t('Open the Digital Twin')}</button>
    </div>
  )
}
