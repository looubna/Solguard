import L from './leafletGlobal'
import 'leaflet/dist/leaflet.css'
import { Suspense, lazy, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  Area, AreaChart, Cell, Line, LineChart, Pie, PieChart, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import {
  ChevronUp, Bell, BellRing, Box, Cctv, ChartColumn, ChevronRight, CircleCheck, Clock, Cuboid, FileText, Flame,
  Info, ListChecks, Map as MapIcon, MapPin, Maximize2, PieChart as PieIcon, Play, Radio,
  Smartphone, Sun, Thermometer, TriangleAlert, Users, Watch, Workflow as FlowIcon, ChartLine, UserRound,
} from 'lucide-react'
import { useAccount } from './account'
import { api, type Analysis, type NowStatus, type WorkerRow, type WorkloadView } from './api'
import { instructionShort, instructionText } from './Assessment'
import { CAT_COLOR, CAT_LABEL, LEGENDS, LEVEL_COLOR, category } from './colors'
import { useCrew, useInterval } from './hooks'
import { t as tr } from './i18n'
import { engineText, siteName, useT } from './lang'
import { ErrorBoundary } from './ui'
import { alertLog } from './WorkerBoard'
import { Avatar, hhmm } from './WorkerPages'
import { WristbandLink } from './Wristband'
import type { Page } from './Sidebar'
import { BLUE, Card, Delta, Empty, GREEN, Kpi, ORANGE, RED, SKY, VIOLET, ViewAll, card, lvColor, onColor } from './kit'

const Heat3D = lazy(() => import('./Heat3D').then((m) => ({ default: m.Heat3D })))

type MapField = 'tmrt' | 'wbgt' | 'shade'
const FRESH_MS = 2 * 3600e3
const todayIso = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}` }
/** "Open" alert: a worker with an instruction now (level 1 or more) that nobody has handled yet. Also counted on the menu. */
export const openAlerts = (rows: WorkerRow[]) =>
  rows.filter((w) => w.signal !== 'off' && w.level >= 1 && w.plan?.escalation.state !== 'handled').length

/** The first picture that loads (worker photo, then camera picture), else the fallback. */
function Picture({ srcs, fallback }: { srcs: (string | null)[]; fallback: ReactNode }) {
  const list = srcs.filter((s): s is string => !!s)
  const [i, setI] = useState(0)
  useEffect(() => setI(0), [list.join('|')])  // eslint-disable-line react-hooks/exhaustive-deps
  return i < list.length ? <img src={list[i]} alt="" onError={() => setI(i + 1)} className="h-full w-full object-cover" /> : <>{fallback}</>
}

/** The Overview (page 1 of the menu), after the reference design (Desktop/Project/dashbord.pdf): the site's heat,
 * the crew and the ATRiUM chain on one screen. Only real data: a panel with nothing to show says so. Health values
 * (heart rate, core temperature) only in the medical view; supervisors see instructions. */
export function Overview({ a, now, go, onZone }: { a: Analysis; now: NowStatus | null; go: (p: Page) => void; onZone: (id: number) => void }) {
  const { t } = useT()
  const { can } = useAccount()
  const medical = can('health', a.id)
  const { data, measures: m } = useCrew(a.id, medical)
  const rows = useMemo(() => (data?.workers ?? []).filter((w) => w.signal !== 'off'), [data])
  const byLevel = useMemo(() => [...rows].sort((x, y) => y.level - x.level || (x.name ?? x.id).localeCompare(y.name ?? y.id)), [rows])
  const top = byLevel[0]
  const log = useMemo(() => alertLog(rows), [rows])
  const [tmrt, setTmrt] = useState<{ time: string; mean: number; max: number }[] | null>(null)
  const [wl, setWl] = useState<WorkloadView | null>(null)
  useEffect(() => {
    setTmrt(null); setWl(null)
    api.tmrtSeries(a.id).then(setTmrt, () => setTmrt([]))
    api.workload(a.id).then(setWl, () => setWl(null))
  }, [a.id])
  useInterval(() => { api.workload(a.id).then(setWl, () => undefined) }, 60000)

  // the hour shown: the live run when fresh, else this clock hour on today's forecast, else the day's peak
  const live = now?.result && Date.now() - new Date(now.result.time).getTime() < FRESH_MS ? now.result : null
  const clockHour = `${String(new Date().getHours()).padStart(2, '0')}:00`
  const hourNow = a.date === todayIso() && a.series.some((s) => s.time === clockHour) ? clockHour : a.summary.peakTime
  const k = a.series.findIndex((s) => s.time === hourNow)
  const wbgtNow = live?.wbgtMax ?? a.series[k]?.max ?? a.summary.peakWbgt
  const wbgtBefore = !live && k > 0 ? a.series[k - 1].max : null
  const tmrtPeak = tmrt?.length ? tmrt.reduce((b, x) => (x.max > b.max ? x : b)) : null
  const stop = rows.filter((w) => w.level >= 2)
  const byHour = data?.crew.byHour ?? []
  const workersBefore = byHour.length > 1 ? byHour[byHour.length - 2].workers : null
  const cell = a.grid?.transform?.[0]

  return (
    <div className="sg-enter grid min-h-0 flex-1 content-start gap-2.5 overflow-auto bg-bg p-2.5">
      <div className="grid grid-cols-6 gap-2.5 max-[1300px]:grid-cols-3">
        <Kpi icon={<Thermometer size={34} strokeWidth={1.6} />} color={RED} label={live ? t('Site WBGT now (measured)') : t('Site WBGT at {t}', { t: hourNow })}
          value={wbgtNow.toFixed(1)} unit="°C" delta={wbgtBefore != null ? <Delta v={+(wbgtNow - wbgtBefore).toFixed(1)} hot /> : undefined}
          sub={CAT_LABEL[category(wbgtNow)]} />
        <Kpi icon={<Sun size={36} strokeWidth={1.6} />} color="#facc15" label={t('Peak Tmrt')} value={tmrtPeak ? tmrtPeak.max.toFixed(1) : '–'} unit={tmrtPeak ? '°C' : undefined}
          sub={tmrtPeak ? t('at {t}, in the sun', { t: tmrtPeak.time }) : tmrt ? t('no data yet') : t('Loading…')} />
        <Kpi icon={<Users size={34} strokeWidth={1.6} />} color={BLUE} label={t('Workers monitored')} value={data === undefined ? '…' : rows.length}
          delta={workersBefore != null ? <Delta v={rows.length - workersBefore} /> : undefined}
          sub={data?.notConnected?.length ? t('{n} registered, not connected', { n: data.notConnected.length }) : data === null ? t('no wristband data yet') : undefined} />
        <Kpi icon={<TriangleAlert size={34} strokeWidth={1.6} />} color={RED} label={t('Told to stop now')} value={data === undefined ? '…' : stop.length}
          sub={stop.some((w) => w.level >= 3) ? t('{n} emergency', { n: stop.filter((w) => w.level >= 3).length }) : undefined} />
        <Kpi icon={<Bell size={34} strokeWidth={1.6} />} color={SKY} label={t('Open alerts')} value={data === undefined ? '…' : openAlerts(rows)}
          sub={m ? t('{n} today', { n: m.alertsIssued.watch + m.alertsIssued.act + m.alertsIssued.urgent }) : undefined} />
        <Kpi icon={<Cuboid size={34} strokeWidth={1.6} />} color="#22d3ee" label={t('Site model resolution')} value={cell ? (cell < 1 ? cell.toFixed(2) : cell.toFixed(0)) : '–'}
          unit={cell ? ` ${t('m grid')}` : undefined} sub={t('{n} hours simulated', { n: a.times.length })} />
      </div>

      <div className="grid grid-cols-[minmax(0,4.36fr)_minmax(250px,1fr)] gap-2.5 max-[1000px]:grid-cols-1">
        <Twin a={a} rows={rows} hourNow={hourNow} live={live?.ranAt ?? null} onOpen={() => go('heat')} />
        <LiveOps a={a} rows={byLevel} log={log} top={top} loading={data === undefined} go={go} />
      </div>

      <Workflow a={a} rows={rows} top={top} wl={wl} m={m} medical={medical} />

      <div className="grid grid-cols-[418fr_570fr_325fr_300fr] gap-2.5 max-[1300px]:grid-cols-2">
        <Card title={t('Shift timeline: recent events')} icon={<ListChecks size={18} />} extra={<ViewAll onClick={() => go('alerts')} />}>
          <Timeline a={a} log={log} events={m?.log ?? []} live={live?.time ?? null} />
        </Card>
        <Card title={t('Site analytics')} icon={<ChartColumn size={18} />}
          extra={<span className="flex gap-3 text-meta text-ink/85"><span className="flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-full" style={{ background: '#f97316' }} />Tmrt</span><span className="flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-full" style={{ background: BLUE }} />WBGT</span></span>}>
          <SiteChart a={a} tmrt={tmrt ?? []} />
        </Card>
        <Card title={t('Worker exposure summary')} icon={<PieIcon size={18} />}>
          <ExposureRing rows={rows} />
        </Card>
        <LiveAlert a={a} w={top && top.level >= 1 ? top : null} wl={wl} medical={medical} go={go} />
      </div>

      <div className="grid grid-cols-[768fr_450fr_412fr] gap-2.5 max-[1300px]:grid-cols-1">
        <Card title={medical ? t('Wristband and camera: health fusion') : t('Wristband and camera: instruction over the day')} icon={<Watch size={18} />}>
          <BodyChart w={top ?? null} medical={medical} />
        </Card>
        <Card title={t('Hottest zones now')} icon={<Flame size={18} />} tone={RED}>
          <Zones a={a} w={top ?? null} onZone={onZone} />
        </Card>
        <Card title={t('Camera feed')} icon={<Cctv size={18} />} extra={<ViewAll onClick={() => go('workload')} />}>
          <CameraFeed a={a} wl={wl} rows={rows} />
        </Card>
      </div>

      <WristbandLink rows={byLevel} medical={medical} card={card} />

      <div className="grid grid-cols-[1148fr_500fr] gap-2.5 max-[1000px]:grid-cols-1">
        <Card title={t('WBGT and condition data')} icon={<Thermometer size={18} />}>
          <Conditions a={a} />
        </Card>
        <Card title={t('Quick actions')} icon={<Play size={18} />}>
          <div className="grid grid-cols-3 gap-2">
            {([[<Box key="b" size={18} />, t('View 3D model'), 'twin'], [<FileText key="f" size={18} />, t('Create report'), 'reports'], [<UserRound key="u" size={18} />, t('Worker records'), 'records'],
              [<ChartLine key="c" size={18} />, t('Run analysis'), 'site'], [<BellRing key="r" size={18} />, t('Manage alerts'), 'alerts'], [<MapPin key="m" size={18} />, t('View heat map'), 'heat']] as [ReactNode, string, Page][])
              .map(([ic, label, p]) => (
                <button key={p} onClick={() => go(p)}
                  className="flex h-11 items-center gap-2 rounded-lg border border-solid border-line bg-card2 px-2.5 text-start text-meta font-semibold leading-tight text-ink hover:border-accent">
                  <span className="flex text-sky">{ic}</span>{label}
                </button>
              ))}
          </div>
        </Card>
      </div>
      <p className="m-0 px-1 text-meta text-mute">{siteName(a.name)} · {a.date} · {t('Weather')}: {a.weatherSource}{live ? ` · ${t('Live: real measurements at {t}', { t: live.time.slice(11, 16) })}` : ''}</p>
    </div>
  )
}

/** The site's heat for one hour: the 3D site model with the heat draped over it (the reference's digital twin), or the
 * flat map with the workers' positions. */
function Twin({ a, rows, hourNow, live, onOpen }: { a: Analysis; rows: WorkerRow[]; hourNow: string; live: string | null; onOpen: () => void }) {
  const { t } = useT()
  const [field, setField] = useState<MapField>('tmrt')
  const [view, setView] = useState<'3d' | 'map'>('3d')
  const hours = a.times.map((x) => x.slice(11, 16))
  const [hour, setHour] = useState(hourNow)
  useEffect(() => setHour(hourNow), [a.id, hourNow])
  const useLive = !!live && hour === hourNow && field !== 'shade'
  const leg = LEGENDS[field]
  const lo = leg.stops[0][0], hi = leg.stops[leg.stops.length - 1][0]
  const ticks = field === 'tmrt' ? [70, 60, 50, 40, 30] : field === 'wbgt' ? [34, 31, 28, 25, 22] : []
  const seg = (on: boolean) => `h-8 border-0 px-3.5 text-body font-semibold ${on ? 'bg-accent text-white' : 'bg-transparent text-ink/80'}`
  return (
    <section className={`${card} flex h-[384px] flex-col overflow-hidden`}>
      <header className="flex flex-wrap items-center gap-2 px-3.5 py-2">
        <MapPin size={20} className="text-sky" />
        <b className="text-title font-semibold">{t('Site digital twin: heat map')}</b>
        <span className="flex-1" />
        <div className="flex overflow-hidden rounded-lg border border-solid border-line" role="tablist">
          {(['tmrt', 'wbgt', 'shade'] as MapField[]).map((f) => (
            <button key={f} role="tab" aria-selected={field === f} onClick={() => setField(f)} className={`${seg(field === f)} rounded-none`}>
              {f === 'tmrt' ? 'Tmrt' : f === 'wbgt' ? 'WBGT' : t('Shade')}</button>
          ))}
        </div>
        <label className="flex h-8 items-center gap-1.5 rounded-lg border border-solid border-line px-2">
          <Clock size={16} className="text-mute" />
          <select value={hour} onChange={(e) => setHour(e.target.value)} aria-label={t('Hour')} className="border-0 bg-transparent p-0 text-body font-semibold text-ink">
            {hours.map((h) => <option key={h} value={h}>{h}{h === hourNow && live ? ` · ${t('live')}` : ''}</option>)}
          </select>
        </label>
        <div className="flex overflow-hidden rounded-lg border border-solid border-line">
          <button onClick={() => setView('3d')} className={`${seg(view === '3d')} rounded-none`} title={t('3D view')}><Box size={15} /></button>
          <button onClick={() => setView('map')} className={`${seg(view === 'map')} rounded-none`} title={t('Heat map')}><MapIcon size={15} /></button>
        </div>
        <button onClick={onOpen} title={t('Open full map')} aria-label={t('Open full map')} className="grid h-8 w-8 place-items-center rounded-lg border border-solid border-line bg-transparent p-0 text-ink"><Maximize2 size={15} /></button>
      </header>
      <div className="relative min-h-0 flex-1 bg-[#0b1220]">
        {view === '3d' ? (
          <div className="ov-3d absolute inset-0">
            <ErrorBoundary name={t('3D view')} key={a.id}>
              <Suspense fallback={<p className="m-3 text-mute">{t('Loading the 3D viewer…')}</p>}>
                <Heat3D id={a.id} title={siteName(a.name)} field={field} hour={useLive ? null : hour} live={useLive ? live : null}
                  zones={a.zones} cool={a.coolAreas ?? []} drape bare close wheelGuard />
              </Suspense>
            </ErrorBoundary>
          </div>
        ) : <FlatMap a={a} rows={rows} field={field} hour={hour} live={useLive ? live : null} />}
        {field !== 'shade' ? (
          <div className="pointer-events-none absolute start-3 top-3 z-[600] rounded-lg border border-solid border-line bg-[rgba(8,20,43,.88)] px-3 py-2 text-white">
            <b className="mb-1.5 block text-body">{field === 'tmrt' ? 'Tmrt' : 'WBGT'} (°C)</b>
            <div className="flex gap-2">
              <i className="block h-[150px] w-3.5 rounded" style={{ background: `linear-gradient(to top, ${leg.stops.map(([v, c]) => `${c} ${((v - lo) / (hi - lo)) * 100}%`).join(',')})` }} />
              <span className="flex flex-col justify-between text-meta font-semibold">{ticks.map((v, i) => <span key={v}>{v}{i === 0 ? '+' : ''}</span>)}</span>
            </div>
          </div>
        ) : (
          <div className="pointer-events-none absolute start-3 top-3 z-[600] grid gap-1 rounded-lg bg-[rgba(8,20,43,.88)] px-3 py-2 text-meta text-white">
            <span className="flex items-center gap-2"><i className="h-3 w-3 rounded-sm bg-[#f6e7c4]" />{t('Sun')}</span>
            <span className="flex items-center gap-2"><i className="h-3 w-3 rounded-sm bg-[#3c4352]" />{t('Shade')}</span>
          </div>
        )}
      </div>
    </section>
  )
}

function FlatMap({ a, rows, field, hour, live }: { a: Analysis; rows: WorkerRow[]; field: MapField; hour: string; live: string | null }) {
  const { t } = useT()
  const el = useRef<HTMLDivElement>(null)
  const map = useRef<L.Map | null>(null)
  const layers = useRef<{ heat?: L.ImageOverlay; marks?: L.LayerGroup; ortho?: L.ImageOverlay }>({})
  useEffect(() => {
    const mp = L.map(el.current!, { zoomControl: false, attributionControl: false, maxZoom: 21, scrollWheelZoom: false })
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', { maxZoom: 21, maxNativeZoom: 19 }).addTo(mp)
    L.control.zoom({ position: 'bottomright' }).addTo(mp)
    L.control.scale({ imperial: false, position: 'bottomleft' }).addTo(mp)
    mp.createPane('ortho').style.zIndex = '350'
    mp.createPane('heat').style.zIndex = '360'
    map.current = mp
    const ro = new ResizeObserver(() => mp.invalidateSize())
    ro.observe(el.current!)
    return () => { ro.disconnect(); mp.remove(); map.current = null }
  }, [])
  useEffect(() => {
    const mp = map.current!
    let gone = false
    layers.current.ortho?.remove()
    mp.fitBounds(L.geoJSON(a.boundary).getBounds(), { padding: [16, 16] })
    api.orthoBounds(a.id).then((b) => { if (!gone) layers.current.ortho = L.imageOverlay(api.orthoUrl(a.id), b, { pane: 'ortho', interactive: false }).addTo(mp) }).catch(() => undefined)
    return () => { gone = true }
  }, [a.id])
  useEffect(() => {
    const mp = map.current!
    const u = live ? api.nowLayerUrl(a.id, field, live) : api.layerUrl(a.id, field, hour)
    const old = layers.current.heat
    const next = L.imageOverlay(u, a.bounds, { pane: 'heat', opacity: field === 'shade' ? 1 : 0.8, className: 'pixelated', interactive: false })
    const drop = () => old && old !== next && old.remove()
    next.once('load', drop); next.once('error', drop)
    next.addTo(mp)
    layers.current.heat = next
  }, [a.id, field, hour, live])
  useEffect(() => {
    const mp = map.current!
    layers.current.marks?.remove()
    const g = L.layerGroup()
    const tag = (cls: string, html: string) => L.divIcon({ className: `ov-tag ${cls}`, html: `<span>${html}</span>`, iconSize: undefined })
    for (const z of a.zones.filter((z) => z.category >= 2)) {
      L.polygon(z.ring.map(([lng, lat]) => [lat, lng] as [number, number]), { color: RED, weight: 2, dashArray: '5 4', fillOpacity: 0.12, interactive: false }).addTo(g)
      L.marker([z.centroid.lat, z.centroid.lng], { icon: tag('hot', `⚠ ${engineText(z.label)}`), interactive: false }).addTo(g)
    }
    for (const c of (a.coolAreas ?? []).slice(0, 3)) L.marker([c.centroid.lat, c.centroid.lng], { icon: tag('cool', `● ${t('Shaded area')}`), interactive: false }).addTo(g)
    for (const w of rows.filter((w) => w.position)) {
      const p = w.position!
      L.circleMarker([p.lat, p.lon], { radius: 7, color: '#fff', weight: 2, fillColor: LEVEL_COLOR[w.level], fillOpacity: 1 }).addTo(g)
      if (w.level >= 1) L.marker([p.lat, p.lon], { icon: tag('worker', `👤 ${w.name ?? w.id}`), interactive: false }).addTo(g)
    }
    g.addTo(mp)
    layers.current.marks = g
  }, [a.id, a.zones, a.coolAreas, rows, t])
  return <div ref={el} className="absolute inset-0" />
}

function LiveOps({ a, rows, log, top, loading, go }: { a: Analysis; rows: WorkerRow[]; log: ReturnType<typeof alertLog>; top?: WorkerRow; loading: boolean; go: (p: Page) => void }) {
  const { t, lang } = useT()
  const say = (w: WorkerRow) => instructionShort(w, lang) ?? tr(lang, `level.${w.level}`)
  const reco = top && top.level >= 1 && top.plan?.supervisor[0]
    ? instructionText(top, lang) ?? tr(lang, `pl.${top.plan.supervisor[0].key}`, top.plan.supervisor[0].params)
    : a.controls[0] ? `${engineText(a.controls[0].title)}: ${engineText(a.controls[0].effect)}` : null
  return (
    <Card title={t('Live operations')} icon={<Radio size={18} />} tone={GREEN} className="h-[384px]" bodyClass="flex flex-col gap-2.5 overflow-hidden">
      <div>
        <div className="mb-1.5 flex items-center justify-between"><b className="text-body">{t('Worker risk status')}</b><ViewAll onClick={() => go('alerts')} /></div>
        {loading ? <Empty>{t('Loading…')}</Empty> : !rows.length ? <Empty>{t('No wristband data yet.')}</Empty> : (
          <ul className="m-0 grid list-none gap-2 p-0">
            {rows.slice(0, 3).map((w) => (
              <li key={w.id} className="flex min-w-0 items-start gap-2 text-body">
                <Avatar aid={a.id} m={{ id: w.id, name: w.name, photo: w.photo }} level={w.level} cls="!h-7 !w-7 !text-cap flex-none" />
                <span className="grid min-w-0 flex-1 gap-0.5">
                  <span className="flex min-w-0 items-baseline gap-2">
                    <b className="min-w-0 flex-1 truncate font-semibold">{w.name ?? w.id}</b>
                    {w.exposure?.wbgt != null && <span className="flex-none text-meta font-semibold text-mute" title={t('WBGT where the worker is')}>{w.exposure.wbgt.toFixed(1)}°C</span>}
                  </span>
                  <span className="justify-self-start rounded-md px-2 py-0.5 text-cap font-bold leading-snug" style={{ background: lvColor(w.level), color: onColor(lvColor(w.level)) }}>{say(w)}</span>
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
      <div>
        <div className="mb-1.5 flex items-center justify-between"><b className="text-body">{t('Recent alerts')}</b><ViewAll onClick={() => go('alerts')} /></div>
        {!log.length ? <Empty>{t('No alert today.')}</Empty> : (
          <ul className="m-0 grid list-none gap-2 p-0">
            {log.slice(0, 2).map((e, i) => (
              <li key={i} className="flex min-w-0 items-start gap-2 text-meta">
                <span className="grid h-6 w-6 flex-none place-items-center rounded-full" style={{ background: `${e.nosignal ? BLUE : lvColor(e.level)}26`, color: e.nosignal ? BLUE : lvColor(e.level) }}>
                  {e.nosignal ? <Info size={14} /> : e.level >= 2 ? <TriangleAlert size={14} /> : <Bell size={13} />}
                </span>
                <span className="grid min-w-0 flex-1 leading-tight">
                  <b className="truncate font-semibold">{e.nosignal ? t('No signal') : tr(lang, `level.${e.level}`)}</b>
                  <small className="truncate text-mute">{e.w.name ?? e.w.id}</small>
                </span>
                <small className="text-mute">{hhmm(e.t)}</small>
              </li>
            ))}
          </ul>
        )}
      </div>
      <span className="flex-1" />
      {reco && (
        <button onClick={() => go(top && top.level >= 1 ? 'alerts' : 'heat')}
          className="flex items-center gap-2.5 rounded-lg border border-solid border-[rgba(34,197,94,.45)] bg-[rgba(34,197,94,.12)] p-2.5 text-start">
          <CircleCheck size={26} className="flex-none text-good" />
          <span className="grid min-w-0 leading-snug"><b className="text-body text-good">{t('Recommended action')}</b><small className="line-clamp-2 text-meta text-ink/85" title={reco}>{reco}</small></span>
          <ChevronRight size={18} className="flex-none text-good" />
        </button>
      )}
    </Card>
  )
}

/** The ATRiUM chain (Steps 0-8 of docs/ATRiUM-workflow-explained.excalidraw) with what each step says now. */
function Workflow({ a, rows, top, wl, m, medical }: {
  a: Analysis; rows: WorkerRow[]; top?: WorkerRow; wl: WorkloadView | null; m: ReturnType<typeof useCrew>['measures']; medical: boolean
}) {
  const { t, lang } = useT()
  const n = rows.length, none = !n
  const camSeen = rows.filter((w) => w.workload?.source === 'camera').length
  const maxHot = Math.max(0, ...rows.map((w) => w.exposure?.minutesHot ?? 0))
  const shortRest = rows.filter((w) => w.exposure?.recovery === 'short' || w.exposure?.recovery === 'insufficient').length
  const strain = rows.filter((w) => (w.strainLevel ?? 0) >= 1).length
  const coreMax = medical ? Math.max(0, ...rows.map((w) => w.measurements?.coreC ?? 0)) : 0
  const lowQ = rows.filter((w) => w.physio?.quality.status === 'poor' || w.signal === 'lost').length
  const used = rows.filter((w) => w.acclim?.acclimatized).length
  const worst = rows.reduce((b, w) => Math.max(b, w.level), 0)
  const waiting = rows.filter((w) => w.plan?.escalation.state === 'waiting' || w.plan?.escalation.state === 'escalated').length
  const conf = top?.assessment?.confidence
  type S = { title: string; color: string; media: ReactNode; lines: string[]; state: 'ok' | 'idle' | 'warn'; done?: string }
  const ico = (node: ReactNode, c: string) => <span className="grid h-full place-items-center" style={{ color: c }}>{node}</span>
  // illustrations from Desktop/Project/dash-images (web/public/workflow): what the step does, not live values
  const art = (name: string, pos: string) => (
    <img src={`/workflow/${name}.jpg`} alt="" title={t('Illustration, not live data')} loading="lazy" className="h-full w-full object-cover" style={{ objectPosition: pos }} />
  )
  const noW = [t('No worker yet')]
  const steps: S[] = [
    { title: t('Site heat map'), color: BLUE, state: 'ok', media: art('drone', '55% 70%'),
      lines: [t('3D model from the drone (WebODM)'), t('{c} m WBGT, Tmrt, shade', { c: (a.grid?.transform?.[0] ?? 1).toFixed(0) })] },
    { title: t('Workload & activity'), color: SKY, state: none ? 'idle' : camSeen ? 'ok' : 'warn',
      media: art('activity', '30% 40%'),
      lines: none ? noW : [t('Seen by a camera: {n} of {m}', { n: camSeen, m: n }), t('{n} cameras', { n: wl?.cameras.length ?? 0 })] },
    { title: t('Exposure & recovery'), color: BLUE, state: none ? 'idle' : shortRest ? 'warn' : 'ok', media: art('exposure', '50% 40%'),
      lines: none ? noW : [t('Exposure: {n} min', { n: maxHot }), shortRest ? t('Cool break too short: {n}', { n: shortRest }) : t('Recovery: OK')] },
    { title: t('Heat strain (core temp.)'), color: VIOLET, state: none ? 'idle' : strain ? 'warn' : 'ok', media: art('strain', '50% 50%'),
      lines: none ? noW : medical && coreMax ? [t('Core temp: {c} °C', { c: coreMax.toFixed(1) }), t('Body heating up: {n}', { n: strain })] : [t('Body heating up: {n}', { n: strain })] },
    { title: t('Body signs / physiology'), color: GREEN, state: none ? 'idle' : lowQ ? 'warn' : 'ok', media: art('body', '50% 50%'),
      lines: none ? noW : [t('Symptoms today: {n}', { n: m?.symptoms ?? 0 }), lowQ ? t('Wristband unreliable: {n}', { n: lowQ }) : t('Status: normal')] },
    { title: t('Acclimatization'), color: BLUE, state: none ? 'idle' : 'ok', media: art('acclim', '25% 35%'),
      lines: none ? noW : [t('Used to the heat: {n} of {m}', { n: used, m: n }), t('Stricter limit (RAL): {n}', { n: n - used })] },
    { title: t('Heat-risk engine'), color: ORANGE, state: none ? 'idle' : worst >= 2 ? 'warn' : 'ok', media: null, lines: [] },
    { title: t('Instructions & escalation'), color: SKY, state: none ? 'idle' : waiting ? 'warn' : 'ok', media: art('alert', '50% 62%'),
      lines: none ? noW : [t('Waiting for "Done": {n}', { n: waiting }), t('Escalated today: {n}', { n: m?.escalations ?? 0 })], done: t('Action sent') },
    { title: t('Screens & records'), color: BLUE, state: m ? 'ok' : 'idle', media: ico(<Smartphone size={36} />, SKY),
      lines: [t('Events recorded today: {n}', { n: m?.events ?? 0 }), t('Shift log saved')] },
  ]
  const engineTone = none ? '#64748b' : lvColor(worst)
  return (
    <section className={`${card} px-3.5 pb-2 pt-2.5`}>
      <header className="mb-2 flex items-center gap-2">
        <FlowIcon size={18} className="text-sky" /><b className="text-title font-semibold">{t('SOLGUARD workflow: from data to action')}</b><span className="flex-1" />
        <span className="flex items-center gap-1.5 rounded-full bg-good/15 px-2.5 py-1 text-meta font-semibold text-good"><CircleCheck size={13} />{t('Real-time processing')}</span>
      </header>
      <div className="relative pb-6">
        <ol className="m-0 grid list-none grid-cols-9 gap-4 p-0 max-[1300px]:grid-cols-5 max-[800px]:grid-cols-3">
          {steps.map((s, i) => i === 6 ? (
            <li key={i} className="relative flex flex-col items-center gap-1 rounded-lg border-2 border-solid p-2 text-center"
              style={{ borderColor: engineTone, background: `linear-gradient(180deg, ${engineTone}55, ${engineTone}22)`, boxShadow: `0 0 18px ${engineTone}55` }}>
              <div className="flex w-full items-center gap-1.5 text-start"><Num n={6} c={engineTone} /><b className="text-meta leading-tight">{s.title}</b></div>
              <div className="mt-1 h-[66px] w-full overflow-hidden rounded-md">{art('engine', '50% 50%')}</div>
              <b className={`text-h font-bold leading-tight ${none ? '' : 'text-[#9a3412] dark:text-[#fde68a]'}`}>{none ? t('No worker yet') : tr(lang, `level.${worst}`)}</b>
              {!none && <span className="text-meta text-ink/90">{t('Workers told to stop now')}: {rows.filter((w) => w.level >= 2).length}</span>}
              {conf != null && <span className="text-meta text-ink/90">{t('Confidence: {p}%', { p: Math.round(conf * 100) })}</span>}
              <Arrow />
            </li>
          ) : (
            <li key={i} className="relative flex min-w-0 flex-col gap-1.5 rounded-lg border border-solid border-line bg-card2 p-2">
              <div className="flex items-start gap-1.5">
                <Num n={i} c={s.color} /><b className="min-w-0 flex-1 hyphens-auto text-meta leading-tight [overflow-wrap:anywhere]">{s.title}</b>
                {s.state === 'ok' && <CircleCheck size={15} className="flex-none text-good" />}
              </div>
              <div className="h-[66px] overflow-hidden rounded-md bg-bg/60">{s.media}</div>
              <ul className="m-0 grid list-none gap-0.5 p-0 text-cap leading-snug text-ink/85">{s.lines.map((l, j) => <li key={j} className="line-clamp-2">• {l}</li>)}</ul>
              <span className={`mt-auto flex h-6 items-center justify-center gap-1 rounded-md text-meta font-semibold ${s.state === 'ok' ? 'bg-good/15 text-good' : s.state === 'warn' ? 'bg-warn/15 text-warn' : 'bg-bg/60 text-mute'}`}>
                {s.state === 'ok' ? <>{s.done ?? t('Running')} <CircleCheck size={12} /></> : s.state === 'warn' ? t('Needs attention') : t('No data yet')}
              </span>
              {i < steps.length - 1 && <Arrow />}
            </li>
          ))}
        </ol>
        {/* feedback: "Done" / "Worker fine" from the screens goes back to the engine (the reference's loop arrow) */}
        <div className="pointer-events-none absolute bottom-1 h-5 rounded-b-xl border-2 border-t-0 border-solid border-sky/70 max-[1300px]:hidden"
          style={{ left: `${(6.5 / 9) * 100}%`, right: `${(0.5 / 9) * 100}%` }}>
          <ChevronUp size={14} strokeWidth={2.5} className="absolute -left-[7px] -top-[9px] text-sky" aria-hidden />
          <span className="absolute -bottom-[18px] left-1/2 -translate-x-1/2 whitespace-nowrap text-cap text-mute">{t('"Done" and "Worker fine" go back to the engine')}</span>
        </div>
      </div>
    </section>
  )
}

const Num = ({ n, c }: { n: number; c: string }) => (
  <span className="grid h-[20px] w-[20px] flex-none place-items-center rounded-full text-cap font-bold" style={{ background: c, color: onColor(c) }}>{n}</span>
)
const Arrow = () => <span aria-hidden className="absolute -end-[15px] top-1/2 -translate-y-1/2 text-mute max-[1300px]:hidden rtl:rotate-180"><ChevronRight size={14} /></span>

function Timeline({ a, log, events, live }: { a: Analysis; log: ReturnType<typeof alertLog>; events: { at: string; worker: string; kind: string; minutes: number | null }[]; live: string | null }) {
  const { t, lang } = useT()
  const items = [
    ...log.map((e) => ({ at: e.t, tone: e.nosignal ? BLUE : lvColor(e.level), text: e.nosignal ? t('{w}: no signal', { w: e.w.name ?? e.w.id }) : `${e.w.name ?? e.w.id}: ${tr(lang, `level.${e.level}`)}` })),
    ...events.map((e) => ({ at: e.at, tone: GREEN, text: `${e.worker}: ${tr(lang, `ev.${e.kind}`)}` })),
    ...(live ? [{ at: live, tone: SKY, text: t('Live heat map updated from the weather station') }] : []),
  ].sort((x, y) => y.at.localeCompare(x.at)).slice(0, 4)
  if (!items.length) return <Empty>{t('No event yet today.')} {a.alerts[0] ? t('Forecast: first heat alert at {t}', { t: a.alerts[0].time.length > 5 ? a.alerts[0].time.slice(11, 16) : a.alerts[0].time }) : ''}</Empty>
  return (
    <ul className="m-0 grid list-none gap-2.5 p-0">
      {items.map((x, i) => (
        <li key={i} className="grid grid-cols-[14px_42px_1fr] items-center gap-2 text-body">
          <i className="h-3 w-3 rounded-full border-[3px] border-solid" style={{ borderColor: x.tone }} />
          <span className="text-ink/80">{x.at.slice(11, 16)}</span><span className="truncate">{x.text}</span>
        </li>
      ))}
    </ul>
  )
}

const axis = { fontSize: 11, fill: 'var(--muted)' }

function SiteChart({ a, tmrt }: { a: Analysis; tmrt: { time: string; mean: number; max: number }[] }) {
  const byT = new Map(tmrt.map((x) => [x.time, x]))
  const d = a.series.map((s) => ({ time: `${s.time.slice(0, 2)}h`, wbgt: s.max, tmrt: byT.get(s.time)?.max ?? null }))
  return (
    <ResponsiveContainer width="100%" height={140}>
      <LineChart data={d} margin={{ top: 6, right: 6, left: -22, bottom: 0 }}>
        <XAxis dataKey="time" tick={axis} interval={1} axisLine={false} tickLine={false} />
        <YAxis tick={axis} axisLine={false} tickLine={false} />
        <Tooltip formatter={(v: number) => `${v} °C`} contentStyle={{ background: 'var(--card)', border: '1px solid var(--line)' }} />
        <Line type="monotone" dataKey="tmrt" name="Tmrt" stroke="#f97316" strokeWidth={2.5} dot={false} />
        <Line type="monotone" dataKey="wbgt" name="WBGT" stroke={BLUE} strokeWidth={2.5} dot={false} />
      </LineChart>
    </ResponsiveContainer>
  )
}

/** Workers by the NIOSH heat category where they are now (Agent 2). */
function ExposureRing({ rows }: { rows: WorkerRow[] }) {
  const { t } = useT()
  const known = rows.filter((w) => w.exposure?.wbgt != null)
  if (!known.length) return <Empty>{t('No worker position yet.')}</Empty>
  const groups = [
    { name: t('Low'), n: known.filter((w) => w.exposure!.category <= 0).length, c: GREEN },
    { name: t('Moderate'), n: known.filter((w) => w.exposure!.category >= 1 && w.exposure!.category <= 2).length, c: '#eab308' },
    { name: t('High'), n: known.filter((w) => w.exposure!.category >= 3).length, c: '#f97316' },
  ]
  const pct = (x: number) => Math.round((100 * x) / known.length)
  return (
    <div className="grid grid-cols-[120px_1fr] items-center gap-3">
      <div className="relative h-[120px]">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart><Pie data={groups} dataKey="n" innerRadius={40} outerRadius={56} startAngle={90} endAngle={-270} stroke="none">
            {groups.map((g) => <Cell key={g.name} fill={g.c} />)}</Pie></PieChart>
        </ResponsiveContainer>
        <b className="absolute inset-0 grid place-items-center text-num font-bold [font-stretch:88%]" title={t('in heat')}>{100 - pct(groups[0].n)}%</b>
      </div>
      <ul className="m-0 grid list-none gap-2.5 p-0 text-body">
        {groups.map((g) => <li key={g.name} className="flex items-center gap-2"><i className="h-2.5 w-2.5 rounded-full" style={{ background: g.c }} />{g.name}<b className="ms-auto">{pct(g.n)}%</b></li>)}
      </ul>
    </div>
  )
}

function LiveAlert({ a, w, wl, medical, go }: { a: Analysis; w: WorkerRow | null; wl: WorkloadView | null; medical: boolean; go: (p: Page) => void }) {
  const { t, lang } = useT()
  const cam = w?.workload?.track ? wl?.tracks.find((x) => x.track === w.workload!.track)?.camera : undefined
  const snap = cam && wl?.cameras.find((c) => c.camera === cam)?.snapshot
  const core = medical ? w?.measurements?.coreC : undefined
  return (
    <section className={`${card} flex flex-col gap-2 p-2.5`}>
      <header className="flex items-center gap-2">
        <b className="truncate text-body">{w ? t('{w}: live alert', { w: w.name ?? w.id }) : t('Live alert')}</b><span className="flex-1" />
        <span className="flex items-center gap-1 text-cap font-semibold text-good"><i className="h-2 w-2 rounded-full bg-good" />{t('Real time')}</span>
      </header>
      {!w ? <Empty>{t('No worker has an instruction now.')}</Empty> : (
        <>
          <div className="grid min-h-0 flex-1 grid-cols-2 gap-2">
            <div className="overflow-hidden rounded-md border-2 border-solid" style={{ borderColor: lvColor(w.level) }}>
              <Picture srcs={[w.photo ? api.crewPhotoUrl(a.id, w.id) : null, snap ? api.cameraSnapshotUrl(a.id, cam!, Math.floor(Date.now() / 60000)) : null]}
                fallback={<span className="grid h-full min-h-[90px] place-items-center bg-card2 text-mute"><UserRound size={34} /></span>} />
            </div>
            <div className="grid content-start gap-1 text-cap leading-tight">
              <div className="rounded-md border border-solid px-2 py-1.5" style={{ borderColor: `${lvColor(w.level)}aa`, background: `${lvColor(w.level)}22` }}>
                <span className="flex items-center gap-1 text-cap" style={{ color: lvColor(w.level) }}><Thermometer size={13} />{core != null ? t('Core temp') : t('WBGT here')}</span>
                <b className="text-h">{core != null ? `${core.toFixed(1)}°C` : w.exposure?.wbgt != null ? `${w.exposure.wbgt.toFixed(1)}°C` : '–'}</b>
              </div>
              <span className="text-mute">{t('Status')}</span><b style={{ color: lvColor(w.level) }}>{instructionShort(w, lang) ?? tr(lang, `level.${w.level}`)}</b>
              <span className="text-mute">{t('Last reading')}</span><b>{hhmm(w.last)}</b>
            </div>
          </div>
          <button onClick={() => go('alerts')} className="flex h-7 items-center justify-center gap-1.5 rounded-md border-0 bg-[#f59e0b] text-meta font-bold text-[#1f1300]">
            <Smartphone size={14} />{t('Open the instruction')}<ChevronRight size={14} />
          </button>
        </>
      )}
    </section>
  )
}

/** Medical view: heart rate and core temperature of the worker with the highest level; supervisor view: the level over the day. */
function BodyChart({ w, medical }: { w: WorkerRow | null; medical: boolean }) {
  const { t, lang } = useT()
  if (!w) return <Empty>{t('No wristband data yet.')}</Empty>
  const trend = w.measurements?.trend
  if (medical && trend?.length) {
    const d = trend.map((p) => ({ t: p.t.slice(11, 16), hr: p.hr, core: p.core }))
    const peak = d.reduce((b, x) => (x.hr > b.hr ? x : b), d[0])
    const hrAvg = Math.round(d.reduce((s, x) => s + x.hr, 0) / d.length)
    const cAvg = (d.reduce((s, x) => s + x.core, 0) / d.length).toFixed(1)
    return (
      <div className="grid h-full grid-cols-[110px_1fr] gap-2">
        <div className="grid content-around">
          <span className="grid text-body">{t('Heart rate')}<b className="text-num [font-stretch:88%]" style={{ color: RED }}>{d[d.length - 1].hr} bpm</b></span>
          <span className="grid text-body">{t('Core temp')}<b className="text-num [font-stretch:88%]" style={{ color: SKY }}>{d[d.length - 1].core.toFixed(1)}°C</b></span>
        </div>
        <div className="grid">
          <ResponsiveContainer width="100%" height={190}>
            <LineChart data={d} margin={{ top: 18, right: 8, left: -14, bottom: 0 }}>
              <XAxis dataKey="t" tick={axis} interval="preserveStartEnd" axisLine={false} tickLine={false} />
              <YAxis yAxisId="hr" tick={axis} domain={['auto', 'auto']} axisLine={false} tickLine={false} />
              <YAxis yAxisId="c" orientation="right" tick={axis} domain={['auto', 'auto']} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={{ background: 'var(--card)', border: '1px solid var(--line)' }} />
              <Line yAxisId="hr" type="monotone" dataKey="hr" name={t('Heart rate')} stroke={RED} strokeWidth={2.5} dot={false} />
              <Line yAxisId="c" type="monotone" dataKey="core" name={t('Core temp')} stroke={SKY} strokeWidth={2.5} dot={false} />
              <ReferenceDot yAxisId="hr" x={peak.t} y={peak.hr} r={4} fill={RED} stroke="#fff" label={{ value: `${peak.hr} bpm`, position: 'top', fill: 'var(--text)', fontSize: 11 }} />
            </LineChart>
          </ResponsiveContainer>
          <div className="flex justify-center gap-6 text-meta">
            <span className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rounded-full" style={{ background: RED }} />{t('Average heart rate {n} bpm', { n: hrAvg })}</span>
            <span className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rounded-full" style={{ background: SKY }} />{t('Average core {c} °C', { c: cAvg })}</span>
          </div>
        </div>
      </div>
    )
  }
  const d = w.series.map((s) => ({ t: s.t.slice(11, 16), level: s.level }))
  return (
    <div className="grid h-full grid-cols-[130px_1fr] gap-2">
      <div className="grid content-center gap-1">
        <span className="text-body">{w.name ?? w.id}</span>
        <b className="text-h leading-tight" style={{ color: lvColor(w.level) }}>{instructionShort(w, lang) ?? tr(lang, `level.${w.level}`)}</b>
        {!medical && <small className="text-cap text-mute">{t('Heart rate and core temperature: medical staff only')}</small>}
      </div>
      <ResponsiveContainer width="100%" height={190}>
        <AreaChart data={d} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
          <XAxis dataKey="t" tick={axis} interval="preserveStartEnd" axisLine={false} tickLine={false} />
          <YAxis tick={axis} domain={[0, 3]} ticks={[0, 1, 2, 3]} axisLine={false} tickLine={false} />
          <Tooltip formatter={(v: number) => tr(lang, `level.${v}`)} contentStyle={{ background: 'var(--card)', border: '1px solid var(--line)' }} />
          <Area type="stepAfter" dataKey="level" name={t('Instruction level')} stroke="#f97316" fill="#f9731633" strokeWidth={2.5} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  )
}

/** The hottest zone on a small map, the other hot zones, and the top worker's wristband. */
function Zones({ a, w, onZone }: { a: Analysis; w: WorkerRow | null; onZone: (id: number) => void }) {
  const { t } = useT()
  const el = useRef<HTMLDivElement>(null)
  const z = useMemo(() => [...a.zones].sort((x, y) => y.peakWbgt - x.peakWbgt), [a.zones])
  const hot = z[0]
  useEffect(() => {
    if (!hot || !el.current) return
    const mp = L.map(el.current, { zoomControl: false, attributionControl: false, dragging: false, scrollWheelZoom: false, doubleClickZoom: false, boxZoom: false, keyboard: false, maxZoom: 21 })
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', { maxZoom: 21, maxNativeZoom: 19 }).addTo(mp)
    const poly = L.polygon(hot.ring.map(([lng, lat]) => [lat, lng] as [number, number]), { color: RED, weight: 2, fillColor: RED, fillOpacity: 0.35 }).addTo(mp)
    poly.bindTooltip(`<b>${engineText(hot.label)}: ${CAT_LABEL[hot.category]}</b><br>${t('{h} h at risk', { h: hot.hoursAtRisk })}`, { permanent: true, direction: 'center', className: 'ov-ztip' }).openTooltip()
    const fit = () => { mp.invalidateSize(); mp.fitBounds(poly.getBounds(), { padding: [14, 14] }) }
    fit()
    const ro = new ResizeObserver(fit)
    ro.observe(el.current)
    return () => { ro.disconnect(); mp.remove() }
  }, [hot?.id, a.id, t])
  if (!hot) return <Empty>{t('No hot zone on this day.')}</Empty>
  return (
    <div className="grid gap-2">
      <button onClick={() => onZone(hot.id)} title={t('Open full map')} className="relative h-[120px] overflow-hidden rounded-lg border-0 p-0">
        <div ref={el} className="absolute inset-0" />
        <span className="absolute end-1.5 top-1.5 z-[500] grid h-6 w-6 place-items-center rounded bg-[rgba(8,20,43,.85)] text-white"><Maximize2 size={13} /></span>
      </button>
      {w ? (
        <div className="grid gap-0.5 text-meta leading-snug">
          <b className="text-body">{t('Wristband info ({w})', { w: w.name ?? w.id })}</b>
          <span>{t('Battery')}: {w.battery != null ? `${Math.round(w.battery)}%` : '–'}</span>
          <span>{t('Signal')}: {w.signal === 'lost' ? t('No signal') : t('Connected')}</span>
          {w.deviceType && <span>{t('Device')}: {w.deviceType}</span>}
          <span>{t('Last reading')}: {hhmm(w.last)}</span>
        </div>
      ) : (
        <ul className="m-0 grid list-none gap-1 p-0 text-meta">
          {z.slice(1, 4).map((x) => (
            <li key={x.id} className="flex items-center gap-2"><i className="h-2.5 w-2.5 rounded-sm" style={{ background: CAT_COLOR[x.category] }} />{engineText(x.label)}<span className="ms-auto text-mute">{t('Peak {w} °C at {t}', { w: x.peakWbgt.toFixed(1), t: x.peakTime })}</span></li>
          ))}
        </ul>
      )}
    </div>
  )
}

function CameraFeed({ a, wl, rows }: { a: Analysis; wl: WorkloadView | null; rows: WorkerRow[] }) {
  const { t } = useT()
  const cams = (wl?.cameras ?? []).filter((c) => c.snapshot)
  const [i, setI] = useState(0)
  if (!wl) return <Empty>{t('Loading…')}</Empty>
  if (!cams.length) return <Empty>{t('No camera connected yet.')}</Empty>
  const c = cams[i % cams.length]
  const tracks = wl.tracks.filter((x) => x.camera === c.camera)
  const linked = tracks.filter((x) => x.worker).map((x) => rows.find((w) => w.id === x.worker)?.name ?? x.worker!)
  return (
    <div className="grid gap-2">
      <button onClick={() => setI(i + 1)} title={cams.length > 1 ? t('Next camera') : c.camera} className="relative h-[150px] overflow-hidden rounded-lg border-0 p-0">
        <img src={api.cameraSnapshotUrl(a.id, c.camera, Math.floor(Date.now() / 60000))} alt={t('Camera {c}', { c: c.camera })} className="h-full w-full object-cover" />
        {c.stream?.state === 'online' && <span className="absolute end-2 top-2 flex items-center gap-1 rounded bg-[rgba(8,20,43,.85)] px-2 py-0.5 text-cap font-bold text-white"><i className="h-2 w-2 rounded-full bg-bad" />{t('live')}</span>}
      </button>
      <div className="grid gap-0.5 text-meta">
        {linked.length > 0 && <span className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rounded-full bg-bad" />{t('Worker detected ({w})', { w: linked.slice(0, 3).join(', ') })}</span>}
        <span className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rounded-full bg-[#eab308]" />{c.stream?.people != null ? t('{n} people seen now', { n: c.stream.people }) : t('{n} people tracked', { n: tracks.length })} · {c.camera}</span>
      </div>
    </div>
  )
}

function Conditions({ a }: { a: Analysis }) {
  const { t } = useT()
  const ser = new Map(a.series.map((s) => [s.time, s]))
  const d = a.hours.map((h) => { const s = ser.get(h.time.slice(11, 16)); return { time: h.time.slice(11, 16), ta: h.ta, rh: h.rh, ghi: h.ghi, wmax: s?.max ?? null, wmean: s?.mean ?? null } })
  const mini: { title: string; lines: [keyof typeof d[number], string][]; fill?: boolean }[] = [
    { title: t('Site temperature (°C)'), lines: [['ta', SKY]] },
    { title: t('Humidity (%)'), lines: [['rh', '#2dd4bf']] },
    { title: t('Solar radiation (W/m²)'), lines: [['ghi', '#facc15']], fill: true },
    { title: t('Calculated WBGT (°C)'), lines: [['wmax', RED], ['wmean', BLUE]] },
  ]
  return (
    <div className="grid grid-cols-4 gap-4 max-[800px]:grid-cols-2">
      {mini.map((g) => (
        <div key={g.title} className="min-w-0">
          <small className="block text-center text-body font-semibold">{g.title}</small>
          <ResponsiveContainer width="100%" height={78}>
            <AreaChart data={d} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
              <XAxis dataKey="time" hide /><YAxis tick={{ ...axis, fontSize: 10 }} domain={['auto', 'auto']} width={30} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={{ background: 'var(--card)', border: '1px solid var(--line)' }} />
              {g.lines.map(([k, c]) => <Area key={k} type="monotone" dataKey={k} stroke={c} fill={g.fill ? `${c}55` : 'transparent'} strokeWidth={2.2} dot={false} />)}
            </AreaChart>
          </ResponsiveContainer>
        </div>
      ))}
    </div>
  )
}
