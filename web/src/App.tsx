import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { CoveragePage } from './Coverage'
import { api, follow, twinQuality, type Analysis, type AnalysisItem, type Control, type Field, type NowStatus, type TwinQuality } from './api'
import { CAT_BOUNDS, CAT_COLOR, CAT_LABEL } from './colors'
import { HeatMap, mapRef, showControl, showCool, showZone, mapShown } from './HeatMap'
import { NewAnalysis, stageText } from './NewAnalysis'
import { RunPill } from './RunPill'
import { DroneOps } from './DroneOps'
import { TwinValidation } from './TwinValidation'
import { fieldOf, HOURLY, isMapLayer, isRiskField, MapLayers, type MapLayer, type RiskField } from './MapLayers'
import { engineText, siteName, useT } from './lang'
import { Panel, type Tab, TABS } from './Panel'
import { Timeline } from './Timeline'
import { useInterval, useLiveFeed, useStoredState } from './hooks'
import { AreaIcon, BellIcon, ClockIcon, ThermoIcon, ToolIcon } from './icons'
import { ErrorBoundary } from './ui'
import { GREEN, Kpi, ORANGE, RED, SKY } from './kit'
import { WorkerBoard } from './WorkerBoard'
import { WorkerRecords } from './WorkerRecords'
import { ReportsPage } from './Reports'
import { SettingsPage } from './Settings'
import { UserMenu, useAccount } from './account'
import { UsersPage } from './Users'
import { Overview, openAlerts } from './Overview'
import { AGENT_PAGES } from './AgentPages'
import { ProjectButtons } from './Projects'
import { SCREEN, Sidebar, Soon, isPage, pageName, type Page } from './Sidebar'
import { Building2, CalendarDays, ChevronDown, ChevronUp, Droplet, Moon, Sun, Wind, X } from 'lucide-react'

const Model3D = lazy(() => import('./Model3D').then((m) => ({ default: m.Model3D })))  // three.js only when 3D is opened
const Heat3D = lazy(() => import('./Heat3D').then((m) => ({ default: m.Heat3D })))

/** Hourly values are averages over the hour ending at their time (weather data and SOLWEIG), so the period covered
 * starts an hour earlier: ['14:00','15:00','16:00','18:00'] -> '13:00–16:00, 17:00–18:00'. */
const spans = (hours: string[]) => {
  const before = (h: string) => `${String(+h.slice(0, 2) - 1).padStart(2, '0')}:00`
  const out: string[] = []
  let a = hours[0], b = hours[0]
  for (const h of [...hours.slice(1), '']) {
    if (h && +h.slice(0, 2) === +b.slice(0, 2) + 1) b = h
    else { out.push(`${before(a)}–${b}`); a = b = h }
  }
  return out.join(', ')
}

const todayIso = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}` }

const LAST = 'heat-command-last'
const remember = (id: string) => { try { localStorage.setItem(LAST, id) } catch { /* private mode */ } }
const recall = () => { try { return localStorage.getItem(LAST) } catch { return null } }

/** Heat command centre: one site's day of heat risk from the WebODM -> QGIS/UMEP SOLWEIG pipeline. */
export default function App() {
  const { t, lang, setLang } = useT()
  const [theme, setTheme] = useStoredState<'light' | 'dark'>('heat-theme', 'dark', (x): x is 'light' | 'dark' => x === 'light' || x === 'dark')
  useEffect(() => { document.documentElement.dataset.theme = theme }, [theme])
  useEffect(() => {   // Settings > Company and display applies the company theme here too
    const on = (e: Event) => { const v = (e as CustomEvent).detail; if (v === 'light' || v === 'dark') setTheme(v) }
    window.addEventListener('solguard:theme', on)
    return () => window.removeEventListener('solguard:theme', on)
  }, [setTheme])
  const [list, setList] = useState<AnalysisItem[] | null>(null)
  const [droneKey, setDroneKey] = useState(0)   // Site & Drone keeps its work across pages until New analysis
  const [droneOn, setDroneOn] = useState(false)
  const [bar, setBar] = useStoredState<'shown' | 'hidden'>('top-bar', 'shown', (x): x is 'shown' | 'hidden' => x === 'shown' || x === 'hidden')   // the user can hide the top bar
  const [analysis, setAnalysis] = useState<Analysis | null>(null)
  const [hourIdx, setHourIdx] = useState(0)
  const [layer, setLayer] = useStoredState<MapLayer>('map-layer', 'risk', isMapLayer)   // what the Environmental Heat map shows
  const [risk, setRisk] = useStoredState<RiskField>('map-risk', 'wbgt', isRiskField)
  const [kind3d, setKind3d] = useState<'textured' | 'pointcloud'>('textured')   // the Digital Twin's 3D view
  const [twinLayer, setTwinLayer] = useStoredState<MapLayer>('twin-layer', 'ortho', (x): x is MapLayer => isMapLayer(x) && !HOURLY.includes(x as MapLayer))   // the Digital Twin's map layer
  const field: Field = fieldOf(layer, risk)
  const [show3d, setShow3d] = useState(false)
  const [tab, setTab] = useState<Tab>('alerts')
  const [page, setPage] = useStoredState<Page>('heat-page', 'overview', isPage)
  useEffect(() => { if (page === 'risk') setPage('alerts') }, [page, setPage])   // the Risk Engine now lives in "Risk & Instructions"
  // the Digital Twin shows the 3D model, or its validation (Section B) as a full screen
  const [twinView, setTwinView] = useStoredState<'model' | 'validation'>('heat-twin-view', 'model', (x): x is 'model' | 'validation' => x === 'model' || x === 'validation')
  // developer view (B1-B4 validation details): ?dev=1 switches it on in this browser, ?dev=0 off; users never see it
  const [devFlag, setDev] = useStoredState<'0' | '1'>('solguard-dev', '0', (x): x is '0' | '1' => x === '0' || x === '1')
  const dev = devFlag === '1'
  useEffect(() => { const d = new URLSearchParams(location.search).get('dev'); if (d === '1' || d === '0') setDev(d) }, [setDev])
  const screen = SCREEN[page]
  const { can } = useAccount()
  const [usersOpen, setUsersOpen] = useState(false)
  /** Open a menu page ("Digital Twin" is the site screen with the 3D view on). */
  const go = useCallback((p: Page) => {
    setPage(p); setUsersOpen(false)
    if (p === 'twin') (setShow3d(true), setTab('check'))  // the Digital Twin opens on its 3D model (map when none) and its check
    else if (SCREEN[p] === 'site') setShow3d(false)
  }, [setPage])
  useEffect(() => { if (page === 'twin') (setShow3d(true), setTab('check')) }, [])
  useEffect(() => {   // each page has its own side-panel tabs (Panel.TABS)
    const mine = page === 'twin' ? TABS.twin : TABS.heat
    if (!mine.includes(tab)) setTab(mine[0])
  }, [page, tab])  // eslint-disable-line react-hooks/exhaustive-deps -- a reload on the Digital Twin opens it as the menu does
  const [creating, setCreating] = useState(false)
  const [draft, setDraft] = useState<GeoJSON.Feature | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [err, setErr] = useState('')

  const open = useCallback(async (id: string) => {
    setErr('')
    try {
      const a = await api.analysis(id)
      setAnalysis(a)
      setHourIdx(Math.max(0, a.summary ? a.times.findIndex((t) => t.slice(11, 16) === a.summary.peakTime) : 0))
      remember(id)
    } catch (e) {
      setErr((e as Error).message)
    }
  }, [])

  const [offline, setOffline] = useState(false)
  const refresh = useCallback(() => api.analyses().then(
    (l) => { setList(l); setOffline(false); return l },  // back online: the message goes
    () => { setOffline(true); return [] as AnalysisItem[] }), [])
  useEffect(() => {   // a run started on a page (e.g. the camera search) shows in the top bar at once
    const k = () => { refresh() }
    window.addEventListener('solguard:runs-changed', k)
    return () => window.removeEventListener('solguard:runs-changed', k)
  }, [refresh])
  useEffect(() => {
    refresh().then((l) => {
      const last = recall()
      const pick = l.find((a) => a.id === last && a.ready) ?? l.find((a) => a.ready)
      if (pick) open(pick.id)
    })
  }, [refresh, open])

  // runs in progress (also ones the engine resumed after a restart): poll until they finish, then open the result
  const running = list?.filter((a) => a.job) ?? []
  const searches = list?.filter((a) => a.search) ?? []   // camera searches (Camera Coverage): in the top bar like the runs
  const [hiddenRuns, setHiddenRunsState] = useState<string[]>(() => { try { return JSON.parse(localStorage.getItem('hidden-runs') || '[]') } catch { return [] } })  // failed builds the user dismissed
  const setHiddenRuns = (f: (h: string[]) => string[]) => setHiddenRunsState((h) => { const n = f(h); try { localStorage.setItem('hidden-runs', JSON.stringify(n)) } catch { /* private window */ } return n })
  useInterval(() => refresh().then((l) => {
    const done = l.find((a) => running.some((r) => r.id === a.id) && a.ready && !a.job)
    if (done) { open(done.id); if (page === 'site') go('twin') }   // a build just finished: show its digital twin
  }), running.length || searches.some((a) => !a.search!.error) ? 5000 : null)
  useInterval(() => refresh().then((l) => { if (!analysis) { const pick = l.find((a) => a.ready); if (pick) open(pick.id) } }),
    offline ? 5000 : null)  // the engine was down: try again until it answers

  const addShade = async (c: Control) => {
    if (!analysis || !c.where) return
    setBusy(t('Adding the shade and re-running SOLWEIG…'))
    try {
      const { jobId } = await api.addShade(analysis.id, { lat: c.where.lat, lng: c.where.lng, sizeM: c.sizeM ?? 10, heightM: 4 })
      await follow(jobId, (j) => setBusy(`${t('Re-running with the shade')}: ${stageText(j)}`))
      await open(analysis.id)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  /** Agent 5's settings applied: the engine saves them on the site and re-runs the analysis with them. */
  const applySim = async (agent: boolean) => {
    if (!analysis) return
    setBusy(t('Re-running with the new simulation settings…'))
    try {
      const { jobId } = await api.simApply(analysis.id, agent)
      refresh()   // the top bar shows the run with its progress, logs and Stop
      await follow(jobId, (j) => setBusy(`${t('Re-running with the new simulation settings…')} ${stageText(j)}`))
      await open(analysis.id)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  /** Re-run with station readings that include a black-globe temperature (Agent 5 then checks the radiant heat). */
  const rerunWithStation = async (csv: string) => {
    if (!analysis) return
    setBusy(t('Re-running with the station readings…'))
    try {
      const { jobId } = await api.start({ name: analysis.name, boundary: analysis.boundary, date: analysis.date, analysisId: analysis.id, stationCsv: csv })
      await follow(jobId, (j) => setBusy(`${t('Re-running with the station readings…')} ${stageText(j)}`))
      await open(analysis.id)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(null)
    }
  }
  /** The drone planner with the site widened by the margin long shadows need. */
  const [droneArea, setDroneArea] = useState<GeoJSON.Feature | null>(null)
  const planWider = async (marginM: number) => {
    if (!analysis) return
    try { setDroneArea(await api.surveyArea(analysis.id, marginM)); go('site') } catch (e) { setErr((e as Error).message) }
  }

  const removeShade = async (i: number) => {
    if (!analysis) return
    setBusy(t('Removing the shade and re-running SOLWEIG…'))
    try {
      const { jobId } = await api.removeShade(analysis.id, i)
      await follow(jobId, (j) => setBusy(`${t('Re-running without the shade')}: ${stageText(j)}`))
      await open(analysis.id)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  const shown = creating ? null : analysis  // a new analysis being set up hides the previous site's results
  useEffect(() => { if (risk === 'twl' && shown && !shown.twlMap) setRisk('wbgt') }, [shown?.id, shown?.twlMap, risk])  // eslint-disable-line react-hooks/exhaustive-deps -- TWL only on Abu Dhabi-rule sites
  // live risk map: the latest SOLWEIG run on the stations' newest measurements (refreshes itself when a new one is ready)
  const [now, setNow] = useState<NowStatus | null>(null)
  const [liveOn, setLiveOn] = useState(false)
  const autoLive = useRef('')
  const shownId = shown?.id
  // the twin's automatic check: Heat in 3D (Environmental Heat) waits while the twin has a critical problem
  const [twinQ, setTwinQ] = useState<TwinQuality | null>(null)
  useEffect(() => { setTwinQ(null); if (shownId) twinQuality(shownId).then(setTwinQ, () => setTwinQ(null)) }, [shownId])
  useEffect(() => { if (page !== 'site') setDroneArea(null) }, [page])
  useEffect(() => { if (page === 'twin' && shown && !shown.has3d) setShow3d(false) }, [page, shown])   // no drone mesh: the twin on the map
  const loadNow = useCallback(() => { if (shownId) api.now(shownId).then(setNow, () => setNow(null)) }, [shownId])
  useEffect(() => { setNow(null); setLiveOn(false); loadNow() }, [loadNow])
  useLiveFeed(now?.possible ? api.stationsLiveUrl(now.site) : null, (m) => { if ((m as { type?: string }).type?.startsWith('now')) loadNow() })
  useInterval(loadNow, now?.possible ? 60000 : null)
  useEffect(() => {  // a fresh live simulation (last 2 h): show it once per site, the user can go back to the hours
    const r = now?.result
    if (r && shownId && autoLive.current !== shownId && Date.now() - new Date(r.time).getTime() < 2 * 3600e3) { autoLive.current = shownId; setLiveOn(true) }
  }, [now?.result, shownId])
  const liveShown = liveOn && now?.result ? now.result : null
  // with Live on, the zones and alerts are the live ones (from the real measurements); the day's actions stay
  const view = useMemo(() => (shown && liveShown ? { ...shown, zones: liveShown.zones ?? [], alerts: liveShown.alerts ?? [] } : shown), [shown, liveShown])
  const liveAlert = now?.result && Date.now() - new Date(now.result.time).getTime() < 2 * 3600e3 ? now.result.alerts?.[0] : undefined
  // hours of the work day at risk (engine list; analyses made before it: from the hourly site maximum, 07:00-19:00)
  const riskHours = shown?.summary ? (shown.summary.riskHours ?? shown.series.filter((h) => +h.time.slice(0, 2) >= 7 && +h.time.slice(0, 2) <= 19 && h.max >= CAT_BOUNDS[0]).map((h) => h.time)) : []
  const s = shown?.summary
  // the screen that draws the page; a new analysis (drawing the site on the map) and "no site yet" need the map
  const scr = creating ? 'site' : screen === 'drone' ? 'drone' : !shown ? 'site' : page === 'twin' && dev && twinView === 'validation' ? 'twinval' : screen   // drone planning works before any site exists
  const twinSwitch = (
    <div className="seg !m-0" role="tablist" aria-label={t('Digital Twin')}>
      <button role="tab" aria-selected={twinView === 'model'} className={twinView === 'model' ? 'on' : ''} onClick={() => (setTwinView('model'), setShow3d(true))}>{t('3D model')}</button>
      <button role="tab" aria-selected={twinView === 'validation'} className={twinView === 'validation' ? 'on' : ''} onClick={() => setTwinView('validation')}>{t('Validation')}</button>
    </div>
  )
  useEffect(() => { if (scr === 'site') setTimeout(mapShown, 0) }, [scr])
  useEffect(() => { if (scr === 'drone') setDroneOn(true) }, [scr])  // the map was hidden: resize, zoom to the site opened meanwhile
  // open alerts for the menu badge: workers with an instruction nobody handled yet (levels only, refreshed every minute)
  const [alertsOpen, setAlertsOpen] = useState(0)
  const loadAlerts = useCallback(() => { if (shownId) api.workers(shownId).then((w) => setAlertsOpen(openAlerts(w.workers)), () => setAlertsOpen(0)) }, [shownId])
  useEffect(() => { setAlertsOpen(0); loadAlerts() }, [loadAlerts])
  useInterval(loadAlerts, shownId ? 60000 : null)
  // weather now: the live measurement when fresh, else this clock hour of the day's weather (today's analysis only)
  const fresh = now?.result && Date.now() - new Date(now.result.time).getTime() < 2 * 3600e3 ? now.result : null
  const hourW = shown?.date === todayIso() ? shown.hours.find((h) => +h.time.slice(11, 13) === new Date().getHours()) : undefined
  const wx = fresh?.measured.ta != null ? fresh.measured : hourW ? { ta: hourW.ta, rh: hourW.rh, ws: hourW.ws } : null
  return (
    <div className="shell app2 bg-bg">
      <Sidebar page={page} go={go} alerts={alertsOpen} site={shown ? { id: shown.id, name: shown.name } : null} online={!offline} lang={lang} setLang={setLang} />
      <div className="relative flex h-full min-w-0 flex-1 flex-col">
      {bar === 'hidden' && (
        <button className="absolute end-3 top-0 z-[2500] flex h-6 items-center gap-1 rounded-b-lg border border-t-0 border-solid border-line bg-side px-2.5 text-cap font-semibold text-mute shadow-card hover:text-ink"
          onClick={() => setBar('shown')} title={t('Show the top bar')} aria-label={t('Show the top bar')}><ChevronDown size={14} />{t('Top bar')}</button>
      )}
      <header className={`sg-banner flex h-[112px] flex-none items-start gap-3 border-0 border-b border-solid border-line px-6 pt-4 ${bar === 'hidden' ? 'hidden' : ''}`}>
        <div className="grid min-w-0 flex-none gap-1.5">
          <h1 className="m-0 min-w-0 max-w-[420px] truncate text-[30px] font-bold leading-[1.15] tracking-[-.01em] text-[#0b1b33]" title={pageName(page, t)}>
            {scr === 'overview' ? t('Welcome to SolGuard') : pageName(page, t)}</h1>
          {scr === 'overview' || !shown
            ? <span className="text-[17px] text-[#1e2f48]">{t('Real-time monitoring for a safer construction site')}</span>
            : <span className="flex min-w-0 items-center gap-3 text-[15px] text-[#1e2f48]">
                <span className="flex min-w-0 items-center gap-1.5 font-semibold" title={siteName(shown.name)}>
                  <Building2 size={16} strokeWidth={1.8} className="flex-none" />
                  <span className="max-w-[260px] truncate max-[1280px]:max-w-[180px]">{siteName(shown.name)}</span>
                </span>
                <span className="flex flex-none items-center gap-1.5 whitespace-nowrap max-[1100px]:hidden" dir="ltr">
                  <CalendarDays size={16} strokeWidth={1.8} />
                  {new Date(`${shown.date}T12:00`).toLocaleDateString(lang, { weekday: 'short', month: 'short', day: 'numeric', year: 'numeric' })}
                  {s?.workDay && <span className="opacity-75">· {s.workDay[0]}–{s.workDay[1]}</span>}
                </span>
              </span>}
        </div>
        <span className="flex min-w-0 flex-1 items-center justify-end gap-2 overflow-hidden [&:has(.run-pill)]:min-w-[240px] [&:has(.run-keep):has(.run-pill)]:min-w-fit">
          {running.filter((a) => !hiddenRuns.includes(a.job!.id)).map((a) => <RunPill key={a.id} a={a} name={siteName(a.name)} canStop={can('manage')} onChanged={refresh}
            onHide={(jid) => setHiddenRuns((h) => [...h.slice(-50), jid])} />)}
          {searches.filter((a) => !hiddenRuns.includes(a.search!.id)).map((a) => <RunPill key={`s-${a.id}`} a={a} search name={siteName(a.name)} canStop={can('manage')} onChanged={refresh}
            onHide={(jid) => setHiddenRuns((h) => [...h.slice(-50), jid])} />)}
          {list?.filter((a) => a.forecastOf && a.ready && !a.job && a.date === todayIso() && a.id !== shown?.id).map((a) => (
            <button key={a.id} className="today-pill truncate" onClick={() => (setCreating(false), open(a.id))} title={t("Open today's maps and analysis")}>
              {t('Today')}: {siteName(a.name)}{a.updatedAt ? ` · ${a.updatedAt.slice(11, 16)}` : ''}</button>
          ))}
        </span>
        {liveAlert && shown && (
          <button className="live-alert min-w-[120px] max-w-[360px] flex-shrink truncate whitespace-nowrap" onClick={() => (go('heat'), setLiveOn(true), setTab('alerts'))}
            title={`${t('Live: real measurements at {t}', { t: now!.result!.time.slice(11, 16) })} · ${liveAlert.zones.map((z) => engineText(z)).join(', ')} · ${CAT_LABEL[liveAlert.category]}`}>
            ⚠ {t('Live')} {now!.result!.time.slice(11, 16)}: {liveAlert.zones.map((z) => engineText(z)).join(', ')} · {CAT_LABEL[liveAlert.category]}</button>
        )}
        {wx && (
          <span className="sg-wx flex flex-none items-center gap-3.5 whitespace-nowrap text-body font-semibold max-[1360px]:hidden" dir="ltr" title={fresh ? t('Live: real measurements at {t}', { t: fresh.time.slice(11, 16) }) : t('Weather this hour (forecast)')}>
            {wx.ta != null && <span className="flex items-center gap-1"><Sun size={18} className="text-[#f59e0b]" />{Math.round(wx.ta)}°C</span>}
            {wx.rh != null && <span className="flex items-center gap-1"><Droplet size={16} className="text-sky" />{Math.round(wx.rh)}%</span>}
            {wx.ws != null && <span className="flex items-center gap-1"><Wind size={17} className="text-ink/70" />{wx.ws.toFixed(0)} m/s</span>}
          </span>
        )}
        {list && (
          <ProjectButtons list={list.filter((x) => !x.forecastOf)} canManage={can('manage')}
            onCleared={() => { setAnalysis(null); setDroneKey((k) => k + 1); refresh(); go('site') }}
            onOpened={(id: string) => { refresh().then(() => open(id)); go('twin') }} />
        )}
        <span role="status" title={offline ? t('Engine not reachable. Retrying…') : t('System online')}
          className={`flex h-8 flex-none items-center gap-2 rounded-full px-3 text-meta font-semibold ${offline ? 'bg-bad/15 text-bad' : 'bg-good/10 text-good'}`}>
          <i className={offline ? 'inline-block h-2 w-2 rounded-full bg-bad' : 'sg-live text-good'} />
          <span className="max-[1100px]:sr-only">{offline ? t('Offline') : t('Online')}</span>
        </span>
        <button onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')} aria-pressed={theme === 'dark'}
          title={theme === 'light' ? t('Dark mode') : t('Light mode')} aria-label={theme === 'light' ? t('Dark mode') : t('Light mode')}
          className="grid h-9 w-9 flex-none place-items-center rounded-full border border-solid border-line bg-card2 p-0 text-ink hover:border-accent/50">
          {theme === 'light' ? <Moon size={17} /> : <Sun size={17} />}</button>
        <UserMenu site={shown?.id} onUsers={() => setUsersOpen(true)} />
        <button onClick={() => setBar('hidden')} title={t('Hide the top bar')} aria-label={t('Hide the top bar')}
          className="grid h-7 w-7 flex-none place-items-center rounded-md border-0 bg-transparent p-0 text-mute hover:bg-card2 hover:text-ink"><ChevronUp size={16} /></button>
      </header>
      {err && (
        <div role="alert" className="sg-fade flex flex-none items-center gap-2 border-0 border-b border-solid border-bad/30 bg-bad/10 px-4 py-2 text-body text-bad">
          <span className="min-w-0 flex-1">{err}</span>
          <button className="grid h-7 w-7 place-items-center rounded-md border-0 bg-transparent p-0 text-bad hover:bg-bad/15" onClick={() => setErr('')} aria-label={t('Dismiss')}><X size={15} aria-hidden /></button>
        </div>
      )}

      {usersOpen && <ErrorBoundary name={t('Users')}><UsersPage sites={list ?? []} onBack={() => setUsersOpen(false)} /></ErrorBoundary>}
      {!usersOpen && shown?.noHeat && ['workers', 'overview', 'agent'].includes(scr) && (
        <div className="grid flex-1 place-items-center bg-bg p-6"><NoHeat onGo={() => (go('twin'), setTimeout(() => setTab('sim'), 0))} /></div>
      )}
      {!usersOpen && shown && !shown.noHeat && scr === 'workers' && <ErrorBoundary name={t('Workers')} key={shown.id}><WorkerBoard a={shown} /></ErrorBoundary>}
      {!usersOpen && scr === 'settings' && <ErrorBoundary name={t('Settings')}><SettingsPage sites={list ?? []} site={shown ?? null} onGo={go} /></ErrorBoundary>}
      {!usersOpen && shown && scr === 'reports' && <ErrorBoundary name={t('Reports')} key={`r-${shown.id}`}><ReportsPage a={shown} /></ErrorBoundary>}
      {!usersOpen && shown && scr === 'records' && <ErrorBoundary name={t('Worker Records')} key={shown.id}><WorkerRecords a={shown} /></ErrorBoundary>}
      {!usersOpen && shown && !shown.noHeat && scr === 'overview' && <ErrorBoundary name={t('Overview')} key={shown.id}><Overview a={shown} now={now} go={go} onZone={(id) => (go('heat'), setTimeout(() => showZone(id), 50))} /></ErrorBoundary>}
      {!usersOpen && shown && scr === 'soon' && <Soon page={page} onOpen={go} />}
      {!usersOpen && shown && scr === 'coverage' && <ErrorBoundary name={pageName(page, t)} key={shown.id}><CoveragePage a={shown} canManage={can('manage')} /></ErrorBoundary>}
      {(droneOn || scr === 'drone') && <div className={!usersOpen && scr === 'drone' ? 'contents' : 'hidden'}><ErrorBoundary name={pageName(page, t)} key={droneKey}><DroneOps site={shown} canManage={can('manage')} building={running.find((a) => a.job && !a.job.error && !a.job.stopped && !a.job.paused) ?? null}
        onStarted={() => { refresh() }} onOpen={(id) => { open(id); go('twin') }} onOpenWeather={(id) => { open(id); go('heat'); setTab('weather') }} initialArea={droneArea} /></ErrorBoundary></div>}
      {!usersOpen && shown && scr === 'twinval' && <ErrorBoundary name={t('Digital twin validation')} key={shown.id}><TwinValidation a={shown} canManage={can('manage')} view={twinSwitch} /></ErrorBoundary>}
      {!usersOpen && shown && !shown.noHeat && scr === 'agent' && AGENT_PAGES[page] && <ErrorBoundary name={pageName(page, t)} key={`${shown.id}-${page}`}>{(() => { const P = AGENT_PAGES[page]!; return <P a={shown} /> })()}</ErrorBoundary>}

      {!usersOpen && s && shown && scr === 'site' && page !== 'twin' && (
        <section className="sg-enter grid grid-cols-5 gap-2.5 bg-bg p-2.5 max-[1200px]:grid-cols-3" aria-label={t('Day summary')}>
          <Kpi icon={<ThermoIcon size={19} />} color={CAT_COLOR[s.category]} label={t('Peak WBGT')} value={+s.peakWbgt.toFixed(1)} unit="°C"
            sub={`${s.peakTime} · ${CAT_LABEL[s.category]}`} tone={s.category >= 1 ? CAT_COLOR[s.category] : undefined} />
          <button className="sg-lift border-0 bg-transparent p-0 text-start" disabled={!riskHours.length} title={t('Hours of the work day when WBGT reaches NIOSH category 1 somewhere on the site (each hourly value covers the hour before its time)')}
            onClick={() => (setTab('alerts'), setHourIdx(Math.max(0, shown.times.findIndex((t) => t.slice(11, 16) === riskHours[0]))))}>
            <Kpi icon={<ClockIcon size={19} />} color={ORANGE} label={t('Work hours at risk')} value={s.hoursAtRisk} unit={` / ${s.workHours} h`} sub={riskHours.length ? spans(riskHours) : t('none')} tone={s.hoursAtRisk ? ORANGE : undefined} />
          </button>
          <Kpi icon={<AreaIcon size={19} />} color={SKY} label={t('Site area at risk at peak')} value={Math.round(s.areaAtRiskPct)} unit="%" />
          <Kpi icon={<BellIcon size={19} />} color={RED} label={t('High-risk zones')} value={shown.zones.filter((z) => z.category >= 2).length} unit={` ${t('of {n}', { n: shown.zones.length })}`}
            tone={shown.zones.some((z) => z.category >= 2) ? RED : undefined} />
          <button className="sg-lift border-0 bg-transparent p-0 text-start" onClick={() => setTab('controls')} title={t('Show the recommended actions')}>
            <Kpi icon={<ToolIcon size={19} />} color={GREEN} label={t('Actions recommended')} value={s.actions} sub={t('see list')} />
          </button>
        </section>
      )}

      <main className={shown ? 'site-grid' : 'site-grid empty'} hidden={usersOpen || scr !== 'site'}>
        <div className="stage">
          <div className="stage-view">{/* map and 3D share this area; the time bar below keeps its own space */}
          <HeatMap lang={lang} live={liveShown?.ranAt ?? null} analysis={view} field={field} hour={shown?.times[hourIdx]?.slice(11, 16) ?? null} draft={draft} onAddShade={addShade} onRemoveShade={removeShade} />
          {page === 'heat' && shown?.noHeat && <div className="welcome"><NoHeat onGo={() => (go('twin'), setTimeout(() => setTab('sim'), 0))} /></div>}
          {page === 'heat' && shown && !shown.noHeat && <MapLayers onOpenTwin={() => go('twin')} a={shown} layer={layer} setLayer={setLayer} risk={risk} setRisk={setRisk} show3d={show3d} setShow3d={setShow3d} can3d={!twinQ?.blocking} />}
          {page === 'twin' && shown && dev && <div className="absolute bottom-2.5 end-2.5 z-[1200]">{twinSwitch}</div>}
          {page === 'twin' && shown && <MapLayers mode="twin" a={shown} layer={twinLayer} setLayer={setTwinLayer} risk={risk} setRisk={setRisk} show3d={show3d} setShow3d={setShow3d} can3d={shown.has3d}
            kind3d={kind3d} setKind3d={setKind3d} />}
          {show3d && shown && (
            <div className="over3d">
              <ErrorBoundary name={t('3D view')} key={shown.id}>
                <Suspense fallback={<p className="caption">{t('Loading the 3D viewer…')}</p>}>
                  {page === 'twin'
                    ? (shown.has3d ? <Model3D id={shown.id} kind={kind3d} /> : <div className="welcome"><b>{t('No 3D model from the drone for this site')}</b><p>{t('The digital twin is shown on the map.')}</p></div>)
                    : twinQ?.blocking
                      ? <div className="welcome"><b>{t('Heat in 3D needs a usable digital twin')}</b><p>{t('The digital twin has a problem that makes the heat results unreliable.')}</p>
                          <button className="primary" onClick={() => go('twin')}>{t('Open the Digital Twin')}</button></div>
                      : <Heat3D id={shown.id} title={siteName(shown.name)} field={field} hour={shown.times[hourIdx]?.slice(11, 16) ?? null} live={liveShown?.ranAt ? liveShown.time : null} zones={view!.zones} cool={shown.coolAreas ?? []} />}
                </Suspense>
              </ErrorBoundary>
            </div>
          )}
          {shown && !shown.noHeat && page === 'heat' && (show3d || HOURLY.includes(layer)) && <Timeline analysis={shown} hourIdx={hourIdx} setHourIdx={setHourIdx}
            live={now?.result ?? null} liveRunning={now?.running} liveOn={liveOn} setLiveOn={setLiveOn} />}
          </div>
          {!shown && list && !creating && (
            <div className="welcome">
              <b>{t('No analysis yet')}</b>
              <p>{can('manage') ? t('Start a new analysis: add the drone photos, mark the site and pick the day.') : t('No site is shared with you yet. Ask a supervisor.')}</p>
              {can('manage') && <button className="primary" onClick={() => (setShow3d(false), setCreating(false), go('site'))}>{t('New analysis')}</button>}
            </div>
          )}
        </div>
        {shown && !(shown.noHeat && page !== 'twin') && (
          <ErrorBoundary name={t('Site heat')} key={shown.id}>
          <Panel analysis={view!} live={liveShown} tab={tab} setTab={setTab} busy={busy} onRemoveShade={removeShade} onZone={(id) => (setShow3d(false), showZone(id))} onControl={(c) => (setShow3d(false), showControl(c))} onCool={() => (setShow3d(false), showCool())}
            onHour={(t) => setHourIdx(Math.max(0, shown.times.findIndex((x) => x.slice(11, 16) === t)))} onAddShade={addShade} onApplySim={applySim} onWiden={planWider} onStation={rerunWithStation}
            mode={page === 'twin' ? 'twin' : 'heat'} canManage={can('manage')} onGoWeather={() => (go('heat'), setTab('weather'))}
            onShowOnMap={(lat, lon) => (setShow3d(false), setTimeout(() => mapRef.current?.flyTo([lat, lon], 19), 50))} />
          </ErrorBoundary>
        )}
      </main>

      {creating && <NewAnalysis setDraft={setDraft} onClose={() => setCreating(false)} onDone={async (id) => (setCreating(false), await refresh(), open(id))} />}
      </div>
    </div>
  )
}

/** A site whose digital twin is built but whose heat simulation has not been run: say where to run it. */
function NoHeat({ onGo }: { onGo: () => void }) {
  const { t } = useT()
  return (
    <div className="grid max-w-[460px] gap-2 text-center">
      <b className="text-title">{t('No heat simulation yet')}</b>
      <p className="m-0 text-body text-mute">{t('The digital twin of this site is built. Check the simulation settings (the AI assistant can suggest better ones), then run the heat simulation.')}</p>
      <button className="primary justify-self-center" onClick={onGo}>{t('Go to the simulation')}</button>
    </div>
  )
}
