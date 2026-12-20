import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import L from 'leaflet'
import '@geoman-io/leaflet-geoman-free'
import '@geoman-io/leaflet-geoman-free/dist/leaflet-geoman.css'
import { AlertTriangle, Box as BoxIcon, Cctv, ChevronDown, CircleAlert, CircleDollarSign, Eye, EyeOff, Layers, Map as MapIcon, MapPin, Play, RotateCcw, Save, SlidersHorizontal, Timer, Trash2, Users, Video, Wrench } from 'lucide-react'
import { api, follow, type Analysis, type AreaType, type CovCamera, type CovResult, type CovSettings, type CovState, type CovSummary, type InvCamera, type WorkArea } from './api'
import { Heat3D, type Cam3D, type Overlay3D } from './Heat3D'
import { ACTION_COLOR, blankCamera, Inventory, reasonText, STATUS_COLOR, type InvDraft } from './CamInventory'
import { AREA_COLOR, AREA_LABEL, AREA_TYPES, WorkAreas, type Level } from './CamAreas'
import { stageText } from './NewAnalysis'
import { useT } from './lang'
import { card, GREEN, Info, Kpi, ORANGE, Pill, RED, SKY, Skeleton, VIOLET } from './kit'

const CAM_COLORS = ['#38bdf8', '#f472b6', '#a78bfa', '#facc15', '#34d399', '#fb923c', '#60a5fa', '#e879f9']
const COV_LEGEND: [string, string][] = [['#22c55e', 'Activity recognizable'], ['#84cc16', 'Worker detectable'], ['#facc15', 'Seen, too far or partly hidden'],
  ['#94a3b8', 'Not covered'], ['#ef4444', 'High priority, not covered']]
const PRIO_LEGEND: [string, string][] = [['#dc2626', 'High: heat + workers'], ['#fb923c', 'Medium: workers or heat'], ['#94a3b8', 'Normal']]
type Tool = null | 'spot' | 'obstacle' | 'high' | 'medium' | 'keepout' | 'existing' | 'area'
const ZONE_COLOR = { high: '#dc2626', medium: '#fb923c', keepout: '#a855f7' }
const pct = (v: number | null | undefined) => (v == null ? '–' : `${Math.round(v * 100)}`)

/** A camera's view footprint on the map: a wedge from the mount, its field of view wide, to the detection distance. */
function wedge(c: { lat: number; lon: number; pan: number; lens: { hfov: number } }, r: number): [number, number][] {
  const pts: [number, number][] = [[c.lat, c.lon]]
  const k = Math.cos((c.lat * Math.PI) / 180)
  for (let a = c.pan - c.lens.hfov / 2; a <= c.pan + c.lens.hfov / 2 + 0.01; a += 4) {
    const t = (a * Math.PI) / 180
    pts.push([c.lat + (r * Math.cos(t)) / 111320, c.lon + (r * Math.sin(t)) / (111320 * k)])
  }
  return pts
}

export function CoveragePage({ a, canManage }: { a: Analysis; canManage: boolean }) {
  const { t } = useT()
  const [st, setSt] = useState<CovState | null>(null)
  const [busy, setBusy] = useState('')
  const [err, setErr] = useState('')
  const [view, setView] = useState<'map' | '3d'>('map')
  const [layer, setLayer] = useState<'coverage' | 'priority'>('coverage')
  const [tab, setTab] = useState<'cameras' | 'existing' | 'areas' | 'methods' | 'inputs' | 'setup'>('cameras')
  const [showAreas, setShowAreas] = useState(true)
  const [drawArea, setDrawArea] = useState<AreaType | null>(null)
  const [selArea, setSelArea] = useState<string | null>(null)
  const [editArea, setEditArea] = useState<string | null>(null)        // the work area whose outline is being changed
  const outline = useRef<(() => GeoJSON.Polygon | null) | null>(null)
  const pickArea = useCallback((id: string) => { setSelArea(id); setTab('areas') }, [])   // stable: the map keeps a dragged outline
  const saveOutline = () => {
    const x = (st?.areas ?? []).find((y) => y.id === editArea)
    const g = outline.current?.()
    if (!x || !g) return
    api.areaSave(a.id, { ...x, geometry: g }).then(() => { setEditArea(null); reloadAreas() }, (e) => setErr((e as Error).message))
  }
  const [setup, setSetup] = useState<CovSettings | null>(null)
  const [dirty, setDirty] = useState(false)
  const [tool, setTool] = useState<Tool>(null)
  const [sel, setSel] = useState<string | null>(null)
  const [edit, setEdit] = useState<CovCamera[] | null>(null)        // cameras moved / turned by hand
  const [manual, setManual] = useState<{ summary: CovSummary; cameras: CovCamera[]; layer: { url: string; bounds: [[number, number], [number, number]] } } | null>(null)
  const [showExisting, setShowExisting] = useState(false)
  const [lens, setLens] = useState('')
  const [maxNew, setMaxNew] = useState('')          // '' = no maximum: as many as the requirements need
  const [layerV, setLayerV] = useState(0)
  const [draft, setDraft] = useState<InvDraft | null>(null)
  const [overlay3d, setOverlay3d] = useState<Overlay3D | null>(null)
  const [bg, setBg] = useState<'photo' | 'ortho'>('ortho')     // background, as on the heat map
  const [layersOpen, setLayersOpen] = useState(true)

  const load = useCallback(() => api.coverage(a.id).then((s) => {
    setSt(s)
    setSetup(s.settings)
    setDirty(false)
    setLens((l) => l || String(s.result?.config.lens ?? s.defaults.lens))
    const m = s.result?.config.max_cameras
    setMaxNew(m == null ? '' : String(m))
    setLayerV((v) => v + 1)
  }, (e) => setErr((e as Error).message)), [a.id])
  const reloadInventory = useCallback(() => api.coverage(a.id).then((s) => setSt((cur) => (cur ? { ...cur, inventory: s.inventory } : s)), (e) => setErr((e as Error).message)), [a.id])
  const reloadAreas = useCallback(() => api.coverage(a.id).then((s) => setSt((cur) => (cur ? { ...cur, areas: s.areas, areaSearch: s.areaSearch, areaSearching: s.areaSearching } : s)), (e) => setErr((e as Error).message)), [a.id])
  useEffect(() => { load() }, [load])

  const r: CovResult | null = st?.result ?? null
  const shown = manual ?? r?.recommended ?? null
  const cams: CovCamera[] = edit ?? shown?.cameras ?? []

  const optimize = async () => {
    setErr('')
    try {
      setBusy(t('Starting…'))
      if (dirty && setup) { await api.coverageSettings(a.id, setup); setDirty(false) }
      const { jobId } = await api.coverageRun(a.id, { max_cameras: maxNew === '' ? null : Math.max(0, Math.round(+maxNew)) })
      await follow(jobId, (j) => setBusy(stageText(j)))
      setEdit(null); setManual(null)
      await load()
    } catch (e) { setErr((e as Error).message) } finally { setBusy('') }
  }
  const recalc = async () => {
    if (!edit) return
    setErr(''); setBusy(t('Recalculating coverage…'))
    try {
      const res = await api.coverageEvaluate(a.id, edit.map((c) => ({ id: c.id, lat: c.lat, lon: c.lon, heightM: c.heightM, pan: c.pan, tilt: c.tilt, lens: c.lens.key ?? lens })))
      setManual({ summary: res.summary, cameras: res.cameras.map((c, i) => ({ ...edit[i], ...c, feasibility: edit[i].feasibility, kind: edit[i].kind, label: edit[i].label })),
        layer: { url: `data:image/png;base64,${res.layers.coverage.png}`, bounds: res.layers.coverage.bounds } })
      setLayer('coverage')
      setEdit(null)
      setLayerV((v) => v + 1)
    } catch (e) { setErr((e as Error).message) } finally { setBusy('') }
  }
  const change = (id: string, patch: Partial<CovCamera>) => setEdit((cur) => (cur ?? cams).map((c) => (c.id === id ? { ...c, ...patch } : c)))
  const reset = () => { setEdit(null); setManual(null); setLayerV((v) => v + 1) }
  const upd = (f: (x: CovSettings) => CovSettings) => { setSetup((x) => (x ? f(x) : x)); setDirty(true) }
  const placed = (kind: Exclude<Tool, null>, v: L.LatLng | GeoJSON.Feature) => {
    setTool(null)
    if (kind === 'area') {   // a drawn work area: saved at once, confirmed
      const type = drawArea ?? 'work'
      setDrawArea(null)
      api.areaSave(a.id, { type, status: 'confirmed', geometry: (v as GeoJSON.Feature).geometry as GeoJSON.Polygon }).then(reloadAreas, (e) => setErr((e as Error).message))
      return
    }
    if (kind === 'existing') { const p = v as L.LatLng; setDraft((d) => (d ? { ...d, lat: +p.lat.toFixed(7), lon: +p.lng.toFixed(7) } : blankCamera(+p.lat.toFixed(7), +p.lng.toFixed(7)))); setTab('existing'); return }
    if (kind === 'spot') { const p = v as L.LatLng; upd((x) => ({ ...x, mounts: [...x.mounts, { id: `m${Date.now()}`, name: t('Added spot'), lat: +p.lat.toFixed(7), lon: +p.lng.toFixed(7), heightM: 6, kind: 'user', power: 'unknown', network: 'unknown', access: 'unknown' }] })) }
    else if (kind === 'obstacle') { const p = v as L.LatLng; upd((x) => ({ ...x, obstacles: [...x.obstacles, { lat: +p.lat.toFixed(7), lon: +p.lng.toFixed(7), w: 2, l: 2, h: 30 }] })) }
    else upd((x) => ({ ...x, zones: [...x.zones, { geometry: (v as GeoJSON.Feature).geometry as GeoJSON.Polygon, class: kind }] }))
  }
  const saveSetup = async () => {
    if (!setup) return
    try { await api.coverageSettings(a.id, setup); setDirty(false) } catch (e) { setErr((e as Error).message) }
  }

  const s = shown?.summary
  const problems = [...(r?.priority.warnings ?? []), ...(r?.inputs.filter((x) => !x.available).map((x) => `${x.input}: ${x.note}`) ?? [])]
  const selected = cams.find((c) => c.id === sel) ?? null
  const inv = st?.inventory ?? []
  const plan = manual ? undefined : r?.plan
  const pick3d = useCallback((p: { lat: number; lon: number; heightM: number }) => {
    setTool(null)
    setDraft((d) => ({ ...(d ?? blankCamera(null, null)), lat: p.lat, lon: p.lon, heightM: p.heightM > 0.3 ? p.heightM : d?.heightM ?? null }))
    setTab('existing')
  }, [])
  useEffect(() => { if (st && !st.result) setTab((x) => (x === 'cameras' ? 'existing' : x)) }, [st])
  useEffect(() => {  // the coverage layer draped on the 3D model
    if (view !== '3d' || !r) return
    if (manual) { setOverlay3d({ url: manual.layer.url, bounds: manual.layer.bounds }); return }
    let gone = false, u = ''
    api.coverageLayer(a.id, layer).then((l) => { u = l.url; if (gone) URL.revokeObjectURL(l.url); else setOverlay3d({ url: l.url, bounds: l.bounds }) }).catch(() => undefined)
    return () => { gone = true; setOverlay3d(null); if (u) setTimeout(() => URL.revokeObjectURL(u), 2000) }
  }, [view, r, manual, layer, a.id, layerV])
  const unmet = plan?.requirements.filter((q) => !q.met) ?? []

  const legend = layer === 'coverage' ? COV_LEGEND : PRIO_LEGEND
  const layerInfo = layer === 'coverage'
    ? t('How well the cameras see each spot of the ground. Green: the Workload & Activity agent can tell what work is done. Light green: a worker can be spotted. Yellow: seen, but too far or partly hidden.')
    : t('Which ground matters most: red where heat and workers meet, orange where there is one of the two. The plan watches red first.')
  const areas: WorkArea[] = st?.areas ?? []
  const areaPrio = { ...(st?.defaults.area_priority as Record<AreaType, Level> | undefined), ...((setup?.config as Record<string, unknown> | undefined)?.area_priority as Record<AreaType, Level> | undefined) } as Record<AreaType, Level>
  const setAreaPrio = (k: AreaType, l: Level) => {
    if (!setup) return
    const next = { ...setup, config: { ...setup.config, area_priority: { ...areaPrio, [k]: l } } }
    setSetup(next)
    api.coverageSettings(a.id, next).catch((e) => setErr((e as Error).message))   // saved at once, like the areas
  }
  const tabs = (['cameras', 'existing', 'areas', 'methods', 'inputs', 'setup'] as const).filter((k) => (k !== 'setup' || canManage) && (r || k === 'existing' || k === 'areas' || k === 'setup'))
  return (
    <div className="sg-enter flex min-h-0 flex-1 flex-col bg-bg">
      {s && (
        <section className="grid grid-cols-6 gap-2.5 bg-bg p-2.5 max-[1400px]:grid-cols-3" aria-label={t('Coverage summary')}>
          {plan ? <>
            <Kpi icon={<Video size={19} />} color={GREEN} label={t('Existing cameras used')} value={plan.totals.existingKept + plan.totals.existingReoriented}
              sub={t('{k} kept, {r} re-aimed, of {n}', { k: plan.totals.existingKept, r: plan.totals.existingReoriented, n: plan.totals.existingInInventory })} />
            <Kpi icon={<Cctv size={19} />} color={SKY} label={t('New cameras')} value={plan.totals.newCameras}
              sub={Object.entries(plan.totals.newTypes).map(([k, v]) => `${v} × ${k}`).join(', ') || t('none needed')} />
            <Kpi icon={<CircleDollarSign size={19} />} color={ORANGE} label={t('Estimated cost')} value={plan.totals.totalCost.toLocaleString()} unit="$"
              sub={<span className="flex items-center gap-1">{t('typical prices')}<Info>{t(plan.priceNote)}</Info></span>} />
          </> : <Kpi icon={<Cctv size={19} />} color={SKY} label={t('Cameras (your layout)')} value={s.cameras} />}
          <Kpi icon={<Eye size={19} />} color={VIOLET} label={t('High zones: activity recognizable')} value={pct(s.byClass?.high?.recognize ?? null)} unit="%"
            sub={t('what the Workload & Activity agent needs')} tone={(s.byClass?.high?.recognize ?? 1) < 0.95 ? RED : undefined} />
          <Kpi icon={<Users size={19} />} color={GREEN} label={t('Medium zones: workers detectable')} value={pct(s.byClass?.medium?.detect ?? null)} unit="%" />
          <Kpi icon={<EyeOff size={19} />} color={RED} label={t('Blind spots')} value={s.blindSpotCount}
            sub={t('{m} m² high priority', { m: s.areaM2.criticalUncovered.toLocaleString() })} tone={s.areaM2.criticalUncovered > 0 ? RED : undefined} />
        </section>
      )}

      <main className="site-grid [grid-template-columns:1fr_440px] max-[1100px]:[grid-template-columns:1fr_360px]">
        <div className="stage"><div className="stage-view">
          {view === 'map'
            ? <CovMap a={a} layer={layer} layerV={layerV} manualLayer={manual?.layer ?? null} setup={setup} tool={tool} onPlaced={placed} cams={cams} existing={showExisting ? r?.existing?.cameras ?? [] : []} spots={r?.spots ?? []}
                blind={s?.blindSpots ?? []} sel={sel} onSel={setSel} canEdit={canManage && !busy} inv={inv} ortho={bg === 'ortho'}
                areas={showAreas ? areas.filter((x) => x.status !== 'rejected') : []} selArea={selArea} onSelArea={pickArea} drawColor={drawArea ? AREA_COLOR[drawArea] : undefined}
                editArea={editArea} outline={outline}
                onMove={(id, lat, lon) => change(id, { lat, lon })} />
            : <div className="absolute inset-0"><Heat3D id={a.id} title={t('Camera views')} field="utci" hour={null} live={null} zones={[]} cool={[]} bare wheelGuard
                overlay={overlay3d} onPick={tool === 'existing' ? pick3d : null} bars={false}
                cameras={cams.map((c, i): Cam3D => ({ id: c.id, lat: c.lat, lon: c.lon, heightM: c.heightM, pan: c.pan, tilt: c.tilt, hfov: c.lens.hfov, vfov: c.lens.vfov,
                  range: Math.min(c.detectRangeM, 60), color: c.role === 'existing' ? '#e2e8f0' : CAM_COLORS[i % CAM_COLORS.length], selected: c.id === sel, dashed: c.role === 'existing' }))} /></div>}

          {/* the same floating controls as the heat map: Map / 3D, then the layers */}
          <div className={`absolute ${view === 'map' ? 'start-14' : 'start-2.5'} top-2.5 z-[1200] grid w-[250px] max-w-[calc(100%-80px)] gap-1.5`}>
            <div className="seg !m-0 grid grid-cols-2 bg-card shadow-card [&>button]:justify-center" role="tablist" aria-label={t('View')}>
              <button role="tab" aria-selected={view === 'map'} className={view === 'map' ? 'on' : ''} onClick={() => setView('map')}><MapIcon size={14} className="me-1 inline align-[-2px]" />{t('Map')}</button>
              <button role="tab" aria-selected={view === '3d'} className={view === '3d' ? 'on' : ''} onClick={() => setView('3d')}><BoxIcon size={14} className="me-1 inline align-[-2px]" />{t('3D model')}</button>
            </div>
            <section className={`${card} grid gap-0 px-1.5 py-1 text-meta`} aria-label={t('Map layers')}>
              <button className="flex items-center gap-1.5 border-0 bg-transparent px-1.5 py-1 text-start font-semibold" onClick={() => setLayersOpen(!layersOpen)} aria-expanded={layersOpen}>
                <Layers size={14} className="text-accent" /><span className="flex-1">{t('Map layers')}</span><ChevronDown size={14} className={layersOpen ? 'rotate-180' : ''} /></button>
              {layersOpen && view === 'map' && (
                <div className="grid border-0 border-solid border-line pt-1">
                  <span className="px-1.5 pt-0.5 text-cap font-semibold uppercase tracking-wide text-mute">{t('Background')}</span>
                  {([['photo', t('Photo')], ['ortho', t('Orthophoto')]] as const).map(([k, l]) => (
                    <LayerRow key={k} name="cov-bg" on={bg === k} label={l} pick={() => setBg(k)} />
                  ))}
                </div>
              )}
              {layersOpen && (
                <div className={`grid border-0 border-solid border-line pt-1 ${view === 'map' ? 'border-t' : ''}`}>
                  <span className="px-1.5 pt-0.5 text-cap font-semibold uppercase tracking-wide text-mute">{t('Cameras')}</span>
                  {([['coverage', t('Coverage')], ['priority', t('Priority')]] as const).map(([k, l]) => (
                    <LayerRow key={k} name="cov-layer" on={layer === k} label={l} pick={() => setLayer(k)} info={layer === k ? layerInfo : undefined} />
                  ))}
                  <label className="flex cursor-pointer items-center gap-1.5 rounded-md px-1.5 py-1 hover:bg-card2">
                    <input type="checkbox" className="m-0" checked={showAreas} onChange={(e) => setShowAreas(e.target.checked)} />{t('Work areas')}{areas.length ? ` (${areas.filter((x) => x.status !== 'rejected').length})` : ''}</label>
                  {r?.existing && (
                    <label className="flex cursor-pointer items-center gap-1.5 rounded-md px-1.5 py-1 hover:bg-card2">
                      <input type="checkbox" className="m-0" checked={showExisting} onChange={(e) => setShowExisting(e.target.checked)} />{t('As installed today')}</label>
                  )}
                </div>
              )}
            </section>
          </div>
          {view === 'map' && (
            <aside className={`${card} absolute end-2.5 top-2.5 z-[1100] grid max-w-[260px] gap-1.5 px-3 py-2.5 text-meta`} aria-label={t('Colour scale')}>
              <b className="text-body">{layer === 'coverage' ? t('Camera coverage') : t('Priority')}</b>
              <div className="grid gap-0.5">
                {legend.map(([c, l]) => <span key={l} className="flex items-center gap-1.5 whitespace-nowrap"><i className="inline-block h-3.5 w-4 flex-none rounded-sm" style={{ background: c }} />{t(l)}</span>)}
                <span className="flex items-center gap-1.5 whitespace-nowrap"><i className="inline-block h-3.5 w-4 flex-none rounded-sm border border-dashed border-ink/60" />{t('Existing camera')}</span>
                <span className="flex items-center gap-1.5 whitespace-nowrap"><i className="inline-block h-3.5 w-4 flex-none rounded-sm" style={{ background: CAM_COLORS[0] }} />{t('New camera')}</span>
              </div>
              {showAreas && areas.some((x) => x.status !== 'rejected') && <div className="grid gap-0.5 border-0 border-t border-solid border-line pt-1.5">
                <b className="text-meta">{t('Work areas')}</b>
                {AREA_TYPES.filter((k) => areas.some((x) => x.type === k && x.status !== 'rejected')).map((k) => <span key={k} className="flex items-center gap-1.5 whitespace-nowrap"><i className="inline-block h-3.5 w-4 flex-none rounded-sm border-2 border-solid" style={{ borderColor: AREA_COLOR[k] }} />{t(AREA_LABEL[k])}</span>)}
                <span className="text-cap text-mute">{t('Dashed: to check')}</span>
              </div>}
            </aside>
          )}
          {tool && <span className={`${card} absolute bottom-3 start-1/2 z-[1200] -translate-x-1/2 px-3 py-1.5 text-meta text-sky`}>
            {view === '3d' ? t('Click the camera on the 3D model.') : tool === 'existing' ? t('Click the camera on the map or the 3D model.') : tool === 'area' ? t('Click the corners of the area; click the first corner to finish.') : tool === 'spot' || tool === 'obstacle' ? t('Click on the map to place it.') : t('Click the corners on the map; click the first corner to finish.')}</span>}
        </div></div>

        <aside className="panel">
          <nav className="tabs" aria-label={t('Camera Coverage Optimization')}>
            {tabs.map((k) => <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{k === 'cameras' ? t('Plan') : k === 'existing' ? `${t('Existing')}${inv.some((c) => c.status === 'candidate') ? ' •' : ''}` : k === 'areas' ? `${t('Work areas')}${areas.some((x) => x.status === 'candidate') ? ' •' : ''}` : k === 'methods' ? t('Methods') : k === 'inputs' ? t('Inputs') : t('Site setup')}</button>)}
          </nav>
          <div className="grid gap-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="flex flex-1 items-center gap-1.5 font-semibold"><Cctv size={16} className="text-sky" />{t('Camera plan')}
                <Info>
                  <span className="grid gap-1.5">
                    <span>{t('Where to put cameras so they see the spots where workers face the most heat and hard work. Based on the drone 3D model, the heat maps and where workers were.')}</span>
                    <span>{t('How: a math solver picks which cameras to keep, turn or add. First, busy hot zones are seen clearly enough for the Workload & Activity agent to tell what work is being done. Then the other zones are seen clearly enough to spot workers. Then it keeps the cost and the overlap low.')}</span>
                  </span>
                </Info></span>
              {canManage && <>
                <label className="flex items-center gap-1.5 text-meta text-mute">{t('At most')}
                  <input type="number" min={0} max={60} value={maxNew} placeholder={t('no limit')} onChange={(e) => setMaxNew(e.target.value)} className="w-24" disabled={!!busy} aria-label={t('Maximum number of new cameras (optional)')} />
                  <Info>{t('Optional. Empty: SOLGUARD adds as few cameras as the coverage targets need, at the lowest cost. With a number (or a budget in Site setup) it does the best it can and says which targets are not met.')}</Info></label>
                <button className="primary" disabled={!!busy} onClick={optimize}><Play size={14} className="me-1 align-[-2px]" />{r ? t('Optimize again') : t('Optimize')}</button>
              </>}
            </div>
            {err && <p role="alert" className="m-0 rounded-lg border border-solid border-bad/40 bg-bad/10 px-3 py-2 text-body text-bad">{err}</p>}
            {busy && <p className="busy m-0">{busy}</p>}
            {problems.length > 0 && (
              <div className="grid gap-1 rounded-lg border border-solid border-[#f59e0b]/40 bg-[#f59e0b]/10 px-3 py-2 text-body">
                {problems.map((p) => <span key={p} className="flex items-start gap-2"><AlertTriangle size={15} className="mt-0.5 flex-none text-[#f59e0b]" />{p}</span>)}
              </div>
            )}
            {plan && unmet.length > 0 && (
              <div className="grid gap-1 rounded-lg border border-solid border-bad/40 bg-bad/10 px-3 py-2 text-body">
                {unmet.map((q) => <span key={q.zone} className="flex items-start gap-2"><AlertTriangle size={15} className="mt-0.5 flex-none text-bad" />
                  {t('{z} zones: {a} % reached, target {g} %.', { z: t(q.zone === 'high' ? 'High-priority' : q.zone === 'medium' ? 'Medium-priority' : 'Normal'), a: pct(q.achievedShare), g: pct(q.targetShare) })}{' '}
                  {q.reachableShare != null && q.reachableShare < q.targetShare ? t('No mounting spot can see the rest: add a spot (pole, cabin, crane mast) near the red areas.')
                    : t('Raise the camera limit or the budget, or add mounting spots.')}</span>)}
              </div>
            )}
            {!st && <Skeleton h={68} />}
            {st && !r && !busy && (
              <div className="grid gap-1 rounded-lg border border-solid border-line bg-card2 px-3 py-2 text-body">
                <b>{t('No camera plan yet')}</b>
                <span className="text-meta text-mute">{canManage ? t('1. Record the cameras already on site (Existing). 2. Draw the work zones if there are no heat maps or worker data (Site setup). 3. Press Optimize.') : t('A supervisor who manages this site can run the optimization.')}</span>
              </div>
            )}
            {tab === 'cameras' && r && <CameraList cams={cams} sel={sel} onSel={setSel} edit={!!edit} manual={!!manual} canEdit={canManage && !busy}
              onChange={change} onRecalc={recalc} onReset={reset} selected={selected} plan={plan} s={s} />}
            {tab === 'existing' && st && <Inventory aid={a.id} cams={inv} canManage={canManage && !busy} onChanged={reloadInventory} placing={tool === 'existing'}
              onPlace={() => setTool(tool === 'existing' ? null : 'existing')} draft={draft} setDraft={setDraft} sel={sel} onSel={setSel}
              sitePhotos={st?.sitePhotos} detecting={(st?.detecting?.[0] as { id?: string } | undefined)?.id ?? null} />}
            {tab === 'areas' && st && <WorkAreas aid={a.id} areas={areas} last={st.areaSearch} searching={(st.areaSearching?.[0] as { id?: string } | undefined)?.id ?? null}
              canManage={canManage && !busy} onChanged={reloadAreas} sel={selArea} onSel={setSelArea} prio={areaPrio} onPrio={setAreaPrio}
              editing={editArea} onEdit={(id) => { setEditArea(id); if (id) { setView('map'); setShowAreas(true) } }} onSaveOutline={saveOutline}
              drawing={drawArea} onDraw={(k) => { setDrawArea(k); setTool(k ? 'area' : null); if (k) setView('map') }} />}
            {tab === 'methods' && r && <Methods r={r} />}
            {tab === 'inputs' && r && <Inputs r={r} />}
            {tab === 'setup' && setup && st && <Setup setup={setup} upd={upd} tool={tool} setTool={setTool} dirty={dirty} onSave={saveSetup} st={st} />}
          </div>
        </aside>
      </main>
    </div>
  )
}

/** One row of the layer card, as on the heat map: a radio, the name, and (i) for what it shows. */
function LayerRow({ name, on, label, pick, info }: { name: string; on: boolean; label: string; pick: () => void; info?: string }) {
  const { t } = useT()
  const [open, setOpen] = useState(false)
  return (
    <div className="grid">
      <div className={`flex items-center gap-1.5 rounded-md px-1.5 py-1 ${on ? 'bg-accent/12' : 'hover:bg-card2'}`}>
        <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-1.5">
          <input type="radio" name={name} checked={on} onChange={pick} className="m-0" />
          <span className={`truncate ${on ? 'font-semibold' : ''}`}>{label}</span>
        </label>
        {info && <button className="grid h-5 w-5 flex-none place-items-center rounded-full border-0 bg-transparent p-0 text-mute hover:text-accent"
          aria-label={t('What is this? {l}', { l: label })} title={t('What is this?')} onClick={() => setOpen(!open)}><CircleAlert size={14} /></button>}
      </div>
      {open && info && <div className="mx-1 mb-1 rounded-lg border border-solid border-line bg-card2 px-2.5 py-2" role="note">{info}</div>}
    </div>
  )
}

function CovMap({ a, layer, layerV, manualLayer, setup, tool, onPlaced, cams, existing, spots, blind, sel, onSel, canEdit, onMove, inv, ortho, areas, selArea, onSelArea, drawColor, editArea, outline }: {
  a: Analysis; layer: 'coverage' | 'priority'; layerV: number; manualLayer: { url: string; bounds: [[number, number], [number, number]] } | null
  setup: CovSettings | null; tool: Tool; onPlaced: (k: Exclude<Tool, null>, v: L.LatLng | GeoJSON.Feature) => void; cams: CovCamera[]; existing: CovCamera[]; spots: CovResult['spots']
  blind: CovSummary['blindSpots']; sel: string | null; onSel: (id: string) => void; canEdit: boolean; onMove: (id: string, lat: number, lon: number) => void
  inv: InvCamera[]; ortho: boolean; areas: WorkArea[]; selArea: string | null; onSelArea: (id: string) => void; drawColor?: string
  editArea: string | null; outline: React.MutableRefObject<(() => GeoJSON.Polygon | null) | null>
}) {
  const areaG = useRef<L.LayerGroup | null>(null)
  const [ready, setReady] = useState(0)   // the overlays are drawn once the map exists (also after 3D -> Map)
  const { t: tr } = useT()
  useEffect(() => {  // site work areas: dashed while they are suggestions, solid once confirmed
    const g = areaG.current
    if (!g) return
    g.clearLayers()
    outline.current = null
    for (const x of areas) {
      const c = AREA_COLOR[x.type]
      if (x.id === editArea) {   // its corners can be dragged; the panel saves the new outline
        const ring = x.geometry.coordinates[0].slice(0, -1).map(([lo, la]) => L.latLng(la, lo))
        const p = L.polygon(ring, { color: c, weight: 3, fillColor: c, fillOpacity: 0.2 }).addTo(g)
        p.pm.enable({ snappable: false, allowSelfIntersection: false })
        outline.current = () => p.toGeoJSON().geometry as GeoJSON.Polygon
        map.current?.fitBounds(p.getBounds(), { padding: [80, 80], maxZoom: 20 })
        continue
      }
      L.geoJSON(x.geometry, { style: { color: c, weight: x.id === selArea ? 4 : 2.5, dashArray: x.status === 'candidate' ? '6 4' : undefined, fillColor: c, fillOpacity: x.id === selArea ? 0.25 : 0.1 } })
        .bindTooltip(`${x.id} · ${tr(AREA_LABEL[x.type])}${x.status === 'candidate' ? ` · ${tr('to check')}` : ''}`, { sticky: true })
        .on('click', () => onSelArea(x.id)).addTo(g)
    }
  }, [areas, selArea, onSelArea, tr, ready, editArea, outline])
  const { t } = useT()
  const host = useRef<HTMLDivElement>(null)
  const map = useRef<L.Map | null>(null)
  const over = useRef<L.Layer | null>(null)
  const marks = useRef<L.LayerGroup | null>(null)
  const setupG = useRef<L.LayerGroup | null>(null)
  useEffect(() => {  // supervisor's spots, obstacles and zones
    const g = setupG.current
    if (!g) return
    g.clearLayers()
    for (const z of setup?.zones ?? []) L.geoJSON(z.geometry, { style: { color: ZONE_COLOR[z.class], weight: 2, fillOpacity: 0.12 }, interactive: false }).addTo(g)
    for (const m of setup?.mounts ?? []) L.circleMarker([m.lat, m.lon], { radius: 6, color: '#38bdf8', weight: 2, fillOpacity: 0.5 }).bindTooltip(`${m.name} · ${m.heightM} m`).addTo(g)
    for (const o of setup?.obstacles ?? []) L.circleMarker([o.lat, o.lon], { radius: 6, color: '#ef4444', weight: 2, fillOpacity: 0.5 }).bindTooltip(`${t('Obstacle')} · ${o.h} m`).addTo(g)
    for (const c of inv) {  // existing cameras of the inventory: square marks, candidates dashed in amber
      if (c.lat == null || c.lon == null || c.status === 'rejected') continue
      const col = STATUS_COLOR[c.status]
      if (c.pan != null && c.hfov != null && c.status === 'confirmed') L.polygon(wedge({ lat: c.lat, lon: c.lon, pan: c.pan, lens: { hfov: Math.min(c.hfov, 359) } }, 25), { color: '#e2e8f0', weight: 1, dashArray: '4 3', fillOpacity: 0.04, interactive: false }).addTo(g)
      const icon = L.divIcon({ className: '', html: `<span class="h3d-tag" style="background:#0b1220;color:${col};border:1.5px ${c.status === 'candidate' ? 'dashed' : 'solid'} ${col}">${c.id}</span>`, iconAnchor: [18, 10] })
      L.marker([c.lat, c.lon], { icon, title: `${c.id} · ${c.status}` }).on('click', () => onSel(c.id)).addTo(g)
    }
  }, [setup, t, inv, onSel, ready])
  useEffect(() => {  // placing a spot / obstacle (a click) or drawing a zone (polygon)
    const m = map.current
    if (!m || !tool) return
    if (tool === 'spot' || tool === 'obstacle' || tool === 'existing') {
      m.getContainer().style.cursor = 'crosshair'
      const pick = (e: L.LeafletMouseEvent) => onPlaced(tool, e.latlng)
      m.once('click', pick)
      return () => { m.off('click', pick); m.getContainer().style.cursor = '' }
    }
    let done = false
    m.pm.enableDraw('Polygon', { snappable: false, pathOptions: { color: tool === 'area' ? drawColor ?? '#22d3ee' : ZONE_COLOR[tool as 'high' | 'medium' | 'keepout'] } })
    const made = (e: { layer: L.Layer }) => { done = true; const f = (e.layer as L.Polygon).toGeoJSON() as GeoJSON.Feature; m.removeLayer(e.layer); onPlaced(tool, f) }
    m.once('pm:create', made)
    return () => { m.off('pm:create', made); if (!done) m.pm.disableDraw() }
  }, [tool, onPlaced, drawColor])
  useEffect(() => {
    const m = L.map(host.current!, { zoomControl: true, attributionControl: true, zoomSnap: 0.25, maxZoom: 21 })
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
      maxZoom: 21, maxNativeZoom: 19, attribution: 'Imagery © Esri, Maxar, Earthstar Geographics',
    }).addTo(m)   // the same satellite background as the heat map and the Digital Twin
    m.createPane('ortho').style.zIndex = '300'
    m.createPane('cov').style.zIndex = '350'
    map.current = m
    marks.current = L.layerGroup().addTo(m)
    setupG.current = L.layerGroup().addTo(m)
    areaG.current = L.layerGroup().addTo(m)
    const b = a.bounds
    m.fitBounds(b, { padding: [40, 40] })
    let gone = false
    api.orthoBounds(a.id).then((ob) => { if (!gone) L.imageOverlay(api.orthoUrl(a.id), ob, { pane: 'ortho', interactive: false }).addTo(m) }).catch(() => undefined)
    L.geoJSON(a.boundary, { style: { color: '#ffffff', weight: 1.5, dashArray: '6 4', fill: false }, interactive: false }).addTo(m)
    setReady((v) => v + 1)
    const ro = new ResizeObserver(() => m.invalidateSize())
    ro.observe(host.current!)
    return () => { gone = true; ro.disconnect(); m.remove(); map.current = null }
  }, [a.id, a.bounds, a.boundary])
  useEffect(() => {
    let gone = false, url = ''
    const show = (u: string, b: [[number, number], [number, number]]) => {
      over.current?.remove()
      over.current = L.imageOverlay(u, b, { pane: 'cov', opacity: 0.72, className: 'pixelated', interactive: false }).addTo(map.current!)
    }
    if (manualLayer && layer === 'coverage') { if (map.current) show(manualLayer.url, manualLayer.bounds); return }
    api.coverageLayer(a.id, layer).then((l) => {
      url = l.url
      if (gone || !map.current) return URL.revokeObjectURL(url)
      show(l.url, l.bounds)
    }).catch(() => undefined)
    return () => { gone = true; if (url) setTimeout(() => URL.revokeObjectURL(url), 2000) }
  }, [a.id, layer, layerV, manualLayer])
  useEffect(() => {
    const g = marks.current
    if (!g) return
    g.clearLayers()
    for (const sp of spots) {
      L.circleMarker([sp.lat, sp.lon], { radius: 3, color: sp.feasibility.status === 'verified' ? '#22c55e' : '#cbd5e1', weight: 1, fillOpacity: 0.6 })
        .bindTooltip(`${sp.label} · ${sp.heightM} m · ${sp.feasibility.status === 'verified' ? t('verified') : t('unverified')}`).addTo(g)
    }
    for (const c of existing) {
      L.polygon(wedge(c, c.detectRangeM), { color: '#e2e8f0', weight: 1, dashArray: '4 3', fillOpacity: 0.05 }).addTo(g)
      L.circleMarker([c.lat, c.lon], { radius: 6, color: '#e2e8f0', weight: 2, fillOpacity: 0.3 }).bindTooltip(`${c.id} · ${t('existing')}`).addTo(g)
    }
    cams.forEach((c, i) => {
      const col = CAM_COLORS[i % CAM_COLORS.length]
      L.polygon(wedge(c, c.detectRangeM), { color: col, weight: c.id === sel ? 3 : 1.5, fillOpacity: c.id === sel ? 0.18 : 0.08 }).on('click', () => onSel(c.id)).addTo(g)
      const icon = L.divIcon({ className: '', html: `<span class="h3d-tag" style="background:${col};color:#0b1220">${c.id}</span>`, iconAnchor: [12, 10] })
      const mk = L.marker([c.lat, c.lon], { icon, draggable: canEdit, title: `${c.id}: ${c.label}` }).on('click', () => onSel(c.id))
      mk.on('dragend', () => { const p = mk.getLatLng(); onMove(c.id, p.lat, p.lng) })
      mk.addTo(g)
    })
    for (const b of blind.filter((x) => x.highAreaM2 > 0)) {
      L.circleMarker([b.lat, b.lon], { radius: 9, color: '#ef4444', weight: 2, fill: false, dashArray: '3 3' })
        .bindTooltip(t('Blind spot: {m} m², {h} m² high priority', { m: b.areaM2, h: b.highAreaM2 })).addTo(g)
    }
  }, [cams, existing, spots, blind, sel, canEdit, onSel, onMove, t, ready])
  useEffect(() => { const p = map.current?.getPane('ortho'); if (p) p.style.visibility = ortho ? '' : 'hidden' }, [ortho])
  return <div ref={host} className="absolute inset-0" />
}

const ACTION_LABEL: Record<string, string> = { retain: 'Keep', reorient: 'Re-aim', install: 'Install', 'not needed': 'Not needed', 'not simulated': 'Not simulated' }

function CameraList({ cams, sel, onSel, edit, manual, canEdit, onChange, onRecalc, onReset, selected, plan, s }: {
  cams: CovCamera[]; sel: string | null; onSel: (id: string) => void; edit: boolean; manual: boolean; canEdit: boolean
  onChange: (id: string, p: Partial<CovCamera>) => void; onRecalc: () => void; onReset: () => void; selected: CovCamera | null
  plan?: CovResult['plan']; s?: CovSummary
}) {
  const { t } = useT()
  const idle = plan?.existing.filter((x) => x.action === 'not needed' || x.action === 'not simulated') ?? []
  return (
    <div className="grid gap-2">
      {(edit || manual) && (
        <div className="flex flex-wrap items-center gap-2 rounded-lg border border-solid border-sky/40 bg-sky/10 px-2.5 py-1.5 text-meta">
          <span className="flex-1">{edit ? t('Cameras moved: recalculate to see the new coverage.') : t('Showing your layout, not the optimized one.')}</span>
          {edit && <button className="small primary" onClick={onRecalc}><RotateCcw size={12} className="me-1 align-[-2px]" />{t('Recalculate')}</button>}
          <button className="small" onClick={onReset}>{t('Back to recommended')}</button>
        </div>
      )}
      {canEdit && !edit && !manual && <p className="m-0 text-cap text-mute">{t('Drag a camera on the map or change its direction below, then recalculate.')}</p>}
      <table className="tbl">
        <thead><tr><th>{t('Camera')}</th><th>{t('Plan')}</th><th>{t('Type')}</th><th>{t('Height')}</th><th>{t('Pan / tilt')}</th><th>{t('Activity, high zones')}</th></tr></thead>
        <tbody>
          {cams.map((c, i) => (
            <tr key={c.id} onClick={() => onSel(c.id)} className={`cursor-pointer ${c.id === sel ? 'bg-card2' : ''}`}>
              <td><i className="me-1.5 inline-block h-2.5 w-2.5 rounded-full" style={{ background: c.role === 'existing' ? '#e2e8f0' : CAM_COLORS[i % CAM_COLORS.length] }} />{c.id}</td>
              <td>{c.action ? <Pill c={ACTION_COLOR[c.action]}>{t(ACTION_LABEL[c.action])}</Pill> : '–'}</td>
              <td className="max-w-[150px] truncate" title={c.lens.name}>{c.lens.name}</td>
              <td>{c.heightM} m</td><td>{Math.round(c.pan)}° / {Math.round(c.tilt)}°</td>
              <td>{(c.highActivityM2 ?? 0).toLocaleString()} m²</td>
            </tr>
          ))}
          {idle.map((x) => (
            <tr key={x.id} className="text-mute"><td>{x.id}</td><td><Pill c={ACTION_COLOR[x.action]}>{t(ACTION_LABEL[x.action])}</Pill></td>
              <td colSpan={4} className="text-meta">{reasonText(t, x.why)}</td></tr>
          ))}
        </tbody>
      </table>
      {plan && (
        <span className="text-meta text-mute">{t('{e} existing in use, {n} new · new cameras {c} $, re-aiming {r} $, total {tot} $', { e: plan.totals.existingKept + plan.totals.existingReoriented,
          n: plan.totals.newCameras, c: plan.totals.newCost.toLocaleString(), r: plan.totals.reorientCost.toLocaleString(), tot: plan.totals.totalCost.toLocaleString() })}</span>
      )}
      {s?.byClass && (
        <>
          <b className="text-cap uppercase tracking-[.06em] text-mute">{t('Coverage by zone')}</b>
          <table className="tbl">
            <thead><tr><th>{t('Zone')}</th><th>{t('Area')}</th><th>{t('Activity recognizable')}</th><th>{t('Worker detectable')}</th><th>{t('Not covered')}</th></tr></thead>
            <tbody>
              {([...(['high', 'medium', 'normal'] as const).filter((k) => s.byClass?.[k]).map((k) => [t(k === 'high' ? 'High priority' : k === 'medium' ? 'Medium priority' : 'Normal'), s.byClass![k]!] as const),
                ...Object.entries(s.byZone ?? {}).map(([k, v]) => [`${t('Zone {n}', { n: k.match(/\d+/)?.[0] ?? '' })} · ${t(k.endsWith('(high)') ? 'high' : 'medium')}`, v] as const)]).map(([name, v]) => (
                <tr key={name}><td>{name}</td><td>{v.areaM2.toLocaleString()} m²</td><td>{pct(v.recognize)} %</td><td>{pct(v.detect)} %</td><td>{v.uncoveredM2.toLocaleString()} m²</td></tr>
              ))}
            </tbody>
          </table>
        </>
      )}
      {selected && (
        <div className="grid gap-1.5 rounded-lg border border-solid border-line p-2.5 text-body">
          <b>{selected.id} · {selected.label}</b>
          {selected.why && <span className="text-meta">{reasonText(t, selected.why, selected.lens.name)}</span>}
          <span className="text-meta text-mute">{selected.lat.toFixed(6)}, {selected.lon.toFixed(6)} · {selected.lens.name}{selected.medianDistanceM != null ? ` · ${t('median distance to workers {d} m', { d: selected.medianDistanceM })}` : ''}</span>
          <dl className="m-0 grid grid-cols-2 gap-x-3 gap-y-0.5 text-meta">
            <dt className="text-mute">{t('Field of view')}</dt><dd className="m-0">{Math.round(selected.lens.hfov)}° × {Math.round(selected.lens.vfov)}°</dd>
            <dt className="text-mute">{t('Worker detectable up to')}</dt><dd className="m-0">{selected.detectRangeM} m</dd>
            <dt className="text-mute">{t('Activity recognizable up to')}</dt><dd className="m-0">{selected.recognizeRangeM} m</dd>
            <dt className="text-mute">{t('Area seen')}</dt><dd className="m-0">{selected.areaM2.geometric.toLocaleString()} m²</dd>
            <dt className="text-mute">{t('Workers detectable on')}</dt><dd className="m-0">{selected.areaM2.detect.toLocaleString()} m² ({t('{m} m² high priority', { m: selected.highAreaM2.toLocaleString() })})</dd>
            <dt className="text-mute">{t('Activity recognizable on')}</dt><dd className="m-0">{selected.areaM2.recognize.toLocaleString()} m²</dd>
            <dt className="text-mute">{t('Hidden behind obstacles')}</dt><dd className="m-0">{selected.areaM2.blocked.toLocaleString()} m²</dd>
            {selected.cost != null && <><dt className="text-mute">{t('Cost (camera + mounting)')}</dt><dd className="m-0">{selected.cost.toLocaleString()} $</dd></>}
          </dl>
          {selected.feasibility && (
            <div className="grid gap-0.5 text-meta">
              <b className="text-cap uppercase tracking-[.06em] text-mute">{t('Installation')}</b>
              <span>{t('Structure')}: {selected.feasibility.structure} · {t('Power')}: {selected.feasibility.power} · {t('Network')}: {selected.feasibility.network} · {t('Access')}: {selected.feasibility.access}</span>
              <span className="text-mute">{selected.feasibility.protection}</span>
              {selected.feasibility.status !== 'verified' && <span className="text-[#f59e0b]">{t('Unverified candidate: check power, network and access on site before installing.')}</span>}
            </div>
          )}
          {canEdit && (
            <div className="grid gap-1 text-meta">
              {([['pan', 0, 359, 5], ['tilt', 0, 60, 1], ['heightM', 2, 30, 0.5]] as const).map(([k, lo, hi, step]) => (
                <label key={k} className="grid grid-cols-[90px_1fr_48px] items-center gap-2">
                  <span className="text-mute">{k === 'pan' ? t('Direction') : k === 'tilt' ? t('Tilt down') : t('Height')}</span>
                  <input type="range" min={lo} max={hi} step={step} value={selected[k]} onChange={(e) => onChange(selected.id, { [k]: +e.target.value })} />
                  <span>{selected[k]}{k === 'heightM' ? ' m' : '°'}</span>
                </label>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function Methods({ r }: { r: CovResult }) {
  const { t } = useT()
  const rows = r.comparison.methods ?? []
  const p = r.plan
  const name = (m: string) => (m.startsWith('MILP') ? t('Exact optimization (MILP)') : t(m))
  return (
    <div className="grid gap-3 text-body">
      <span className="flex items-center gap-1.5">{t('Recommended')}: <b>{t('Exact optimization (MILP)')}</b>
        <Info>{t('The solver checks every combination implicitly and proves its answer is the best for the targets and limits given. The greedy and genetic methods (used before) are shown for comparison on the same camera options; they can miss better layouts.')}</Info></span>
      <table className="tbl">
        <thead><tr><th>{t('Method')}</th><th>{t('High zones: activity')}</th><th>{t('Medium zones: detection')}</th><th>{t('New cameras')}</th><th>{t('Cost')}</th><th>{t('Time')}</th></tr></thead>
        <tbody>{rows.map((x) => <tr key={x.method}><td>{name(x.method)}</td><td>{pct(x.high)} %</td><td>{pct(x.medium)} %</td><td>{x.newCameras}</td><td>{x.cost.toLocaleString()} $</td><td>{x.seconds} s</td></tr>)}</tbody>
      </table>
      {p && (
        <>
          <b className="text-cap uppercase tracking-[.06em] text-mute">{t('Targets')}</b>
          <table className="tbl">
            <thead><tr><th>{t('Zone')}</th><th>{t('Must be')}</th><th>{t('Target')}</th><th>{t('Reached')}</th><th /></tr></thead>
            <tbody>{p.requirements.map((q) => (
              <tr key={q.zone}><td>{t(q.zone === 'high' ? 'High priority' : q.zone === 'medium' ? 'Medium priority' : 'Normal')}</td>
                <td>{t(q.level === 'recognize' ? 'activity recognizable' : 'worker detectable')}</td><td>{pct(q.targetShare)} %</td><td>{pct(q.achievedShare)} %</td>
                <td>{q.met ? <Pill c={GREEN}>{t('met')}</Pill> : <Pill c={RED}>{t('not met')}</Pill>}</td></tr>
            ))}</tbody>
          </table>
          <b className="flex items-center gap-1.5 text-cap uppercase tracking-[.06em] text-mute">{t('Solver steps')}
            <Info>{t('Each step keeps what the step before reached and then improves the next goal: high zones, medium zones, cost, then extra coverage with less overlap.')}</Info></b>
          <table className="tbl">
            <tbody>{p.phases.map((ph) => <tr key={ph.phase}><td>{t(ph.phase.replace(/ \(.*\)$/, ''))}</td><td>{t(ph.status)}{ph.gap ? ` · ${t('gap')} ${pct(ph.gap)} %` : ''}</td><td>{ph.seconds} s</td></tr>)}</tbody>
          </table>
        </>
      )}
      <span className="flex items-center gap-1.5 text-meta text-mute"><Timer size={13} />{t('{s} s in total, {c} camera options ({u} useful) on {n} cells', { s: r.runtime.totalSeconds, c: r.runtime.configurations.toLocaleString(), u: (r.runtime.useful ?? r.runtime.configurations).toLocaleString(), n: r.runtime.cells.toLocaleString() })}</span>
    </div>
  )
}

function Inputs({ r }: { r: CovResult }) {
  const { t } = useT()
  const rows = useMemo(() => [...r.inputs.map((x) => ({ name: x.input, ok: x.available, note: x.note })), ...r.priority.report.map((x) => ({ name: x.layer, ok: x.available, note: x.note }))], [r])
  return (
    <div className="grid gap-2 text-body">
      <table className="tbl">
        <tbody>{rows.map((x) => <tr key={x.name}><td>{x.ok ? <Pill c={GREEN}>{t('used')}</Pill> : <Pill c={ORANGE}>{t('missing')}</Pill>}</td><td>{x.name}</td><td className="text-meta text-mute">{x.note}</td></tr>)}</tbody>
      </table>
      <span className="text-meta">{t('Priority cells: {h} high, {m} medium, {n} normal (1 m²)', { h: r.priority.counts.high.toLocaleString(), m: r.priority.counts.medium.toLocaleString(), n: r.priority.counts.normal.toLocaleString() })}</span>
      <span className="text-meta text-mute">{t('Not in the drone model: thin or moving objects (crane booms, cables, machines). Their height and position change, so they are not obstacles here unless drawn.')}</span>
      <span className="text-meta text-mute">{r.lens.name}: {t('typical datasheet values; check your camera.')}</span>
    </div>
  )
}

type Req = { level: string; share: number }
function Settings({ setup, upd, st }: { setup: CovSettings; upd: (f: (x: CovSettings) => CovSettings) => void; st: CovState }) {
  const { t } = useT()
  const d = st.defaults as Record<string, unknown>
  const c = setup.config as Record<string, unknown>
  const get = <T,>(k: string): T => (k in c ? c[k] : d[k]) as T
  const set = (k: string, v: unknown) => upd((x) => ({ ...x, config: { ...x.config, [k]: v } }))
  const req = get<Record<string, Req>>('requirements')
  const solver = get<Record<string, number | boolean>>('solver')
  const lenses = get<string[]>('lenses')
  const num = (label: string, v: number | null, on: (n: number | null) => void, unit: string, info?: string, opt = false) => (
    <label className="grid grid-cols-[1fr_92px_28px] items-center gap-2"><span className="flex items-center gap-1 text-mute">{label}{info && <Info>{info}</Info>}</span>
      <input type="number" value={v ?? ''} placeholder={opt ? t('none') : ''} onChange={(e) => on(e.target.value === '' ? (opt ? null : 0) : +e.target.value)} /><span className="text-cap text-mute">{unit}</span></label>
  )
  return (
    <div className="grid gap-2 text-meta">
      <b className="flex items-center gap-1.5 text-cap uppercase tracking-[.06em] text-mute"><SlidersHorizontal size={13} />{t('Optimizer settings')}</b>
      <span className="text-mute">{t('Camera types the plan may install')}</span>
      <span className="flex flex-wrap gap-x-3 gap-y-1">
        {Object.entries(st.lenses).map(([k, l]) => (
          <label key={k} className="flex items-center gap-1"><input type="checkbox" checked={lenses.includes(k)}
            onChange={(e) => set('lenses', e.target.checked ? [...lenses, k] : lenses.filter((x) => x !== k))} />{l.name} · {l.price} $</label>
        ))}
      </span>
      {num(t('Budget'), get<number | null>('budget'), (v) => set('budget', v), '$', t('Optional: new cameras, installation and re-aiming together.'), true)}
      {num(t('High zones: activity recognizable on'), Math.round((req.high?.share ?? 0) * 100), (v) => set('requirements', { ...req, high: { level: 'recognize', share: Math.min(1, Math.max(0, (v ?? 0) / 100)) } }), '%',
        t('Share of the high-priority zones (heat + workers) where the Workload & Activity agent must be able to recognize the activity: whole body in view, sharp enough and not seen from straight above.'))}
      {num(t('Medium zones: workers detectable on'), Math.round((req.medium?.share ?? 0) * 100), (v) => set('requirements', { ...req, medium: { level: 'detect', share: Math.min(1, Math.max(0, (v ?? 0) / 100)) } }), '%')}
      {num(t('Detection sharpness'), get<number>('detect_ppm'), (v) => set('detect_ppm', v ?? 25), 'px/m', t('Pixels per metre on a worker to find them (IEC 62676-4 detection: 25).'))}
      {num(t('Activity sharpness'), get<number>('recognize_ppm'), (v) => set('recognize_ppm', v ?? 62.5), 'px/m', t('Pixels per metre to recognize the work (IEC 62676-4 observation: 62.5, about 106 px for a 1.7 m worker).'))}
      {num(t('Steepest view for activity'), get<number>('activity_max_depression_deg'), (v) => set('activity_max_depression_deg', v ?? 60), '°', t('Looking down more steeply than this hides arms and legs, so the activity does not count as recognizable.'))}
      {num(t('Tolerance when a target cannot be reached'), Math.round(Number(solver.coverage_slack ?? 0) * 1000) / 10, (v) => set('solver', { ...solver, coverage_slack: Math.min(0.2, Math.max(0, (v ?? 0) / 100)) }), '%',
        t('If no layout can reach a target, the plan may stay this share of the zone below the best possible instead of buying cameras for the last few square metres. A target that can be reached is always met.'))}
      {num(t('Cost per extra camera (tie-break)'), Number(solver.count_cost), (v) => set('solver', { ...solver, count_cost: v ?? 0 }), '$', t('Added to each new camera so that, at equal price, fewer cameras win.'))}
      {num(t('Overlap weight'), Number(solver.overlap_weight), (v) => set('solver', { ...solver, overlap_weight: v ?? 0 }), '', t('In the last step: how much a cell seen twice on normal or medium ground counts against a layout.'))}
      {num(t('Re-aiming an existing camera'), get<number>('reorient_cost'), (v) => set('reorient_cost', v ?? 0), '$', t('Technician visit to turn a camera on its bracket (motorized PTZ: free).'))}
      <span className="text-cap text-mute">{t(st.priceNote)}</span>
    </div>
  )
}

function Setup({ setup, upd, tool, setTool, dirty, onSave, st }: {
  setup: CovSettings; upd: (f: (x: CovSettings) => CovSettings) => void; tool: Tool; setTool: (t: Tool) => void; dirty: boolean; onSave: () => void; st: CovState
}) {
  const { t } = useT()
  const yn = ['unknown', 'yes', 'no'] as const
  const label = (v: string) => (v === 'yes' ? t('yes') : v === 'no' ? t('no') : t('unknown'))
  const btn = (k: Exclude<Tool, null>, text: string) => <button className={`small ${tool === k ? 'primary' : ''}`} onClick={() => setTool(tool === k ? null : k)}>{text}</button>
  return (
    <div className="grid gap-3 text-body">
      <span className="text-meta text-mute">{t('Add what the drone model cannot know, then save and optimize again.')}</span>
      <div className="flex flex-wrap gap-1.5">
        {btn('spot', t('+ Mounting spot'))}{btn('obstacle', t('+ Obstacle (crane, container)'))}
        {btn('high', t('+ High-priority zone'))}{btn('medium', t('+ Medium zone'))}{btn('keepout', t('+ Keep-out zone'))}
      </div>
      {tool && <span className="text-meta text-sky">{tool === 'spot' || tool === 'obstacle' ? t('Click on the map to place it.') : t('Click the corners on the map; click the first corner to finish.')}</span>}
      {setup.mounts.length > 0 && <b className="flex items-center gap-1.5 text-cap uppercase tracking-[.06em] text-mute"><MapPin size={13} />{t('Mounting spots')}</b>}
      {setup.mounts.map((m, i) => (
        <div key={m.id} className="grid gap-1 rounded-lg border border-solid border-line p-2">
          <span className="flex items-center gap-1.5">
            <input className="min-w-0 flex-1" value={m.name} onChange={(e) => upd((x) => ({ ...x, mounts: x.mounts.map((y, j) => (j === i ? { ...y, name: e.target.value } : y)) }))} aria-label={t('Name')} />
            <input type="number" className="w-16" min={2} max={60} step={0.5} value={m.heightM} onChange={(e) => upd((x) => ({ ...x, mounts: x.mounts.map((y, j) => (j === i ? { ...y, heightM: +e.target.value } : y)) }))} aria-label={t('Height')} /> m
            <select value={m.kind} onChange={(e) => upd((x) => ({ ...x, mounts: x.mounts.map((y, j) => (j === i ? { ...y, kind: e.target.value } : y)) }))}>
              <option value="user">{t('structure')}</option><option value="pole">{t('pole')}</option><option value="crane">{t('crane mast')}</option>
            </select>
            <button className="small" onClick={() => upd((x) => ({ ...x, mounts: x.mounts.filter((_, j) => j !== i) }))} aria-label={t('Remove')}><Trash2 size={13} /></button>
          </span>
          <span className="flex flex-wrap gap-2 text-meta">
            {(['power', 'network', 'access'] as const).map((k) => (
              <label key={k} className="flex items-center gap-1">{k === 'power' ? t('Power') : k === 'network' ? t('Network') : t('Access')}
                <select value={m[k]} onChange={(e) => upd((x) => ({ ...x, mounts: x.mounts.map((y, j) => (j === i ? { ...y, [k]: e.target.value } : y)) }))}>
                  {yn.map((v) => <option key={v} value={v}>{label(v)}</option>)}
                </select></label>
            ))}
          </span>
        </div>
      ))}
      {setup.obstacles.length > 0 && <b className="flex items-center gap-1.5 text-cap uppercase tracking-[.06em] text-mute"><Wrench size={13} />{t('Obstacles')}</b>}
      {setup.obstacles.map((o, i) => (
        <span key={i} className="flex flex-wrap items-center gap-1.5 text-meta">
          {(['w', 'l', 'h'] as const).map((k) => (
            <label key={k} className="flex items-center gap-1">{k === 'w' ? t('Width') : k === 'l' ? t('Length') : t('Height')}
              <input type="number" className="w-14" min={0.5} max={120} step={0.5} value={o[k]} onChange={(e) => upd((x) => ({ ...x, obstacles: x.obstacles.map((y, j) => (j === i ? { ...y, [k]: +e.target.value } : y)) }))} /> m</label>
          ))}
          <button className="small" onClick={() => upd((x) => ({ ...x, obstacles: x.obstacles.filter((_, j) => j !== i) }))} aria-label={t('Remove')}><Trash2 size={13} /></button>
        </span>
      ))}
      {setup.zones.length > 0 && <b className="text-cap uppercase tracking-[.06em] text-mute">{t('Zones')}</b>}
      {setup.zones.map((z, i) => (
        <span key={i} className="flex items-center gap-1.5 text-meta">
          <i className="h-3 w-3 rounded-sm" style={{ background: ZONE_COLOR[z.class] }} />
          <span className="flex-1">{z.class === 'high' ? t('High-priority zone') : z.class === 'medium' ? t('Medium zone') : t('Keep-out zone (no camera spot)')}</span>
          <button className="small" onClick={() => upd((x) => ({ ...x, zones: x.zones.filter((_, j) => j !== i) }))} aria-label={t('Remove')}><Trash2 size={13} /></button>
        </span>
      ))}
      <Settings setup={setup} upd={upd} st={st} />
      <button className="primary justify-self-start" disabled={!dirty} onClick={onSave}><Save size={14} className="me-1 align-[-2px]" />{dirty ? t('Save') : t('Saved')}</button>
    </div>
  )
}
