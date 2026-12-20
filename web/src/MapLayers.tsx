import { useEffect, useRef, useState } from 'react'
import L from 'leaflet'
import { AlertTriangle, Box, ChevronDown, CircleAlert, Layers, Map as MapIcon } from 'lucide-react'
import { api, twinQuality, url, type Analysis, type Field, type TwinQuality } from './api'
import { bands, CAT_LABEL, fieldInfo, LEGENDS, TWL_ZONE } from './colors'
import { mapRef, showResults } from './HeatMap'
import { useT } from './lang'
import { card } from './kit'

/** What a site map shows: the site's own layers (photo, model, materials) and, on Environmental Heat, the heat maps.
 * The Digital Twin and Environmental Heat use this same panel (mode). */
export type MapLayer = 'photo' | 'ortho' | 'dsm' | 'dtm' | 'ndsm' | 'svf' | 'materials' | 'contours' | 'tmrt' | 'risk' | 'shade'
export type RiskField = 'wbgt' | 'utci' | 'twl'
export const HOURLY: MapLayer[] = ['tmrt', 'risk', 'shade']
const MODEL: MapLayer[] = ['dsm', 'dtm', 'ndsm', 'svf', 'materials']   // drawn from the twin's own images
export const isMapLayer = (x: unknown): x is MapLayer => typeof x === 'string' && ['photo', 'ortho', 'dsm', 'dtm', 'ndsm', 'svf', 'materials', 'contours', 'tmrt', 'risk', 'shade'].includes(x)
export const isRiskField = (x: unknown): x is RiskField => x === 'wbgt' || x === 'utci' || x === 'twl'
/** The value the heat layer (and the 3D view) shows for a choice. */
export const fieldOf = (l: MapLayer, r: RiskField): Field => (l === 'tmrt' ? 'tmrt' : l === 'shade' ? 'shade' : r)

const MATS: [string, string][] = [['#bdbdbd', 'Concrete'], ['#424242', 'Asphalt'], ['#a1887f', 'Soil'], ['#90caf9', 'Metal'], ['#8d6e63', 'Roof'],
  ['#8bc34a', 'Grass'], ['#2e7d32', 'Tree'], ['#ffb300', 'Shade cloth'], ['#ff00ff', 'Unknown']]   // heatsim/materials.py colours
const DSM_RAMP = 'linear-gradient(90deg,rgb(40,70,160),rgb(50,150,170) 25%,rgb(90,180,90) 50%,rgb(230,200,90) 75%,rgb(180,70,50))'
const HEIGHT_RAMP = 'linear-gradient(90deg,rgb(255,245,180),rgb(254,204,92) 15%,rgb(253,141,60) 35%,rgb(227,26,28) 65%,rgb(128,0,38))'
const SVF_RAMP = 'linear-gradient(90deg,rgb(20,30,80),rgb(40,90,170) 30%,rgb(120,170,220) 60%,rgb(210,230,245) 85%,rgb(255,255,255))'

type T = (s: string, p?: Record<string, string | number>) => string
function layerInfo(l: MapLayer, r: RiskField, t: T): { title: string; what: string; use: string; bands?: [string, string, string][] } {
  if (l === 'tmrt' || l === 'risk' || l === 'shade') return fieldInfo(fieldOf(l, r) as Parameters<typeof fieldInfo>[0])
  return {
    photo: { title: t('Photo'), what: t('Satellite imagery of the area (Esri World Imagery), without the drone survey. Its date is not today: use it to find your way around.'), use: t('Context around the site.') },
    ortho: { title: t('Orthophoto'), what: t('The drone photos stitched into one map with true scale and position (WebODM), so distances and areas can be measured on it.'), use: t('The site as it was on the survey day; the base of the material map.') },
    contours: { title: t('CAD contour lines'), what: t('Lines of equal ground height every metre, drawn from the terrain model (thicker every 5 m). Download them as a DXF file for CAD software (AutoCAD, Civil 3D, QGIS), in the terrain model\'s coordinates.'), use: t('Levels and slopes for site planning, drainage and earthworks.') },
    dtm: { title: t('Digital terrain model (DTM)'), what: t('The bare ground under buildings, trees and machines (metres above sea level), estimated from the surface model.'), use: t('Heights above ground, slopes and where water and people walk.') },
    ndsm: { title: t('Object height'), what: t('How tall everything stands above the ground (surface model minus terrain model): buildings, walls, cranes, trees, stacks.'), use: t('What casts shade and has walls in SOLWEIG.') },
    dsm: { title: t('Digital surface model (DSM)'), what: t('The height of every point the drone saw: ground, buildings, cranes, trees (metres above sea level), from the drone photos.'), use: t('Gives SOLWEIG the shapes that cast shadows and walls that radiate heat.') },
    svf: { title: t('Sky view factor map'), what: t('How much of the sky is visible from each spot, from 0 (sky hidden by walls and trees) to 1 (open sky), computed by UMEP from the surface model.'), use: t('Open sky means more sun by day but cooling at night; narrow spaces trap the heat of hot walls.') },
    materials: { title: t('Surface material map'), what: t('What each surface is made of (concrete, asphalt, soil, metal, grass…), from the orthophoto colours and heights. Rules, not measurements: check and correct it.'), use: t('Each material has its own reflection, heat emission and warming in SOLWEIG.') },
  }[l]
}

/** Inside a site map (Environmental Heat or Digital Twin): map or 3D, the layer menu (each with its explanation),
 * transparency, and one colour scale. */
export function MapLayers({ mode = 'heat', a, layer, setLayer, risk, setRisk, show3d, setShow3d, can3d, onOpenTwin, kind3d, setKind3d }: {
  mode?: 'heat' | 'twin'; a: Analysis; layer: MapLayer; setLayer: (l: MapLayer) => void; risk: RiskField; setRisk: (r: RiskField) => void
  show3d: boolean; setShow3d: (v: boolean) => void; can3d: boolean; onOpenTwin?: () => void
  kind3d?: 'textured' | 'pointcloud'; setKind3d?: (k: 'textured' | 'pointcloud') => void
}) {
  const { t } = useT()
  const twin = mode === 'twin'
  const [open, setOpen] = useState(true)
  const [info3d, setInfo3d] = useState<'textured' | 'pointcloud' | null>(null)
  const [opacity, setOpacity] = useState(0.9)
  const [q, setQ] = useState<TwinQuality | null>(null)
  const [problems, setProblems] = useState(true)
  const marks = useRef<L.LayerGroup | null>(null)
  const lines = useRef<L.GeoJSON | null>(null)
  useEffect(() => {   // CAD contour lines (vector) from the terrain model
    const map = mapRef.current
    lines.current?.remove(); lines.current = null
    if (!map || show3d || layer !== 'contours') return
    let live = true
    fetch(api.contoursUrl(a.id), { credentials: 'include' }).then(async (r) => {
      if (!r.ok) throw new Error(await r.text())
      const g = await r.json()
      if (!live) return
      lines.current = L.geoJSON(g, {
        style: (ft) => ({ color: ft?.properties?.major ? '#7c2d12' : '#c2410c', weight: ft?.properties?.major ? 2 : 1, opacity: 0.9 }),
        onEachFeature: (ft, l) => l.bindTooltip(`${ft.properties.h} m`, { sticky: true }),
      }).addTo(map)
    }).catch(() => { if (live) setErr(t('This layer is not available for this site.')) })
    return () => { live = false; lines.current?.remove(); lines.current = null }
  }, [a.id, layer, show3d, t])
  const [info, setInfo] = useState<MapLayer | null>(null)
  const [range, setRange] = useState<[number, number] | null>(null)
  const [err, setErr] = useState('')
  const over = useRef<L.ImageOverlay | null>(null)
  const field = fieldOf(layer, risk)

  // the site's own layers on the map (the heat colours and the drone photo come and go with the choice)
  useEffect(() => {
    const map = mapRef.current
    over.current?.remove(); over.current = null
    setRange(null); setErr('')
    const heat = map?.getPane('heat'), ortho = map?.getPane('ortho')
    if (heat) heat.style.visibility = !twin && (show3d || HOURLY.includes(layer)) ? '' : 'hidden'
    if (ortho) ortho.style.visibility = layer === 'photo' && !show3d ? 'hidden' : ''
    if (!map || show3d || !MODEL.includes(layer)) return
    let live = true, obj = ''
    fetch(url(`/analyses/${a.id}/twin-layer/${layer}`), { credentials: 'include' }).then(async (r) => {
      if (!r.ok) throw new Error(await r.text())
      const b = JSON.parse(r.headers.get('X-Bounds') ?? 'null'), rg = JSON.parse(r.headers.get('X-Range') ?? 'null')
      obj = URL.createObjectURL(await r.blob())
      if (!live) return
      over.current = L.imageOverlay(obj, b, { opacity, zIndex: 450 }).addTo(map)
      setRange(rg)
    }).catch(() => { if (live) setErr(t('This layer is not available for this site.')) })
    return () => { live = false; over.current?.remove(); over.current = null; if (obj) URL.revokeObjectURL(obj) }
  }, [a.id, layer, show3d, twin, t])  // eslint-disable-line react-hooks/exhaustive-deps -- opacity applied below without reloading
  useEffect(() => { over.current?.setOpacity(opacity) }, [opacity])
  useEffect(() => {   // the Digital Twin shows the model only: no heat zones or action pins
    showResults(!twin)
    return () => showResults(true)
  }, [twin])
  useEffect(() => () => {   // leaving the page: other pages show the heat and the photo as before
    const map = mapRef.current
    for (const p of ['heat', 'ortho']) { const el = map?.getPane(p); if (el) el.style.visibility = '' }
  }, [])
  // Digital Twin: where the automatic check found something to fix
  useEffect(() => { if (twin) twinQuality(a.id).then(setQ, () => setQ(null)) }, [a.id, twin])
  useEffect(() => {
    const map = mapRef.current
    marks.current?.remove(); marks.current = null
    if (!map || !twin || show3d || !problems || !q) return
    const g = L.layerGroup()
    for (const i of q.items) if (i.where && i.state === 'action') {
      L.circleMarker([i.where.lat, i.where.lon], { radius: 14, color: i.critical ? '#ef4444' : '#f59e0b', weight: 3, fillOpacity: 0.25 }).addTo(g)
    }
    g.addTo(map); marks.current = g
    return () => { g.remove() }
  }, [q, problems, show3d, twin])
  const nProblems = q?.items.filter((i) => i.where && i.state === 'action').length ?? 0

  const items: [MapLayer, string][] = [['photo', t('Photo')], ['ortho', twin ? t('Orthomosaic') : t('Orthophoto')], ['contours', t('CAD contour lines')], ['dsm', t('Digital surface model')], ['dtm', t('Digital terrain model')],
    ['ndsm', t('Object height')], ['svf', t('Sky view factor map')],
    ['materials', t('Surface material map')], ['tmrt', t('Heat radiation map (Tmrt)')], ['risk', t('Heat risk map')], ['shade', t('Shadow map')]]
  const groups: { title: string; keys: MapLayer[]; note?: React.ReactNode }[] = (twin ? [
    { title: t('Background'), keys: ['photo', 'ortho'] as MapLayer[] },
    { title: t('Site model'), keys: ['dsm', 'dtm', 'ndsm', 'svf', 'materials', 'contours'] as MapLayer[] },
  ] : [
    { title: t('Background'), keys: ['photo', 'ortho'] as MapLayer[] },
    { title: t('Site model (read-only)'), keys: ['dsm', 'svf', 'materials'] as MapLayer[],
      note: onOpenTwin && <button className="link small px-1.5" onClick={onOpenTwin}>{t('Check or correct it in the Digital Twin')}</button> },
    { title: t('Heat'), keys: ['tmrt', 'risk', 'shade'] as MapLayer[] },
  ]).filter((g) => !show3d || g.keys.some((k) => HOURLY.includes(k)))
  const label = Object.fromEntries(items) as Record<MapLayer, string>
  const ii = info ? layerInfo(info, risk, t) : null
  return (
    <>
      <div className="absolute start-14 top-2.5 z-[1200] grid w-[250px] max-w-[calc(100%-80px)] gap-1.5">
        <div className="seg !m-0 grid grid-cols-2 bg-card shadow-card [&>button]:justify-center" role="tablist" aria-label={t('View')}>
          <button role="tab" aria-selected={!show3d} className={!show3d ? 'on' : ''} onClick={() => setShow3d(false)}><MapIcon size={14} className="me-1 inline align-[-2px]" />{t('Map')}</button>
          <button role="tab" aria-selected={show3d} className={show3d ? 'on' : ''} disabled={!can3d} onClick={() => { if (!twin && !HOURLY.includes(layer)) setLayer('risk'); setShow3d(true) }}
            title={can3d ? '' : twin ? t('No 3D model from the drone for this site') : t('Heat in 3D needs a usable digital twin')}><Box size={14} className="me-1 inline align-[-2px]" />{twin ? t('3D model') : t('Heat in 3D')}</button>
        </div>
        {twin && show3d && setKind3d && (
          <section className={`${card} grid gap-0 px-1.5 py-1 text-meta`} aria-label={t('3D view')}>
            <span className="flex items-center gap-1.5 px-1.5 py-1 font-semibold"><Box size={14} className="text-accent" />{t('3D view')}</span>
            {([['textured', t('Textured model'), t('The drone photos draped on the 3D surface WebODM built: what the site looks like, buildings, machines and ground.')],
               ['pointcloud', t('Point cloud'), t('The millions of 3D points WebODM matched in the photos, each in its own colour: the raw measurement the surface and terrain models are made from.')]] as const).map(([k, label, what]) => (
              <div key={k} className="grid">
                <div className={`flex items-center gap-1.5 rounded-md px-1.5 py-1 ${(kind3d ?? 'textured') === k ? 'bg-accent/12' : 'hover:bg-card2'}`}>
                  <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-1.5">
                    <input type="radio" name="view-3d" checked={(kind3d ?? 'textured') === k} onChange={() => setKind3d(k)} className="m-0" />
                    <span className={`truncate ${(kind3d ?? 'textured') === k ? 'font-semibold' : ''}`}>{label}</span>
                  </label>
                  <button className="grid h-5 w-5 flex-none place-items-center rounded-full border-0 bg-transparent p-0 text-mute hover:text-accent"
                    aria-label={t('What is this? {l}', { l: label })} title={t('What is this?')} onClick={() => setInfo3d(info3d === k ? null : k)}><CircleAlert size={14} /></button>
                </div>
                {info3d === k && <div className="mx-1 mb-1 rounded-lg border border-solid border-line bg-card2 px-2.5 py-2" role="note">{what}</div>}
              </div>
            ))}
          </section>
        )}
        {!(twin && show3d) && <section className={`${card} grid gap-0 px-1.5 py-1 text-meta`} aria-label={t('Map layers')}>
          <button className="flex items-center gap-1.5 border-0 bg-transparent px-1.5 py-1 text-start font-semibold" onClick={() => setOpen(!open)} aria-expanded={open}>
            <Layers size={14} className="text-accent" /><span className="flex-1">{t('Map layers')}</span><ChevronDown size={14} className={open ? 'rotate-180' : ''} /></button>
          {open && groups.map((g) => (
            <div key={g.title} className="grid border-0 border-t border-solid border-line pt-1 first-of-type:border-t-0">
              <span className="px-1.5 pt-0.5 text-cap font-semibold uppercase tracking-wide text-mute">{g.title}</span>
              {g.keys.map((k) => (
            <div key={k} className="grid">
              <div className={`flex items-center gap-1.5 rounded-md px-1.5 py-1 ${layer === k ? 'bg-accent/12' : 'hover:bg-card2'}`}>
                <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-1.5">
                  <input type="radio" name="map-layer" checked={layer === k} onChange={() => setLayer(k)} className="m-0" />
                  <span className={`truncate ${layer === k ? 'font-semibold' : ''}`}>{label[k]}</span>
                </label>
                <button className="grid h-5 w-5 flex-none place-items-center rounded-full border-0 bg-transparent p-0 text-mute hover:text-accent"
                  aria-label={t('What is this? {l}', { l: label[k] })} title={t('What is this?')} onClick={() => setInfo(info === k ? null : k)}><CircleAlert size={14} /></button>
              </div>
              {k === 'risk' && layer === 'risk' && (
                <div className="seg !m-0 ms-6 me-1 mb-1 !h-7 text-cap" role="tablist" aria-label={t('Heat risk index')}>
                  {(['wbgt', 'utci', ...(a.twlMap ? ['twl'] : [])] as RiskField[]).map((r) => (
                    <button key={r} role="tab" aria-selected={risk === r} className={risk === r ? 'on' : ''} onClick={() => setRisk(r)}>{r.toUpperCase()}</button>))}
                </div>
              )}
              {info === k && ii && (
                <div className="mx-1 mb-1 grid gap-1 rounded-lg border border-solid border-line bg-card2 px-2.5 py-2" role="note">
                  <b>{ii.title}</b><span>{ii.what}</span>
                  {ii.bands && <ul className="m-0 grid list-none gap-0.5 p-0">{ii.bands.map(([l, r, c]) => <li key={l} className="flex items-center gap-1.5"><i className="inline-block h-2.5 w-2.5 flex-none rounded-sm" style={{ background: c }} />{l}<span className="ms-auto text-mute">{r}</span></li>)}</ul>}
                  <span className="text-mute">{ii.use}</span>
                </div>
              )}
            </div>
          ))}
              {g.note}
            </div>
          ))}
          {open && MODEL.includes(layer) && !show3d && (
            <label className="flex items-center gap-1.5 border-0 border-t border-solid border-line px-1.5 pb-0.5 pt-1.5 text-mute">{t('Transparency')}
              <input type="range" min={0.2} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} className="min-w-0 flex-1" aria-label={t('Transparency')} /></label>
          )}
          {open && twin && nProblems > 0 && !show3d && (
            <label className="flex cursor-pointer items-center gap-1.5 border-0 border-t border-solid border-line px-1.5 pb-0.5 pt-1.5 font-semibold text-warn">
              <input type="checkbox" className="m-0" checked={problems} onChange={(e) => setProblems(e.target.checked)} /><AlertTriangle size={13} />{t('Problem areas')} ({nProblems})</label>
          )}
          {err && <span className="px-1.5 pb-1 text-bad">{err}</span>}
        </section>}
      </div>
      {!show3d && <Legend layer={layer} field={field} range={range} dxf={api.contoursDxfUrl(a.id)} />}
    </>
  )
}

/** The one colour scale of the map (top right): what the colours of the chosen layer mean. */
function Legend({ layer, field, range, dxf }: { layer: MapLayer; field: Field; range: [number, number] | null; dxf: string }) {
  const { t } = useT()
  const box = (title: string, body: React.ReactNode) => (
    <aside className={`${card} absolute end-2.5 top-2.5 z-[1100] grid max-w-[260px] gap-1.5 px-3 py-2.5 text-meta`} aria-label={t('Colour scale')} dir="ltr"><b className="text-body">{title}</b>{body}</aside>
  )
  if (layer === 'photo' || layer === 'ortho') return null
  if (layer === 'contours') return box(t('Contour lines (every 1 m)'), (<>
    <span className="flex items-center gap-1.5"><i className="inline-block h-0.5 w-6 bg-[#c2410c]" />{t('every 1 m')}</span>
    <span className="flex items-center gap-1.5"><i className="inline-block h-1 w-6 bg-[#7c2d12]" />{t('every 5 m')}</span>
    <a href={dxf} className="font-semibold text-sky">{t('Download for CAD (DXF)')}</a></>))
  if (layer === 'dsm' || layer === 'dtm' || layer === 'ndsm' || layer === 'svf') return box(
    { dsm: t('Surface height (m)'), dtm: t('Ground height (m)'), ndsm: t('Object height (m)'), svf: t('Sky view factor') }[layer], (
    <span className="flex items-center gap-1.5"><span>{range ? range[0] : layer === 'svf' ? 0 : '–'}</span>
      <i className="inline-block h-2.5 w-28 rounded" style={{ background: layer === 'svf' ? SVF_RAMP : layer === 'ndsm' ? HEIGHT_RAMP : DSM_RAMP }} /><span>{range ? range[1] : layer === 'svf' ? 1 : '–'}</span></span>))
  if (layer === 'materials') return box(t('Surface material'), (
    <span className="grid grid-cols-2 gap-x-3 gap-y-0.5">{MATS.map(([c, k]) => <span key={k} className="flex items-center gap-1"><i className="inline-block h-2.5 w-2.5 rounded-sm border border-solid border-line" style={{ background: c }} />{t(k)}</span>)}</span>))
  if (field === 'shade') return box(t('Shadow'), (<>
    <span className="flex items-center gap-1.5"><i className="inline-block h-3 w-3 rounded-sm" style={{ background: 'rgba(30,30,30,.65)' }} />{t('Shade')}</span>
    <span className="flex items-center gap-1.5"><i className="inline-block h-3 w-3 rounded-sm border border-solid border-line" />{t('Sun')}</span></>))
  const leg = LEGENDS[field as keyof typeof LEGENDS]
  const { bounds, colors } = bands(field as keyof typeof LEGENDS)
  const all = colors.map((c, i) => ({ c, i, text: i === 0 ? `< ${bounds[0]}` : i === bounds.length ? `> ${bounds[i - 1]}` : `${bounds[i - 1]}–${bounds[i]}` }))
  const rows = field === 'twl' ? all : all.reverse()   // the most dangerous on top (for TWL: the lowest values)
  return box(`${t(leg.label)}${leg.unit ? ` (${leg.unit})` : ''}`, (
    <div className="grid gap-0.5">{rows.map((r) => (
      <span key={r.c} className="flex items-center gap-1.5 whitespace-nowrap">
        <i className="inline-block h-3.5 w-4 flex-none rounded-sm" style={{ background: r.c }} /><span>{r.text}</span>
        {field === 'wbgt' && <small className="text-mute">{CAT_LABEL[r.i]}</small>}
        {field === 'twl' && <small className="text-mute">{t(TWL_ZONE[r.i])}</small>}
      </span>))}
    </div>))
}
