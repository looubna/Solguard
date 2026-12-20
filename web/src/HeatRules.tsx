import { useEffect, useRef, useState } from 'react'
import L from './leafletGlobal'
import { api, type CooledRest, type HeatRules, type HeatRulesView } from './api'
import { Clock, Flag, Gauge, Phone, Snowflake, SunDim, Thermometer, Timer } from 'lucide-react'
import { useT } from './lang'
import { Info } from './kit'

/** The site's heat rules: country (midday outdoor-work ban, Qatar's WBGT stop, Abu Dhabi's TWL zones) and the planned
 * work/rest regime used for minutes when it is not known whether the worker worked or rested. Every field of the
 * country's rule can be edited (dates change from year to year). */
export const COUNTRY: Record<HeatRules['country'], string> = {
  none: 'No country rule', qatar: 'Qatar', uae: 'United Arab Emirates', abu_dhabi: 'Abu Dhabi (UAE + TWL zones)', saudi: 'Saudi Arabia',
  kuwait: 'Kuwait', oman: 'Oman', bahrain: 'Bahrain',
}
export const REGIME: Record<string, string> = {
  continuous: 'continuous work', '45/15': '45 min work / 15 min rest', '30/30': '30 min work / 30 min rest',
  '15/45': '15 min work / 45 min rest', '20/40': '20 min work / 40 min rest', stop: 'no work in this heat',
}

export function HeatRulesPanel({ aid, onSaved }: { aid: string; onSaved: () => void }) {
  const { t } = useT()
  const [view, setView] = useState<HeatRulesView | null>(null)
  const [r, setR] = useState<HeatRules | null>(null)
  const [custom, setCustom] = useState(false)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => { api.heatRules(aid).then((v) => { setView(v); setR(v.rules) }, (e) => setErr((e as Error).message)) }, [aid])
  if (!view || !r) return <p className="muted">{err || t('Loading…')}</p>
  const pickCountry = (c: HeatRules['country']) => {
    const p = view.presets[c]
    setR({ ...r, country: c, ban: p.ban, wbgtStop: p.wbgtStop, twl: p.twl, source: p.source })
    setCustom(false)
  }
  const ban = r.ban
  const setBan = (k: 'from' | 'to' | 'start' | 'end', v: string) => { setCustom(true); setR({ ...r, ban: { ...(ban ?? { from: '06-15', to: '09-15', start: '12:30', end: '15:00' }), [k]: v } }) }
  const save = async () => {
    setBusy(true)
    setErr('')
    try {
      const v = await api.saveHeatRules(aid, { country: r.country, plannedRegime: r.plannedRegime, custom, ban: r.ban, wbgtStop: r.wbgtStop, twl: r.twl,
        cooledRest: r.cooledRest, firstAider: r.firstAider ?? { name: '', phone: '' }, shiftHours: r.shiftHours ?? 8, shift: (r.shift ?? {}) as HeatRules['shift'] })  // {}: no shift hours
      setView(v)
      setR(v.rules)
      setCustom(false)
      onSaved()
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const box = 'grid gap-1.5 rounded-lg border border-solid border-line px-2.5 py-2 text-meta'
  const head = (icon: React.ReactNode, title: string, info?: string, right?: React.ReactNode) => (
    <span className="flex flex-wrap items-center gap-1.5">{icon}<b className="flex-1">{title}</b>{right}{info && <Info>{info}</Info>}</span>)
  const toggle = (on: boolean, set: (v: boolean) => void) => (
    <label className="flex items-center gap-1 text-cap"><input type="checkbox" className="m-0" checked={on} onChange={(e) => { setCustom(true); set(e.target.checked) }} />{on ? t('On') : t('Off')}</label>)
  return (
    <div className="grid gap-2">
      <h3 className="m-0 mt-2">{t('Site rules')}</h3>
      <div className={box}>
        {head(<Flag size={14} />, t('Country rule'), r.source ? `${t('Source')}: ${r.source}` : undefined)}
        <select value={r.country} onChange={(e) => pickCountry(e.target.value as HeatRules['country'])}>
          {Object.entries(COUNTRY).map(([k, v]) => <option key={k} value={k}>{t(v)}</option>)}</select>
      </div>
      <div className={box}>
        {head(<Clock size={14} />, t('Shift hours'), t('Outside these hours, and during the midday break you confirm each day, nothing is read, kept or shown.'))}
        <span className="flex flex-wrap items-center gap-1.5" dir="ltr">
          <input type="time" value={r.shift?.start ?? ''} onChange={(e) => setR({ ...r, shift: { start: e.target.value, end: r.shift?.end ?? '17:00' } })} aria-label={t('from')} /> –
          <input type="time" value={r.shift?.end ?? ''} onChange={(e) => setR({ ...r, shift: { start: r.shift?.start ?? '06:00', end: e.target.value } })} aria-label={t('to')} /></span>
      </div>
      <div className={box}>
        {head(<SunDim size={14} />, t('Midday outdoor-work ban'), undefined, toggle(!!ban, (v) => setR({ ...r, ban: v ? { from: '06-15', to: '09-15', start: '12:30', end: '15:00' } : null })))}
        {ban && <span className="flex flex-wrap items-center gap-1.5" dir="ltr">
          <input value={ban.from} size={5} onChange={(e) => setBan('from', e.target.value)} aria-label={t('from (MM-DD)')} title={t('from (MM-DD)')} /> →
          <input value={ban.to} size={5} onChange={(e) => setBan('to', e.target.value)} aria-label={t('to (MM-DD)')} title={t('to (MM-DD)')} />
          <input type="time" value={ban.start} onChange={(e) => setBan('start', e.target.value)} aria-label={t('hours')} /> –
          <input type="time" value={ban.end} onChange={(e) => setBan('end', e.target.value)} aria-label={t('hours')} /></span>}
      </div>
      <div className={box}>
        {head(<Thermometer size={14} />, t('Stop work above a WBGT'), undefined, toggle(r.wbgtStop != null, (v) => setR({ ...r, wbgtStop: v ? 32.1 : null })))}
        {r.wbgtStop != null && <span className="flex items-center gap-1"><input type="number" step={0.1} min={25} max={40} value={r.wbgtStop} className="w-20"
          onChange={(e) => { setCustom(true); setR({ ...r, wbgtStop: Number(e.target.value) }) }} /> °C</span>}
      </div>
      <div className={box}>
        {head(<Gauge size={14} />, t('Thermal Work Limit zones'), t('Abu Dhabi ADOSH-SF 2024'), toggle(r.twl, (v) => setR({ ...r, twl: v })))}
      </div>
      <div className={box}>
        {head(<Timer size={14} />, t('Default work/rest'), t('Used for minutes when it is not known if a worker worked or rested. Zone plans above take priority.'))}
        <select value={r.plannedRegime ?? ''} onChange={(e) => setR({ ...r, plannedRegime: (e.target.value || null) as HeatRules['plannedRegime'] })}>
          <option value="">{t('none: count as working (cautious)')}</option>
          {view.regimes.map((k) => <option key={k} value={k}>{t(REGIME[k] ?? k)}</option>)}</select>
      </div>
      <div className={box}>
        {head(<Snowflake size={14} />, t('Air-conditioned rest places'), t('Rest here always counts as recovery. A room or container without air conditioning counts only when its air is below the first heat category.'))}
        <CooledRestPicker aid={aid} places={r.cooledRest ?? []} onChange={(cooledRest) => setR({ ...r, cooledRest })} />
      </div>
      <div className={box}>
        {head(<Phone size={14} />, t('First aider for heat emergencies'))}
        <span className="flex flex-wrap gap-1.5">
          <input className="min-w-0 flex-1" placeholder={t('Name')} value={r.firstAider?.name ?? ''} maxLength={60} onChange={(e) => setR({ ...r, firstAider: { name: e.target.value, phone: r.firstAider?.phone ?? '' } })} />
          <input className="min-w-0 flex-1" type="tel" dir="ltr" placeholder={t('Phone')} value={r.firstAider?.phone ?? ''} maxLength={30} onChange={(e) => setR({ ...r, firstAider: { name: r.firstAider?.name ?? '', phone: e.target.value } })} /></span>
      </div>
      <span className="flex items-center gap-2"><button className="primary" disabled={busy} onClick={save}>{t('Save')}</button>{err && <span className="error">{err}</span>}</span>
    </div>
  )
}

/** Air-conditioned rest places: click on the site map to add one (a point covers about a room or container). */
function CooledRestPicker({ aid, places, onChange }: { aid: string; places: CooledRest[]; onChange: (p: CooledRest[]) => void }) {
  const { t } = useT()
  const el = useRef<HTMLDivElement>(null)
  const mapRef = useRef<L.Map | null>(null)
  const layer = useRef<L.LayerGroup | null>(null)
  const latest = useRef({ places, onChange, t })
  useEffect(() => { latest.current = { places, onChange, t } })
  useEffect(() => {
    const map = L.map(el.current!, { maxZoom: 21, attributionControl: false, scrollWheelZoom: false })
    mapRef.current = map
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', { maxZoom: 21, maxNativeZoom: 19 }).addTo(map)
    layer.current = L.layerGroup().addTo(map)
    let gone = false
    api.analysis(aid).then((a) => {
      if (gone) return
      map.invalidateSize()
      const site = L.geoJSON(a.boundary, { style: { color: '#ffffff', weight: 2, dashArray: '6 4', fill: false }, interactive: false }).addTo(map)
      map.fitBounds(site.getBounds(), { padding: [10, 10] })
      api.orthoBounds(aid).then((b) => { if (!gone) L.imageOverlay(api.orthoUrl(aid), b).addTo(map) }).catch(() => undefined)
    }, () => undefined)
    map.on('click', (e: L.LeafletMouseEvent) => {
      const { places: p, onChange: set, t: tt } = latest.current
      set([...p, { name: tt('Rest place {n}', { n: p.length + 1 }), lat: +e.latlng.lat.toFixed(6), lon: +e.latlng.lng.toFixed(6), radiusM: 8 }])
    })
    return () => { gone = true; map.remove(); mapRef.current = null }
  }, [aid])
  useEffect(() => {
    const g = layer.current
    if (!g) return
    g.clearLayers()
    for (const p of places) L.circle([p.lat, p.lon], { radius: p.radiusM, color: '#2b7bb9', weight: 2, fillOpacity: 0.25 }).bindTooltip(p.name).addTo(g)
  }, [places])
  return (
    <div className="cooled-rest">
      <div ref={el} className="cooled-map" role="application" aria-label={t('Click on the map to add a place.')} />
      <p className="muted small">{t('Click on the map to add a place.')}</p>
      {places.length > 0 && <ul className="cooled-list">
        {places.map((p, i) => (
          <li key={`${p.lat},${p.lon},${i}`}>
            <input aria-label={t('Name')} value={p.name} maxLength={60} onChange={(e) => onChange(places.map((q, j) => (j === i ? { ...q, name: e.target.value } : q)))} />
            <button className="link" onClick={() => onChange(places.filter((_, j) => j !== i))}>{t('Remove')}</button>
          </li>))}
      </ul>}
    </div>
  )
}
