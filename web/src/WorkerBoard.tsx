import L from './leafletGlobal'
import 'leaflet/dist/leaflet.css'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useAccount } from './account'
import { api, url, type Analysis, type BanBreak, type CrewMember, type Measures as MeasuresData, type WorkerRow, type Workers as WorkersData } from './api'
import {  t as tr, type Lang} from './i18n'
import { CAT_COLOR, CAT_LABEL, LEVEL_COLOR, LEVEL_INK, category } from './colors'
import { useCrew, useNow } from './hooks'
import { useT } from './lang'
import { ConfirmButton, FileInput } from './ui'
import { BatteryIcon, BellIcon, GaugeIcon, SunIcon, UsersIcon } from './icons'
import {  LevelChip, RegisterPage, WorkerPage, hhmm, initials } from './WorkerPages'
import {  instructionShort, instructionText } from './Assessment'

import { GREEN, Kpi, ORANGE, RED, SKY } from './kit'
import { SimPanel } from './WristbandConnect'
import { RiskPage } from './AgentPages'


type LiveKey = { key: string; endpoint: string; header: string; columns: string[]; note: string }
const esc = (x: string) => x.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`)

/** A worker card in the grid: someone sending readings, or registered but not connected. */
type Tile = { row?: WorkerRow; member: CrewMember }
export type LogEntry = { t: string; w: WorkerRow; level: number; nosignal?: boolean }

/** Alerts issued today: each time a worker's level went up to Watch or higher (from the level history), and a
 * wristband gone silent now (Watch by the safe fallback, from its last reading). */
export function alertLog(rows: WorkerRow[]): LogEntry[] {
  const out: LogEntry[] = []
  for (const w of rows) {
    let prev = 0
    for (const s of w.series) {
      if (s.level > prev && s.level >= 1) out.push({ t: s.t, w, level: s.level })
      prev = s.level
    }
    if (w.signal === 'lost') out.push({ t: w.last, w, level: Math.max(1, w.level), nosignal: true })
  }
  return out.sort((a, b) => b.t.localeCompare(a.t))
}

/** Workers command centre: the crew's heat strain from wristbands, on the site map, with an alert log, the worker
 * grid and one worker's card. Supervisors see levels and actions; measurements only in the health & safety view. */
export function WorkerBoard({ a }: { a: Analysis }) {
  const { can } = useAccount()
  const medical = can('health', a.id), manage = can('manage', a.id)
  const [healthOn, setHealth] = useState(true)
  const health = medical && healthOn  // individual health values: medical staff only (the engine refuses anyone else)
  const { data, live, measures: m, reload, setData, setLive, setMeasures: setM } = useCrew(a.id, health)
  const [sel, setSel] = useState<string | null>(null)
  const [dialog, setDialog] = useState<'data' | 'sim' | null>(null)
  const [page, setPage] = useState<{ kind: 'board' } | { kind: 'worker'; id: string } | { kind: 'register'; id?: string }>({ kind: 'board' })
  const [, setV] = useState(0)  // photo version (a new photo must not come from the cache)
  const [newKey, setNewKey] = useState<LiveKey | null>(null)
  const { t, lang } = useT()  // the dashboard language; each worker's own messages use their device's language
  useEffect(() => { setSel(null); setPage({ kind: 'board' }); setDialog(null); setNewKey(null) }, [a.id])
  useEffect(() => {  // Escape closes the wristband-data window
    if (!dialog) return
    const close = (e: KeyboardEvent) => { if (e.key === 'Escape') setDialog(null) }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [dialog])

  const rows = useMemo(() => data?.workers ?? [], [data])
  const log = useMemo(() => alertLog(rows), [rows])
  const tiles: Tile[] = useMemo(() => [
    ...[...rows].sort((x, y) => +(x.signal === 'off') - +(y.signal === 'off') || y.level - x.level || (x.name ?? x.id).localeCompare(y.name ?? y.id))
      .map((w) => ({ row: w, member: { id: w.id, name: w.name ?? w.id, trade: w.trade, crew: w.crew, device: w.device, deviceType: w.deviceType, lang: w.lang, intensity: w.intensity as CrewMember['intensity'], photo: w.photo, workload: w.workload, exposure: w.exposure, acclim: w.acclim } })),
    ...(data?.notConnected ?? []).map((c) => ({ member: c })),
  ], [rows, data?.notConnected])
  const picked = tiles.find((x) => x.member.id === sel) ?? tiles[0]
  const gone = page.kind === 'worker' && data !== undefined && !tiles.some((x) => x.member.id === page.id)
  useEffect(() => { if (gone) setPage({ kind: 'board' }) }, [gone])  // the worker was removed meanwhile: back to the crew
  // the engine's first action for the supervisor (Agent 6), else the heat-strain model's action
  const say = useCallback((w: WorkerRow, l: Lang = lang) => instructionText(w, l) ?? (w.plan?.supervisor[0] ? tr(l, `pl.${w.plan.supervisor[0].key}`, w.plan.supervisor[0].params)
    : w.actionKey ? tr(l, w.actionKey, w.params ?? {}) : w.action), [lang])
  const pinLabel = useCallback((w: WorkerRow) => ({ level: instructionShort(w, lang) ?? tr(lang, `level.${w.level}`), action: say(w),
    note: `${tr(lang, 'lastReading')} ${hhmm(w.last)}${w.signal === 'lost' ? ` · ${tr(lang, 'noSignal')}` : ''}` }), [lang, say])

  const healthBox = medical ? <label className="inline check"><input type="checkbox" checked={health} onChange={(e) => setHealth(e.target.checked)} /> {t('Health view')}</label> : null
  const bar = (
    <div className="board-bar">
      {data?.live ? <LiveAge updated={data.live.updated} />
        : data ? <span className="muted small">{t('{n} readings', { n: data.readings })} · {data.day} {hhmm(data.from)}–{hhmm(data.to)}</span> : null}
      <span className="grow" />
      {healthBox}
      {(manage || medical) && <button onClick={() => setPage({ kind: 'register' })}>{t('Register workers')}</button>}
      {data && manage && <button onClick={() => setDialog('data')}>{t('Wristband data')}</button>}
      {manage && <button onClick={() => setDialog('sim')}>{t('Simulated wristbands')}</button>}
    </div>
  )
  const setup = <Setup a={a} live={!!live} hasData={!!data} newKey={newKey} setNewKey={setNewKey}
    onData={(d) => { setData(d); setDialog(null); reload() }} onLive={(on) => { setLive(on); if (!on) { setData(null); setM(null); setNewKey(null) } }} onDeleted={() => (setData(null), setM(null))} />
  const dlg = dialog === 'sim' ? (
    <div className="board-dialog" role="dialog" aria-label={t('Simulated wristbands')}>
      <header><b>{t('Simulated wristbands')} <span className="muted small">{t('test without hardware')}</span></b><button className="link" onClick={() => setDialog(null)}>{t('Close')}</button></header>
      <SimPanel aid={a.id} onChange={reload} />
    </div>
  ) : dialog && (
    <div className="board-dialog" role="dialog" aria-label={t('Wristband data')}>
      <header><b>{t('Wristband data')}</b><button className="link" onClick={() => setDialog(null)}>{t('Close')}</button></header>
      {setup}
    </div>
  )
  const back = () => setPage({ kind: 'board' })
  if (page.kind === 'register') return <div className="board" key={`register-${page.id ?? ''}`}><RegisterPage aid={a.id} editId={page.id} canManage={manage} canHealth={medical} onBack={back} onChange={() => (reload(), setV(Date.now()))} /></div>
  if (page.kind === 'worker') {
    const tile = tiles.find((x) => x.member.id === page.id)
    if (tile) return (
      <div className="board" key={`worker-${tile.member.id}`}><WorkerPage aid={a.id} w={tile.row} member={tile.member} lang={lang} health={health} say={say} onBack={back}
        onEdit={manage || medical ? () => setPage({ kind: 'register', id: tile.member.id }) : undefined} onEvent={async (kind, minutes) => setM(await api.addEvent(a.id, { worker: tile.member.id, kind, minutes }))}
        tools={healthBox} /></div>
    )
  }

  if (data === undefined) return <div className="board">{bar}<p className="muted">{t('Loading…')}</p></div>
  if (!data) return (
    <div className="board sg-enter">
      {bar}
      <div className="b-row2">
        <section className="b-card"><h2>{t('Connect the wristbands')}</h2>{setup}{live && <p className="busy">{t('Live: waiting for the first readings…')}</p>}</section>
        <section className="b-card"><h2>{t('Worker register')}</h2><p className="muted">{t('Register the workers (photo, personal information, device, alert limits) so the crew grid and the map show who is who.')}</p>
          {manage && <button className="primary" onClick={() => setPage({ kind: 'register' })}>{t('Register workers')}</button>}</section>
      </div>
      {dialog === 'sim' && dlg}
    </div>
  )

  const on = rows.filter((w) => w.signal !== 'off')
  const ok = on.filter((w) => w.signal === 'ok').length, lost = on.filter((w) => w.signal === 'lost').length
  const notConn = rows.length - on.length + (data.notConnected?.length ?? 0)
  const top = on.length ? Math.max(...on.map((w) => w.level)) : 0
  const lowBat = on.filter((w) => w.battery != null && w.battery < 20).length
  const byLevel = [1, 2, 3].map((k) => log.filter((e) => e.level === k && !e.nosignal).length)
  const d = new Date()  // the site's local clock (the browser's), not UTC
  const today = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
  const nowHour = `${String(d.getHours()).padStart(2, '0')}:00`
  const siteNow = a.date === today ? a.series.find((s) => s.time === nowHour) : undefined
  const siteCat = siteNow ? Math.max(0, category(siteNow.max)) : a.summary.category

  return (
    <div className="board">
      {bar}
      <BanBreakBar aid={a.id} canAct={can('act', a.id)} onChange={reload} />
      <section className="grid grid-cols-5 gap-2.5 max-[1200px]:grid-cols-3 max-[700px]:grid-cols-2" aria-label={tr(lang, 'crewNow')}>
        <Kpi icon={<UsersIcon size={19} />} color={GREEN} label={tr(lang, 'connected')} value={ok} unit={` / ${rows.length + (data.notConnected?.length ?? 0)}`}
          sub={`${lost} ${tr(lang, 'noSignal')} · ${notConn} ${tr(lang, 'notConnected')}`} tone={lost ? ORANGE : undefined} />
        <Kpi icon={<BellIcon size={19} />} color={log.length ? LEVEL_COLOR[Math.max(...log.map((e) => e.level))] : SKY} label={t('Alerts today')} value={log.length}
          sub={`${tr(lang, 'level.2')} ${byLevel[1]} · ${tr(lang, 'level.3')} ${byLevel[2]}`} />
        <Kpi icon={<GaugeIcon size={19} />} color={LEVEL_COLOR[top]} label={t('Most urgent now')} value={on.filter((w) => w.level === top).length}
          sub={tr(lang, `level.${top}`)} tone={top >= 2 ? LEVEL_COLOR[top] : undefined} />
        <Kpi icon={<SunIcon size={19} />} color={CAT_COLOR[siteCat]} label={siteNow ? t('Site heat now') : t('Site heat peak')}
          value={+(siteNow ? siteNow.max : a.summary.peakWbgt).toFixed(1)} unit="°C" sub={CAT_LABEL[siteCat]} tone={siteCat >= 2 ? CAT_COLOR[siteCat] : undefined} />
        <Kpi icon={<BatteryIcon size={19} />} color={lowBat ? RED : SKY} label={t('Wristbands below 20 %')} value={lowBat}
          sub={t('of {n} worn now', { n: on.length })} tone={lowBat ? RED : undefined} />
      </section>

      <div className="b-row1">
        <section className="b-card b-mapcard"><h2>{t('Where the crew is')} <span className="muted small">{t('last reported position')}</span></h2>
          {data?.mapsUpdating && <p className="notice small" role="status">{t('Heat maps are being updated with your changes (e.g. a new shade). Until they are ready, rest is judged with the previous maps.')}</p>}
          <WorkerMap a={a} rows={rows} sel={picked?.row ? picked.member.id : null} onPick={setSel}
            label={pinLabel} />
          <p className="legend">{[0, 1, 2, 3].map((k) => <span key={k}><i style={{ background: LEVEL_COLOR[k] }} />{tr(lang, `level.${k}`)}</span>)}<span><i className="dashed" />{tr(lang, 'noSignal')}</span></p>
        </section>
        <div className="b-side">
          <section className="b-card"><h2>{t('Alert log')} <span className="muted small">{t('{n} today', { n: log.length })}</span></h2>
            {log.length ? (
              <div className="b-scroll"><table className="tbl log"><thead><tr><th>{t('Time')}</th><th>{t('Worker')}</th><th>{t('Alert')}</th><th>{t('Now')}</th></tr></thead>
                <tbody>{log.slice(0, 60).map((e, i) => (
                  <tr key={i} onClick={() => setSel(e.w.id)} className={picked?.member.id === e.w.id ? 'on' : ''}>
                    <td dir="ltr">{hhmm(e.t)}</td><td>{e.w.name ?? e.w.id}</td><td><LevelChip l={e.level} label={tr(lang, `level.${e.level}`)} />{e.nosignal && <span className="muted small"> {tr(lang, 'noSignal')}</span>}</td>
                    <td>{e.w.signal === 'lost' ? tr(lang, 'noSignal') : e.w.signal === 'off' ? offLabel(e.w, lang) : tr(lang, `level.${e.w.level}`)}</td>
                  </tr>))}</tbody></table></div>
            ) : <p className="muted">{t('No alerts today.')}</p>}
          </section>
          <section className="b-card"><h2>{t('Alert types')}</h2>
            <Bars items={[
              [`${tr(lang, 'level.1')} (${t('heat strain')})`, byLevel[0], LEVEL_COLOR[1]], [tr(lang, 'level.2'), byLevel[1], LEVEL_COLOR[2]], [tr(lang, 'level.3'), byLevel[2], LEVEL_COLOR[3]],
              [`${tr(lang, 'noSignal')} (${t('now')})`, lost, '#8a96a1'], [`${t('Low battery')} (${t('now')})`, lowBat, '#8a96a1'],
              [t('Symptoms reported'), Math.max(m?.symptoms ?? 0, rows.filter((w) => w.assessment?.factors.some((x) => x.code === 'symptoms' && x.severity >= 1)).length), '#8a96a1'], [t('First aider called'), m?.escalations ?? 0, '#8a96a1'],
            ]} />
          </section>
        </div>
      </div>


      <RiskPage a={a} embedded onOpen={(id) => setPage({ kind: 'worker', id })} />
      {dlg}
    </div>
  )
}

/** "Live · updated n s ago", ticking by itself (only this line re-renders every few seconds). */
function LiveAge({ updated }: { updated: string }) {
  const now = useNow(5000)
  const { t } = useT()
  return <span className="live-line"><span className="dot" /> {t('Live · updated {s} s ago', { s: Math.max(0, Math.round((now - new Date(updated).getTime()) / 1000)) })}</span>
}

/** The site photo and outline with a pin per worker (initials, level colour); no signal = dashed at the last place.
 * Pins are updated in place on each refresh (moved, recoloured, text changed), so the map never flickers and an open
 * popup stays open. */
export function WorkerMap({ a, rows, sel, onPick, label }: {
  a: Analysis; rows: WorkerRow[]; sel: string | null; onPick: (id: string) => void
  label: (w: WorkerRow) => { level: string; action: string; note: string }
}) {
  const el = useRef<HTMLDivElement>(null)
  const [map, setMap] = useState<L.Map | null>(null)
  const current = useRef<L.Map | null>(null)  // the map that exists now (state can lag one render behind a rebuild)
  const pins = useRef(new Map<string, { mk: L.Marker; look: string }>())
  const pick = useRef(onPick)
  useEffect(() => { pick.current = onPick })

  useEffect(() => {
    const mp = L.map(el.current!, { maxZoom: 21, zoomControl: true, scrollWheelZoom: false })  // the wheel scrolls the board
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
      maxZoom: 21, maxNativeZoom: 19, attribution: 'Imagery © Esri, Maxar, Earthstar Geographics',
    }).addTo(mp)
    mp.createPane('ortho').style.zIndex = '350'
    const site = L.geoJSON(a.boundary, { style: { color: '#ffffff', weight: 2, dashArray: '6 4', fill: false }, interactive: false }).addTo(mp)
    mp.fitBounds(site.getBounds(), { padding: [20, 20] })
    for (const z of a.zones) {
      L.polygon(z.ring.map(([lng, lat]) => [lat, lng] as [number, number]), { color: CAT_COLOR[z.category], weight: 1.5, fillOpacity: 0.05, interactive: false }).addTo(mp)
    }
    let gone = false
    api.orthoBounds(a.id).then((b) => { if (!gone) L.imageOverlay(api.orthoUrl(a.id), b, { pane: 'ortho', interactive: false }).addTo(mp) }).catch(() => undefined)
    const ro = new ResizeObserver(() => mp.invalidateSize())
    ro.observe(el.current!)
    const shown = pins.current
    current.current = mp
    setMap(mp)
    return () => { gone = true; ro.disconnect(); shown.clear(); current.current = null; mp.remove(); setMap(null) }
  }, [a])

  useEffect(() => {
    if (!map || map !== current.current) return  // that map was just removed; the new one comes with the next render
    const seen = new Set<string>()
    for (const w of rows) {
      if (!w.position || w.signal === 'off') continue
      seen.add(w.id)
      const l = label(w)
      const at: [number, number] = [w.position.lat, w.position.lon]
      const look = `${w.level}|${w.signal}|${initials(w)}`
      const pop = `<b>${esc(w.name ?? w.id)}</b> <span class="muted">${esc([w.id, w.trade, w.crew].filter(Boolean).join(', '))}</span>
        <p dir="auto"><span class="chip" style="background:${LEVEL_COLOR[w.level]};color:${LEVEL_INK[w.level]}">${esc(l.level)}</span> ${esc(l.action)}</p><p class="muted small" dir="auto">${esc(l.note)}</p>`
      const icon = () => L.divIcon({ className: `worker-pin lvl${w.level}${w.signal === 'lost' ? ' lost' : ''}`,
        html: `<span style="background:${LEVEL_COLOR[w.level]};color:${LEVEL_INK[w.level]}"><b>${esc(initials(w))}</b></span>`, iconSize: [28, 28], iconAnchor: [14, 34] })
      const have = pins.current.get(w.id)
      if (have) {
        have.mk.setLatLng(at)
        if (have.look !== look) { have.mk.setIcon(icon()); have.look = look }
        have.mk.setPopupContent(pop)
        have.mk.setTooltipContent(esc(w.name ?? w.id))
      } else {
        const mk = L.marker(at, { icon: icon(), title: w.name ?? w.id, zIndexOffset: 1000 + w.level * 100 })
          .bindTooltip(esc(w.name ?? w.id), { direction: 'top', offset: [0, -30] }).bindPopup(pop)
          .on('click', () => pick.current(w.id)).addTo(map)
        pins.current.set(w.id, { mk, look })
      }
    }
    for (const [id, p] of pins.current) if (!seen.has(id)) { p.mk.remove(); pins.current.delete(id) }
  }, [map, rows, label])

  // the selected worker's pin: ringed, on top, in view
  useEffect(() => {
    for (const [id, p] of pins.current) {
      p.mk.getElement()?.classList.toggle('sel', id === sel)
      p.mk.setZIndexOffset(id === sel ? 5000 : 1000)
    }
    const p = sel ? pins.current.get(sel) : undefined
    if (p && map && map === current.current && !map.getBounds().pad(-0.1).contains(p.mk.getLatLng())) map.panTo(p.mk.getLatLng())
  }, [sel, map, rows])
  return <div ref={el} className="b-map" />
}

/** Horizontal bars, one scale; the count is written next to each bar. */
function Bars({ items }: { items: [string, number, string][] }) {
  const max = Math.max(1, ...items.map((i) => i[1]))
  return (
    <ul className="bars">{items.map(([k, n, c]) => (
      <li key={k}><span className="k">{k}</span><span className="track"><i style={{ width: `${(100 * n) / max}%`, background: c }} /></span><b>{n}</b></li>
    ))}</ul>
  )
}

/** Upload a wristband file or connect live wristbands (device key shown once); stop / delete. Consent first. */
function Setup({ a, live, hasData, newKey, setNewKey, onData, onLive, onDeleted }: {
  a: Analysis; live: boolean; hasData: boolean
  newKey: LiveKey | null; setNewKey: (k: LiveKey | null) => void
  onData: (d: WorkersData) => void; onLive: (on: boolean) => void; onDeleted: () => void
}) {
  const { t } = useT()
  const [file, setFile] = useState<File | null>(null)
  const [consent, setConsent] = useState(false)
  const [clothing, setClothing] = useState('normal')
  const [busy, setBusy] = useState('')
  const [err, setErr] = useState('')
  const upload = async () => {
    setErr(''); setBusy(t('Reading the wristband data…'))
    try { onData(await api.uploadWorkers(a.id, file!, consent, clothing)) } catch (e) { setErr((e as Error).message) }
    setBusy('')
  }
  const connect = async () => {
    setErr('')
    try { setNewKey(await api.liveKey(a.id, consent, clothing)); onLive(true) } catch (e) { setErr((e as Error).message) }
  }
  return (
    <div className="setup">
      {newKey && (
        <div className="keypanel">
          <p><b>{t('Device key')}</b> ({t('shown once; put it in the wristband app or gateway')}): <code>{newKey.key}</code></p>
          <p className="small" dir="ltr">POST <code>{url(newKey.endpoint)}</code> · <code>{newKey.header}: …</code> · JSON <code>{'{"readings": [{"worker": "W01", "time": "2026-11-01T10:05:00", "hr": 92, "temp": 34.8, "battery": 80, "lat": 46.55, "lon": 6.57}]}'}</code></p>
          <p className="muted small">{t('Columns: {c}. Time in the site’s local time; one reading per worker every 1–6 min. "worker" may be the worker code or the wristband ID from the register; "lang" sets the device language.', { c: newKey.columns.join(', ') })} {t('Test without hardware:')} <code>tools/virtual_wristband.py</code></p>
          <button className="small" onClick={() => setNewKey(null)}>{t('Done, hide the key')}</button>
        </div>
      )}
      {live ? (
        <><p className="live-line"><span className="dot" /> {t('Live wristbands are connected.')}</p>
          <ConfirmButton className="" label={t('Stop live and delete data')} ask={t("This deletes today's readings, levels and events.")} onYes={async () => { await api.liveStop(a.id); onLive(false) }} /></>
      ) : <>
        <p className="muted">{t('Upload the wristband readings (CSV with worker, time, hr; optional temp, steps, battery, lat, lon, lang) or connect live wristbands.')}</p>
        <label className="filepick">{t('Wristband file')}<FileInput accept=".csv,text/csv" onChange={(e) => setFile(e.target.files?.[0] ?? null)} /></label>
        <label className="filepick">{t('Clothing')}<select value={clothing} onChange={(e) => setClothing(e.target.value)}>
          <option value="normal">{t('Normal work clothes / coveralls')}</option><option value="impermeable">{t('Impermeable PPE (e.g. chemical suit)')}</option>
        </select></label>
        <label className="check"><input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} /> {t('The workers agreed to wear the wristbands for heat safety. Their data is used only to protect them, never for discipline or other employment decisions.')}</label>
        <div className="row">
          <button className="primary" disabled={!file || !consent || !!busy} onClick={upload}>{t('Show worker levels')}</button>
          <button disabled={!consent || !!busy} onClick={connect}>{t('Connect live wristbands')}</button>
        </div>
        {hasData && <ConfirmButton label={t('Delete worker data')} ask={t('This deletes the levels and events.')} onYes={async () => { await api.deleteWorkers(a.id); onDeleted() }} />}
      </>}
      {busy && <p className="busy">{busy}</p>}
      {err && <p className="error">{err}</p>}
      <p className="muted small">{t('Kept: only the levels and actions (live readings for 24 h). Measurements are shown in the health & safety view only.')}</p>
    </div>
  )
}

/** Safety and productivity measures (competition requirement 6), crew level, with a CSV for the report. */
export function MeasuresView({ m, site, day }: { m: MeasuresData; site: string; day: string }) {
  const { t } = useT()
  const v = m.validated
  const none = t('no stop-work or emergency alert yet')
  const rows: [string, string][] = [
    [t('Alerts issued (slow down / stop and rest / emergency)'), `${m.alertsIssued.watch} / ${m.alertsIssued.act} / ${m.alertsIssued.urgent}`],
    [t('Alert lead time (validated)'), v.medianLeadMin != null ? t('median {m} min before core 38.5 °C; {a} of {b} in time, {c} missed', { m: v.medianLeadMin, a: v.warnedInTime ?? '', b: v.trialsReachingLimit ?? '', c: v.missed ?? '' }) : '–'],
    [t('False-alarm rate (validated)'), v.precision != null ? t('{p} % of alert minutes; {a} of {b} calm trials alerted', { p: Math.round(100 * (1 - v.precision)), a: v.falseAlarmTrials ?? '', b: v.calmTrials ?? '' }) + (v.realFieldActShare != null ? `; ${t('real site wristbands without heat: {p} % stop-work alerts', { p: (100 * v.realFieldActShare).toFixed(1) })}` : '') : '–'],
    [t('False alarms on this site (worker checked and fine)'), m.fieldFalseAlarmPct != null ? t('{p} % of stop-work and emergency alerts', { p: m.fieldFalseAlarmPct }) : none],
    [t('Adherence to recommended controls (action done)'), m.adherencePct != null ? t('{p} % of stop-work and emergency alerts', { p: m.adherencePct }) : none],
    [t('Stop-work alerts ignored (still working, nothing logged after 10 min)'), m.stopAlertsJudged ? t('{n} of {k} ({p} %)', { n: m.stopAlertsIgnored, k: m.stopAlertsJudged, p: m.ignoredPct ?? 0 }) : none],
    [t('Alerts reaching the supervisor (limit: about {n} an hour; a flood = more than 10 in 10 min)', { n: m.alertsPerHourOk }), m.supervisorAlerts ? t('{r} an hour on the busiest day; floods: {f}', { r: m.supervisorAlertsPerHour ?? 0, f: m.alertFloods }) : t('no alert yet')],
    [t('Heat-related symptoms reported'), String(m.symptoms)],
    [t('Emergency escalations (first aider called)'), t('{n} (emergency alerts: {u})', { n: m.escalations, u: m.urgentAlerts })],
    [t('Lost work time'), t('{n} min', { n: m.lostWorkMin })],
    [t('Workers without signal now'), String(m.noSignalNow)],
  ]
  const csv = () => {
    const body = [['site', site], ['day', day], ...rows].map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(',')).join('\n')
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([body], { type: 'text/csv' }))
    link.download = `heat-measures-${day}.csv`
    link.click()
    URL.revokeObjectURL(link.href)
  }
  return (
    <div className="measures">
      <h2>{t('Measures')} <span className="muted small">{t('crew level only; {n} events recorded', { n: m.events })}</span></h2>
      <table className="tbl"><tbody>{rows.map(([k, val]) => <tr key={k}><td>{k}</td><td>{val}</td></tr>)}</tbody></table>
      <button className="small" onClick={csv}>{t('Download report (CSV)')}</button>
    </div>
  )
}


export const offLabel = (w: WorkerRow, l: Lang) => w.offTime === 'ban_break'
  ? tr(l, 'banBreak', { until: w.offUntil ?? '' }) : tr(l, 'offShift')

/** The midday break during the ban months: the supervisor confirms each day that the site stops (nothing is read,
 * kept or shown until it ends; the worker's "I feel unwell" still reaches the first aider). Unconfirmed: the system
 * keeps running and this stays on screen. */
function BanBreakBar({ aid, canAct, onChange }: { aid: string; canAct: boolean; onChange: () => void }) {
  const { t } = useT()
  const [b, setB] = useState<BanBreak | null>(null)
  const [times, setTimes] = useState<{ start: string; end: string } | null>(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => { api.banBreak(aid).then((v) => { setB(v); setTimes(v.confirmed ?? v.ban) }, () => setB(null)) }, [aid])
  if (!b || !b.ban || !times) return null
  if (b.confirmed) return (
    <p className="ban-bar done" role="status">{t('Midday break today {s}–{e}: the site stops (confirmed by {by}). Nothing is read or shown until {e}.', { s: b.confirmed.start, e: b.confirmed.end, by: b.confirmed.by })}</p>
  )
  const confirm = async () => {
    setBusy(true)
    setErr('')
    try {
      const v = await api.confirmBanBreak(aid, times)
      setB(v)
      onChange()
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="ban-bar" role="region" aria-label={t('Midday break')}>
      <b>{t('Midday break today')}</b>
      <span dir="ltr"><input type="time" value={times.start} disabled={!canAct} onChange={(e) => setTimes({ ...times, start: e.target.value })} aria-label={t('from')} />
        {' – '}<input type="time" value={times.end} disabled={!canAct} onChange={(e) => setTimes({ ...times, end: e.target.value })} aria-label={t('to')} /></span>
      <span className="muted small">{t('Confirm that the site stops and nobody works: until then the system keeps running.')}</span>
      {canAct && <button className="primary" disabled={busy} onClick={confirm}>{t('Confirm: the site stops')}</button>}
      {err && <span className="error">{err}</span>}
    </div>
  )
}
