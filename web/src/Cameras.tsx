import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import L from './leafletGlobal'
import 'leaflet/dist/leaflet.css'
import { api, follow, type AutoCal, type CameraInfo, type CamLive, type CrewMember, type ExposureInfo, type LiveCams, type WorkloadClass, type WorkloadInfo, type WorkloadTrack, type WorkloadView } from './api'
import { useT } from './lang'
import { ConfirmButton } from './ui'

/** Agent 1 (workload & activity) on the Workers screen: workload chips and the camera panel. */

export const ACTIVITY: Record<string, string> = {
  idle: 'Idle', walk: 'Walking', carry: 'Carrying', lift_lower: 'Lifting / lowering', dig_shovel: 'Digging / shovelling',
  floor_work: 'Floor work', overhead_work: 'Overhead work', climb: 'Climbing', push_pull: 'Pushing / pulling',
  hand_tool: 'Hand-tool work', operate_machine: 'Operating machinery',
}
const ACT_COLOR: Record<string, string> = {  // timeline colours, roughly by workload (light -> heavy)
  idle: '#c9d1d8', operate_machine: '#a9c4e0', hand_tool: '#86c97a', floor_work: '#b6d96b', overhead_work: '#d9d24a',
  walk: '#f2d33a', lift_lower: '#f2a33a', push_pull: '#f28c28', carry: '#e8601c', climb: '#d7301f', dig_shovel: '#a3141f',
}
export const WORKLOAD: Record<WorkloadClass, string> = { rest: 'Rest', light: 'Light', moderate: 'Moderate', heavy: 'Heavy', very_heavy: 'Very heavy' }
const WL_COLOR: Record<WorkloadClass, [string, string]> = {
  rest: ['#dfe6ec', '#16222d'], light: ['#cfe8d8', '#16222d'], moderate: ['#f2d33a', '#16222d'], heavy: ['#f28c28', '#16222d'], very_heavy: ['#d7301f', '#ffffff'],
}

/** "Heavy · Carrying" with where it comes from (camera or the register's default). */
export function WorkloadChip({ w, small }: { w?: WorkloadInfo | null; small?: boolean }) {
  const { t } = useT()
  if (!w?.class) return null
  const [bg, ink] = WL_COLOR[w.class]
  return (
    <span className={`chip wl${small ? ' small' : ''}`} style={{ background: bg, color: ink }}
      title={w.source === 'camera' ? t('Workload from the site camera ({c} % confident)', { c: Math.round(100 * (w.confidence ?? 0)) }) : t('Workload from the register (no camera estimate)')}>
      {w.source === 'camera' ? '◉ ' : ''}{t(WORKLOAD[w.class])}{w.activity ? ` · ${t(ACTIVITY[w.activity] ?? w.activity)}` : ''}
    </span>
  )
}

const hhmmss = (iso: string) => iso.slice(11, 19)

/** One tracked person's activities over the clip, as a coloured strip. */
function Timeline({ tr }: { tr: WorkloadTrack }) {
  const { t } = useT()
  if (!tr.bouts.length) return null
  const t0 = Date.parse(tr.bouts[0].start), t1 = Date.parse(tr.bouts[tr.bouts.length - 1].end)
  const span = Math.max(t1 - t0, 1)
  return (
    <div className="act-strip" role="img" aria-label={tr.bouts.map((b) => t(ACTIVITY[b.label] ?? b.label)).join(', ')}>
      {tr.bouts.map((b, i) => (
        <i key={i} style={{ width: `${(100 * (Date.parse(b.end) - Date.parse(b.start))) / span}%`, background: ACT_COLOR[b.label] ?? '#999' }}
          title={`${hhmmss(b.start)}–${hhmmss(b.end)} · ${t(ACTIVITY[b.label] ?? b.label)} (${Math.round(100 * b.conf)} %)`} />
      ))}
    </div>
  )
}

/** Site cameras: run Agent 1 on a clip (the edge box does this live on camera streams), see what each person did
 * and their workload, and tie a person to a registered worker. Video is not kept, only the results. */
export function CameraPanel({ aid, onChange }: { aid: string; onChange: () => void }) {
  const { t } = useT()
  const [view, setView] = useState<WorkloadView | null>(null)
  const [watch, setWatch] = useState<string | null>(null)   // the camera whose live view is open
  const [focus, setFocus] = useState<string | undefined>(undefined)   // the person highlighted in it (clicked activity)
  const [busy] = useState('')
  const [err] = useState('')
  const [calib, setCalib] = useState<string | null>(null)
  const [auto, setAuto] = useState<string | null>(null)
  const [crew, setCrew] = useState<CrewMember[]>([])  // the register (also before any wristband data arrives)
  const [live, setLive] = useState<LiveCams | null>(null)
  const load = useCallback(() => api.workload(aid).then(setView, () => setView(null)), [aid])
  useEffect(() => { load(); api.crew(aid).then(setCrew, () => setCrew([])) }, [load, aid])
  const streaming = !!view?.cameras.some((c) => c.stream)
  useEffect(() => {  // live cameras: refresh their state and the people they see every 10 s (keeps the last view meanwhile)
    if (!streaming) { setLive(null); return }
    const tick = () => { load(); api.camerasLive(aid).then(setLive, () => {}) }
    tick()
    const h = window.setInterval(tick, 10000)
    return () => window.clearInterval(h)
  }, [streaming, aid, load])


  const link = async (tr: WorkloadTrack, worker: string) => {
    // "–" on an automatic (GPS) link means "not this worker"; otherwise it clears a hand link
    await api.workloadLink(aid, tr.track, worker || (tr.linkedBy === 'gps' ? '' : null))
    await load()
    onChange()
  }
  const tracks = view?.tracks ?? []
  return (
    <div className="cams">
      {(busy || err) && <div className="cam-run">
        {busy && <span className="busy">{busy}</span>}
        {err && <span className="error">{err}</span>}
      </div>}
      <LiveCameraForm aid={aid} onDone={load} />
      {live?.slow && <p className="muted small" style={{ marginTop: 0 }}>{t('Site model: {n} checks in the last minute', { n: live.slow.perMin })}
        {Object.keys(live.slow.reasons).length > 0 && ` (${Object.entries(live.slow.reasons).map(([k, v]) => `${t(SLOW_REASON[k] ?? k)} ${v}`).join(', ')})`}
        {live.slow.dropped > 0 && ` · ${t('{n} skipped (too busy)', { n: live.slow.dropped })}`}</p>}
      {view && view.cameras.length > 0 && (
        <div className="cam-list">{view.cameras.map((c) => (
          <span key={c.camera} className="cam-chip">
            <b>{c.camera}</b> {c.stream && <StreamState c={c} aid={aid} onChange={load} />}
            {c.stream && <button className="link small" onClick={() => { setFocus(undefined); setWatch(c.camera) }}>{t('Watch live')}</button>}{c.calibrated ? <span className="ok small">✓ {t('on the site map')} (±{c.errorM} m{c.method === 'auto' ? `, ${t('automatic')}` : ''})</span> : <span className="muted small">{t('not calibrated')}</span>}
            {c.snapshot && !c.stream?.simulated && <button className="link small" onClick={() => setAuto(c.camera)}>{t('Calibrate automatically')}</button>}
            {c.snapshot && !c.stream?.simulated && <button className="link small" onClick={() => setCalib(c.camera)}>{c.calibrated ? t('Recalibrate by hand') : t('Calibrate by hand')}</button>}
          </span>))}
        </div>
      )}
      {auto && <AutoCalibrateDialog aid={aid} camera={auto} onClose={() => setAuto(null)} onSaved={async () => { setAuto(null); await load() }}
        onHand={() => { const c = auto; setAuto(null); setCalib(c) }} />}
      {watch && <LiveView aid={aid} camera={watch} focus={focus} onClose={() => { setWatch(null); setFocus(undefined) }} />}
      {calib && <CalibrateDialog aid={aid} camera={calib} onClose={() => setCalib(null)} onSaved={async () => { setCalib(null); await load() }} />}
      {tracks.length > 0 && (
        <div className="b-scroll">
          <table className="tbl cam-tbl">
            <thead><tr><th>{t('Person')}</th><th>{t('Activity')}</th><th>{t('Workload')}</th><th>{t('Over the clip')}</th><th>{t('Worker')}</th></tr></thead>
            <tbody>{tracks.map((tr) => (
              <tr key={`${tr.run}-${tr.track}`}>
                <td dir="ltr">{tr.track}<br /><span className="muted small">{hhmmss(tr.at)}</span></td>
                <td>{!tr.activity ? '–' : view?.cameras.some((c) => c.stream && tr.track.startsWith(`${c.camera}-`))
                  ? <button className="link inline-flex items-center gap-1 p-0 text-start" title={t('See this worker on camera')}
                      onClick={() => { const cam = tr.track.slice(0, tr.track.lastIndexOf('-')); setFocus(tr.track); setWatch(cam) }}>{t(ACTIVITY[tr.activity] ?? tr.activity)}</button>
                  : t(ACTIVITY[tr.activity] ?? tr.activity)}{tr.source === 'rules' && <span className="muted small"> ({t('basic rules')})</span>}</td>
                <td><WorkloadChip w={{ class: tr.workload, activity: null, source: 'camera', confidence: tr.confidence }} small />
                  {tr.metabolicW && <div className="muted small" dir="ltr">{tr.metabolicW[0]}–{tr.metabolicW[1]} W</div>}
                  {tr.flags.length > 0 && <div className="muted small">{tr.flags.map((f) => t(FLAG[f] ?? f)).join(', ')}</div>}</td>
                <td className="strip-cell"><Timeline tr={tr} /></td>
                <td><select value={tr.worker ?? ''} onChange={(e) => link(tr, e.target.value)} aria-label={t('Worker for {p}', { p: tr.track })}>
                  <option value="">–</option>{crew.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select>
                  {tr.linkedBy === 'gps' && <div className="muted small">{t('recognised by wristband GPS ({c} %)', { c: Math.round(100 * (tr.linkConfidence ?? 0)) })}</div>}
                  {!tr.onMap && !tr.worker && <div className="muted small">{t('calibrate the camera to recognise workers')}</div>}</td>
              </tr>))}</tbody>
          </table>
        </div>
      )}
      {tracks.length > 0 && <p className="legend act-legend">{Object.keys(ACT_COLOR).filter((k) => tracks.some((x) => x.bouts.some((b) => b.label === k)))
        .map((k) => <span key={k}><i style={{ background: ACT_COLOR[k] }} />{t(ACTIVITY[k])}</span>)}</p>}
      {view && view.runs.length > 0 && (
        <details className="cam-runs"><summary className="muted small">{t('{n} clips analysed', { n: view.runs.length })}</summary>
          <ul>{view.runs.map((r) => (
            <li key={r.id}><span dir="ltr">{r.created.slice(0, 16).replace('T', ' ')}</span> · {r.camera} · {r.clip} · {t('{n} people', { n: r.tracks })}
              {' '}<ConfirmButton className="link small" label={t('Delete')} ask={t('Delete these results?')} yes={t('Delete')} onYes={async () => { await api.workloadDelete(aid, r.id); await load(); onChange() }} /></li>
          ))}</ul>
        </details>
      )}
    </div>
  )
}

const SLOW_REASON: Record<string, string> = {
  near_limit: 'near the heat limit', unsure: 'fast model unsure', changed: 'activity changed', new: 'new person', routine: 'routine',
}
const STREAM_STATE: Record<string, string> = {
  online: 'live', offline: 'no signal, reconnecting', stalled: 'no new picture', starting: 'connecting', connecting: 'connecting', stopped: 'stopped',
}

/** A live camera's state on its chip: "● live · 5 fps · 3 people", or why there is no picture; and Disconnect. */
function StreamState({ c, aid, onChange }: { c: CameraInfo; aid: string; onChange: () => void }) {
  const { t } = useT()
  const s = c.stream!
  const ok = s.state === 'online'
  return (
    <span className={`stream ${ok ? 'on' : 'off'}`}>
      <span className="small">● {t(STREAM_STATE[s.state] ?? s.state)}{ok && s.fps != null ? ` · ${s.fps} ${t('fps')}` : ''}{ok && s.people != null ? ` · ${t('{n} people', { n: s.people })}` : ''}</span>
      {ok && s.fps != null && s.fpsTarget && s.fps < 0.8 * s.fpsTarget && <span className="small" title={t('Set: {n} pictures per second. This computer cannot keep up with all cameras: results stay valid, but movements are seen less often.', { n: s.fpsTarget })}>({t('slower than set')})</span>}
      {s.simulated && <span className="small text-sky"> · {t('Simulated')}</span>}
      {' '}<button className="link small" onClick={async () => { await api.deleteStream(aid, c.camera); onChange() }}>{t('Disconnect')}</button>{' '}
    </span>
  )
}

/** Connect a camera stream (RTSP address from the camera or its recorder). The address can contain the camera's password:
 * it is sent once to the engine, kept there and never shown again. */
function LiveCameraForm({ aid, onDone }: { aid: string; onDone: () => void }) {
  const [kind, setKind] = useState<'real' | 'sim'>('real')
  if (kind === 'sim') return <SimCameraForm aid={aid} onDone={onDone} onReal={() => setKind('real')} />
  return <RealCameraForm aid={aid} onDone={onDone} onSim={() => setKind('sim')} />
}

/** A simulated camera (test only): real construction clips (SARD) read like a live site camera. */
function SimCameraForm({ aid, onDone, onReal }: { aid: string; onDone: () => void; onReal: () => void }) {
  const { t } = useT()
  const [name, setName] = useState('sim1')
  const [opts, setOpts] = useState<{ folder: string; activity: string | null; clips: number }[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  useEffect(() => { api.simcamOptions(aid).then((o) => { setOpts(o.options) }, (e) => setErr((e as Error).message)) }, [aid])
  const start = async () => {
    setErr(''); setBusy(true)
    // a mix of every activity, like a real site
    try { await api.simcamStart(aid, name, (opts ?? []).map((o) => o.folder)); onDone() } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  return (
    <div className="live-form">
      <span className="seg !m-0"><button onClick={onReal}>{t('Real camera')}</button><button className="on">{t('Simulated camera')}</button></span>
      <label>{t('Camera')} <input value={name} onChange={(e) => setName(e.target.value.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 32))} size={8} /></label>
      <button className="primary" disabled={!name || !opts?.length || busy} onClick={start}>{busy ? t('Preparing the clips…') : t('Start simulated camera')}</button>
      {err && <span className="error">{err}</span>}
    </div>
  )
}

function RealCameraForm({ aid, onDone, onSim }: { aid: string; onDone: () => void; onSim: () => void }) {
  const { t } = useT()
  const [name, setName] = useState('cam1')
  const [url, setUrl] = useState('')
  const [fps, setFps] = useState(5)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const save = async () => {
    setErr('')
    setBusy(true)
    try {
      await api.setStream(aid, name, url.trim(), fps)
      setUrl('')
      onDone()
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="live-form">
      <span className="seg !m-0"><button className="on">{t('Real camera')}</button><button onClick={onSim}>{t('Simulated camera')}</button></span>
      <label>{t('Camera')} <input value={name} onChange={(e) => setName(e.target.value.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 32))} size={8} /></label>
      <label>{t('Stream address')} <input type="password" autoComplete="off" dir="ltr" placeholder="rtsp://…" value={url} onChange={(e) => setUrl(e.target.value)} size={32} /></label>
      <label>{t('Pictures per second')} <input type="number" min={1} max={15} value={fps} onChange={(e) => setFps(Math.max(1, Math.min(15, Number(e.target.value) || 5)))} style={{ width: '4em' }} /></label>
      <button className="primary" disabled={!name || !url.trim() || busy} onClick={save}>{t('Connect')}</button>
      {err && <span className="error">{err}</span>}
      <p className="muted small">{t('The address (it may contain the camera password) is kept on the engine and never shown again. No video is recorded: each worker is analysed live and only the results are kept.')}</p>
    </div>
  )
}

const WEAK: Record<string, string> = {
  few_points: 'only {n} matching points', ground_error: 'about {e} m error on the ground',
  ambiguous: 'another camera position {d} m away fits almost as well: drop a pin near the camera',
  zoom_uncertain: "zoom uncertain: enter the camera's field of view", height: 'a camera {h} m above the ground is not plausible',
}

/** Automatic calibration: the engine finds the camera from its picture and the drone's 3D model. The user may drop one
 * pin where the camera hangs (faster, more reliable), then checks the model's outlines drawn over the picture. */
function AutoCalibrateDialog({ aid, camera, onClose, onSaved, onHand }: { aid: string; camera: string; onClose: () => void; onSaved: () => void; onHand: () => void }) {
  const { t } = useT()
  const [pin, setPin] = useState<[number, number] | null>(null)
  const [fov, setFov] = useState('')  // horizontal field of view from the camera's spec sheet, optional
  const [busy, setBusy] = useState('')
  const [err, setErr] = useState('')
  const [res, setRes] = useState<AutoCal | null>(null)
  const [v, setV] = useState(0)
  const mapEl = useRef<HTMLDivElement>(null)
  const marker = useRef<L.Marker | null>(null)
  const mapRef = useRef<L.Map | null>(null)
  useEffect(() => {
    const map = L.map(mapEl.current!, { maxZoom: 21, attributionControl: false })
    mapRef.current = map
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', { maxZoom: 21, maxNativeZoom: 19 }).addTo(map)
    let gone = false
    api.analysis(aid).then((a) => {
      if (gone) return
      map.invalidateSize()
      map.fitBounds(L.geoJSON(a.boundary).getBounds(), { padding: [10, 10] })
      api.orthoBounds(aid).then((b) => { if (!gone) L.imageOverlay(api.orthoUrl(aid), b).addTo(map) }).catch(() => undefined)
    })
    map.on('click', (e: L.LeafletMouseEvent) => setPin([e.latlng.lng, e.latlng.lat]))
    api.autoCalibration(aid, camera).then((r) => { if (!gone) { setRes(r); setV(Date.now()) } }, () => undefined)
    return () => { gone = true; map.remove() }
  }, [aid, camera])
  useEffect(() => {
    marker.current?.remove()
    if (pin && mapRef.current) marker.current = L.marker([pin[1], pin[0]], { icon: L.divIcon({ className: 'calib-pin', html: '<span>📷</span>', iconSize: [22, 22] }) }).addTo(mapRef.current)
  }, [pin])
  const find = async () => {
    setErr(''); setRes(null); setBusy(t('Finding the camera… {p}', { p: '0 %' }))
    try {
      const f = Number(fov)
      const { jobId } = await api.autoCalibrate(aid, camera, pin, fov && f >= 20 && f <= 150 ? f : null)
      await follow(jobId, (j) => setBusy(t('Finding the camera… {p}', { p: j.detail || '…' })))
      setRes(await api.autoCalibration(aid, camera)); setV(Date.now())
    } catch (e) { setErr((e as Error).message) } finally { setBusy('') }
  }
  const use = async () => {
    setErr('')
    try { await api.confirmAutoCalibration(aid, camera); onSaved() } catch (e) { setErr((e as Error).message) }
  }
  return (
    <div className="calib" role="dialog" aria-label={t('Calibrate camera {c} automatically', { c: camera })}>
      <header><b>{t('Calibrate camera {c} automatically', { c: camera })}</b><button className="link" onClick={onClose}>{t('Close')}</button></header>
      <p className="muted small">{t('The system finds where the camera is and where it looks by matching its picture to the drone 3D model. Optional: click on the map where the camera hangs, to make the search faster and more reliable.')}</p>
      <div className="calib-panes">
        <div className="calib-img">
          <span className="calib-pane-label">{res && res.status !== 'failed' ? t('3D model outlines drawn over the camera picture') : t('Camera picture')}</span>
          <div className="calib-frame">
            <img src={res && res.status !== 'failed' ? api.autoOverlayUrl(aid, camera, v) : api.cameraSnapshotUrl(aid, camera, Date.now() >> 16)} alt={t('Picture from camera {c}', { c: camera })} />
          </div>
        </div>
        <div className="calib-map-wrap active">
          <span className="calib-pane-label">{pin ? t('Camera pin placed (click again to move it)') : t('Site map: click where the camera hangs (optional)')}</span>
          <div ref={mapEl} className="calib-map" />
        </div>
      </div>
      {res && (
        <p className={res.status === 'ok' ? 'ok' : res.status === 'weak' ? 'warn' : 'error'}>
          {res.status === 'ok' && t('Camera found: about ±{e} m on the ground, {n} matching points. Check that the outlines sit on the buildings and ground, then use it.', { e: res.ground_error_m ?? '?', n: res.inliers ?? 0 })}
          {res.status === 'weak' && t('Camera found, but not precisely enough (about ±{e} m, {n} matching points). Drop the pin closer to the camera and try again, or calibrate by hand.', { e: res.ground_error_m ?? '?', n: res.inliers ?? 0 })}
          {res.status === 'weak' && (res.reasons ?? []).length > 0 && <><br /><span className="small">{(res.reasons ?? []).map((r) => t(WEAK[r.code] ?? r.code, r)).join('; ')}</span></>}
          {res.status === 'failed' && t('The camera picture could not be matched to the 3D model. The site may have changed since the drone flight, or the view shows too little. Drop a pin and try again, or calibrate by hand.')}
        </p>
      )}
      <div className="row">
        <label className="small">{t('Field of view (°), from the camera spec sheet, optional')}{' '}
          <input type="number" min={20} max={150} step={1} value={fov} onChange={(e) => setFov(e.target.value)} style={{ width: '5em' }} disabled={!!busy} /></label>
        <button className="primary" disabled={!!busy} onClick={find}>{res ? t('Search again') : t('Find the camera')}</button>
        {pin && <button className="small" disabled={!!busy} onClick={() => setPin(null)}>{t('Remove pin')}</button>}
        {res && res.status !== 'failed' && <button className={res.status === 'ok' ? 'primary' : 'small'} disabled={!!busy} onClick={use}>{t('Use this calibration')}</button>}
        <button className="link small" disabled={!!busy} onClick={onHand}>{t('Calibrate by hand instead')}</button>
        {busy && <span className="busy">{busy}</span>}
        {err && <span className="error">{err}</span>}
      </div>
    </div>
  )
}

const FLAG: Record<string, string> = { small_person: 'far from the camera', occluded: 'partly hidden', low_keypoint_conf: 'pose unclear', poor_view: 'poor view: effort range widened' }

/** Calibrate a camera, one spot at a time: a spot on the ground in the camera picture, then the same spot on the
 * site map; four spots or more. The engine then places everyone the camera sees on the map, which lets it recognise
 * workers from their wristbands' GPS. */
function CalibrateDialog({ aid, camera, onClose, onSaved }: { aid: string; camera: string; onClose: () => void; onSaved: () => void }) {
  const { t } = useT()
  const [img, setImg] = useState<[number, number][]>([])
  const [geo, setGeo] = useState<[number, number][]>([])  // lon, lat
  const [size, setSize] = useState<[number, number] | null>(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const mapEl = useRef<HTMLDivElement>(null)
  const marks = useRef<L.LayerGroup | null>(null)
  const waitingMap = useRef(false)  // a spot was clicked on the picture: the next click belongs on the map
  waitingMap.current = img.length > geo.length
  useEffect(() => {
    const map = L.map(mapEl.current!, { maxZoom: 21, attributionControl: false })
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', { maxZoom: 21, maxNativeZoom: 19 }).addTo(map)
    marks.current = L.layerGroup().addTo(map)
    let gone = false  // the dialog may close before the site loads
    api.analysis(aid).then((a) => {
      if (gone) return
      map.invalidateSize()  // the dialog has its final size now
      map.fitBounds(L.geoJSON(a.boundary).getBounds(), { padding: [10, 10] })
      api.orthoBounds(aid).then((b) => { if (!gone) L.imageOverlay(api.orthoUrl(aid), b).addTo(map) }).catch(() => undefined)
    })
    map.on('click', (e: L.LeafletMouseEvent) => { if (waitingMap.current) setGeo((g) => [...g, [e.latlng.lng, e.latlng.lat]]) })
    return () => { gone = true; map.remove() }
  }, [aid])
  useEffect(() => {  // numbered markers on the map
    marks.current?.clearLayers()
    geo.forEach(([lng, lat], i) => marks.current?.addLayer(L.marker([lat, lng], { icon: L.divIcon({ className: 'calib-pin', html: `<span>${i + 1}</span>`, iconSize: [22, 22] }) })))
  }, [geo])
  const onImg = (e: React.MouseEvent<HTMLImageElement>) => {
    if (img.length > geo.length) return  // first the same spot on the map
    const el = e.currentTarget, r = el.getBoundingClientRect()
    setSize([el.naturalWidth, el.naturalHeight])
    setImg((p) => [...p, [((e.clientX - r.left) / r.width) * el.naturalWidth, ((e.clientY - r.top) / r.height) * el.naturalHeight]])
  }
  const n = Math.min(img.length, geo.length)
  const save = async () => {
    setBusy(true); setErr('')
    try {
      await api.calibrateCamera(aid, camera, { image: img.slice(0, n), lonlat: geo.slice(0, n), size: size ?? [0, 0] })
      onSaved()
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  return (
    <div className="calib" role="dialog" aria-label={t('Calibrate camera {c}', { c: camera })}>
      <header><b>{t('Calibrate camera {c}', { c: camera })}</b><button className="link" onClick={onClose}>{t('Close')}</button></header>
      <p className="muted small">{t('Pick 4 spots on the ground that you can see in both the camera picture and the map: a building corner where it meets the ground, a gate post, a manhole, the corner of a slab. This tells the system where each person in the camera stands on the site.')}</p>
      <p className="calib-step">
        <b>{t('Spot {n}', { n: img.length > geo.length ? img.length : img.length + 1 })}</b>{' '}
        {img.length > geo.length ? t('Now click the same spot on the map →')
          : t('← Click a spot on the ground in the camera picture that you can also find on the map (a building corner, a post, a road marking).')}
        {n >= 4 && img.length === geo.length && <span className="ok"> {t('Enough spots: you can save (more spots = more precise).')}</span>}
      </p>
      <div className="calib-panes">
        <div className={`calib-img${img.length > geo.length ? '' : ' active'}`}>
          <span className="calib-pane-label">{t('Camera picture')}</span>
          <div className="calib-frame">
            <img src={api.cameraSnapshotUrl(aid, camera, Date.now() >> 16)} alt={t('Picture from camera {c}', { c: camera })} onClick={onImg}
              onLoad={(e) => setSize([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])} />
            {size && img.map(([u, v], i) => <span key={i} className="calib-dot" style={{ left: `${(100 * u) / size[0]}%`, top: `${(100 * v) / size[1]}%` }}>{i + 1}</span>)}
          </div>
        </div>
        <div className={`calib-map-wrap${img.length > geo.length ? ' active' : ''}`}>
          <span className="calib-pane-label">{t('Site map')}</span>
          <div ref={mapEl} className="calib-map" />
        </div>
      </div>
      <div className="row">
        <span className="small">{t('{n} of 4 spots done', { n })}</span>
        <button className="small" disabled={!img.length}
          onClick={() => (img.length > geo.length ? setImg((p) => p.slice(0, -1)) : (setImg((p) => p.slice(0, -1)), setGeo((g) => g.slice(0, -1))))}>{t('Undo')}</button>
        <button className="primary" disabled={n < 4 || img.length !== geo.length || busy} onClick={save}>{t('Save')}</button>
        {err && <span className="error">{err}</span>}
      </div>
    </div>
  )
}

const REC: Record<ExposureInfo['recovery'], [string, string, string]> = {  // label, background, ink
  ok: ['Recovery OK', '#cfe8d8', '#16222d'], not_required: ['No break needed', '#e6ebef', '#16222d'],
  short: ['Break too short', '#f2d33a', '#16222d'], insufficient: ['No cool break', '#d7301f', '#ffffff'],
}
const hm = (min: number) => (min >= 60 ? `${Math.floor(min / 60)} h ${String(min % 60).padStart(2, '0')}` : `${min} min`)

/** Agent 2 on a worker tile: is their recovery from the heat enough this hour? */
export function RecoveryChip({ e }: { e?: ExposureInfo | null }) {
  const { t } = useT()
  // no fixed NIOSH schedule at this heat and workload: say nothing (the wristband may still ask for breaks)
  if (!e || e.recovery === 'not_required') return null
  const [label, bg, ink] = REC[e.recovery]
  return <span className="chip small" style={{ background: bg, color: ink }} title={t('Cool rest in the last hour: {d} of {r} min', { d: e.restDone, r: e.restRequired })}>{t(label)}</span>
}

/** Agent 2 on the worker card: heat now, time in heat today, the last cool break. */
export function ExposureLine({ e }: { e?: ExposureInfo | null }) {
  const { t } = useT()
  if (!e) return null
  return (
    <div className="exposure">
      <span className="muted small">{t('Heat exposure')}:</span> <RecoveryChip e={e} />
      <p className="small">
        {e.wbgt != null && <>{t('WBGT where they are: {w} °C', { w: e.wbgt.toFixed(1) })}{e.coolArea ? ` (${t('cool area')})` : ''} · </>}
        {t('in heat today: {d}', { d: hm(e.minutesHot) })} · {e.minutesSinceRecovery != null ? t('last cool break {m} ago', { m: hm(e.minutesSinceRecovery) }) : t('no cool break yet')}
        {e.restRequired > 0 && <> · {t('cool rest this hour: {d} of {r} min', { d: e.restDone, r: e.restRequired })}</>}
      </p>
    </div>
  )
}


/** Live view of one camera: the picture with a box around each worker, Agent 1's activity now (2-s fast path) and the
 * effort over the last minute. A simulated camera shows its own picture and the true label of the clip playing; a
 * real camera's live picture is never shown (privacy): the boxes sit on its still photo. */
export function LiveView({ aid, camera, onClose, focus, who }: { aid: string; camera: string; onClose: () => void
  focus?: string; who?: string }) {   // focus: the camera track of one worker, highlighted (opened from their activity)
  const { t } = useT()
  const [v, setV] = useState(0)
  const [d, setD] = useState<CamLive | null>(null)
  useEffect(() => {
    let on = true
    const tick = () => api.cameraLive(aid, camera).then((x) => { if (on) { setD(x); setV(Date.now()) } }, () => undefined)
    tick()
    const id = window.setInterval(tick, 1000)
    return () => { on = false; window.clearInterval(id) }
  }, [aid, camera])
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  const W = d?.w || 1280, H = d?.h || 720
  const src = d?.picture === 'live' ? api.cameraLiveJpg(aid, camera, v) : api.cameraSnapshotUrl(aid, camera, 0)
  const col = (a: string | null) => (a ? ACT_COLOR[a] ?? '#38bdf8' : '#94a3b8')
  return createPortal(
    <div className="fixed inset-0 z-[3000] grid place-items-center bg-black/50 p-4" onClick={onClose}>
      <section role="dialog" aria-label={t('Live view')} className="grid max-h-[92vh] w-[min(1100px,100%)] gap-2 overflow-auto rounded-xl bg-card p-3 shadow-card" onClick={(e) => e.stopPropagation()}>
        <header className="flex items-center gap-2"><b className="flex-1">{t('Live view')} · {camera}{d?.simulated ? ` · ${t('Simulated camera')}` : ''}{who ? ` · ${who}` : ''}</b>
          <button className="small" onClick={onClose}>{t('Close')}</button></header>
        {!d?.live ? <p className="muted">{t('Waiting for the camera… the first pictures take a few seconds (the models are loading).')}</p> : (
          <div className="relative w-full overflow-hidden rounded-lg bg-black" style={{ aspectRatio: `${W} / ${H}` }}>
            <img src={src} alt="" className="absolute inset-0 h-full w-full object-contain" />
            <svg className="absolute inset-0 h-full w-full" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid meet" aria-hidden>
              {(d.people ?? []).map((p) => {
                const [x0, y0, x1, y1] = p.box
                const label = `${p.track.split('-').pop()} · ${p.activity ? t(ACTIVITY[p.activity] ?? p.activity) : t('looking…')}${p.effort ? ` · ${p.effort.lo}–${p.effort.hi} W` : ''}`
                const me = focus === p.track, dim = !!focus && !me
                return <g key={p.track} opacity={dim ? 0.35 : 1}>
                  <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="none" stroke={col(p.activity)} strokeWidth={Math.max(2, W / (me ? 180 : 400))} />
                  <rect x={x0} y={Math.max(0, y0 - W / 45)} width={Math.min(W - x0, label.length * W / 140)} height={W / 45} fill={col(p.activity)} />
                  <text x={x0 + 4} y={Math.max(W / 60, y0 - W / 160)} fontSize={W / 70} fill="#0b1220" fontWeight={700}>{label}</text>
                </g>
              })}
            </svg>
          </div>
        )}
        {focus && d?.live && !(d.people ?? []).some((p) => p.track === focus) && <p className="m-0 text-meta text-mute">{t('{w} is not in view of this camera right now.', { w: who ?? focus })}</p>}
        {d?.simulated && d.truth && <p className="m-0 text-meta">{t('Clip playing')}: <b>{t(d.truth.folder)}</b>{d.truth.activity ? ` (${t(ACTIVITY[d.truth.activity] ?? d.truth.activity)})` : ''}</p>}
        {d?.live && (d.people ?? []).length > 0 && (
          <table className="tbl"><thead><tr><th>{t('Person')}</th><th>{t('Activity now')}</th><th>{t('Effort, last minute')}</th><th>{t('Worker')}</th></tr></thead>
            <tbody>{(d.people ?? []).map((p) => (
              <tr key={p.track}><td dir="ltr">{p.track}</td><td>{p.activity ? `${t(ACTIVITY[p.activity] ?? p.activity)}${p.p != null ? ` (${Math.round(p.p * 100)} %)` : ''}` : '–'}</td>
                <td>{p.effort ? `${p.effort.lo}–${p.effort.hi} W` : t('after the first minute')}</td><td>{p.worker ?? <span className="muted">{t('not linked')}</span>}</td></tr>))}
            </tbody></table>)}
        <p className="m-0 muted small">{t('Boxes: worker detection and tracking (YOLO). Activity: video model over the last 2 s (X-CLIP + trained layer). Effort: the Workload & Activity agent each minute, with the methods of "How effort in watts is calculated". Link a person to a registered worker in the table below the cameras.')}</p>
      </section>
    </div>,
    document.body,
  )
}
