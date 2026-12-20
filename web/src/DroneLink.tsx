import { useEffect, useRef, useState } from 'react'
import { Battery, Check, CircleAlert, CircleHelp, Gauge, Home, MapPin, Navigation, Pause, Play, PlaneLanding, Radio, Satellite, Send, ShieldCheck, Unplug } from 'lucide-react'
import { flight, type DjiStatus, type FlightResult, type FlightRun, type LinkStatus, type Mission, type MissionRecord } from './api'
import { DjiPanel } from './DjiLink'
import { useT } from './lang'
import { GREEN, Info, ORANGE, Pill, RED } from './kit'

/** Which drone the engine talks to: the ArduPilot simulator on this computer (make sitl) or a real ArduPilot / PX4
 * drone at its telemetry address. DJI drones have no live link here (DJI Cloud API, not built). */
export type LinkKind = 'sitl' | 'mavlink' | 'dji'
export function ConnectPanel({ link, setLink, onErr, dji, site = null, allowed }: { link: LinkStatus | null; setLink: (l: LinkStatus | null) => void; onErr: (e: string) => void; dji: DjiStatus | null; site?: string | null
  allowed: LinkKind[] }) {   // the ways the chosen drone can be connected (the simulator is a test flight for any drone)
  const { t } = useT()
  const [kind, setKind] = useState<LinkKind>(allowed[0] ?? 'sitl')
  useEffect(() => { if (allowed.length) setKind(allowed[0]) }, [allowed.join(',')])  // eslint-disable-line react-hooks/exhaustive-deps -- another drone: its own connection first
  const [address, setAddress] = useState('udpin:0.0.0.0:14550')
  const [busy, setBusy] = useState(false)
  const on = !!link?.kind
  const connect = async () => {
    if (kind === 'dji') return   // DJI drones connect from DJI Pilot 2, not from here
    setBusy(true); onErr('')
    try { setLink(await flight.connect(kind, kind === 'mavlink' ? address : null, site)) } catch (e) { onErr((e as Error).message) } finally { setBusy(false) }
  }
  const disconnect = async () => { setBusy(true); try { setLink(await flight.disconnect()) } finally { setBusy(false) } }
  return (
    <div className="grid gap-2 border-0 border-t border-dashed border-line pt-2 text-body">
      {!on && !allowed.length ? <small className="text-mute">{t('Choose your drone to see how it connects.')}</small> : !on ? (
        <div className="flex flex-wrap items-end gap-2">
          <label className="grid min-w-[200px] flex-1 gap-0.5">{t('Connect to')}
            <select value={kind} onChange={(e) => setKind(e.target.value as LinkKind)}>
              {allowed.includes('dji') && <option value="dji">{t('DJI drone (DJI Pilot 2)')}</option>}
              {allowed.includes('mavlink') && <option value="mavlink">{t('ArduPilot / PX4 drone (MAVLink)')}</option>}
              {allowed.includes('sitl') && <option value="sitl">{t('Simulator (ArduPilot)')}</option>}
            </select>
          </label>
          {kind === 'mavlink' && <label className="grid min-w-[200px] flex-1 gap-0.5">{t('Address')}<input dir="ltr" value={address} onChange={(e) => setAddress(e.target.value)} placeholder="udpin:0.0.0.0:14550" /></label>}
          {kind !== 'dji' && <button className="primary" disabled={busy} onClick={connect}><Radio size={14} className="me-1 inline" />{busy ? t('Connecting…') : t('Connect')}</button>}
        </div>
      ) : (
        <div className="flex flex-wrap items-center gap-2">
          {link!.kind === 'sitl' && <Pill c={ORANGE}>{t('SIMULATOR')}</Pill>}
          {link!.connected ? <Pill c={GREEN}>{t('Connected')}</Pill> : <Pill c={RED}>{t('No answer from the drone')}</Pill>}
          <span className="text-mute" dir="ltr">{link!.address}</span>
          <span className="flex-1" />
          <button className="small" disabled={busy} onClick={disconnect}><Unplug size={13} className="me-1 inline" />{t('Disconnect')}</button>
        </div>
      )}
      {!on && kind === 'dji' && <DjiPanel st={dji} />}
      {on && !link!.connected && link!.kind === 'sitl' && <small className="text-mute">{t('Start the simulator first: in the terminal, run "make sitl" in the project folder (it takes about 30 s to be ready).')}</small>}
      {on && link!.connected && <Telemetry l={link!} />}
    </div>
  )
}

function Telemetry({ l }: { l: LinkStatus }) {
  const { t } = useT()
  const fix = l.gpsFix == null ? '–' : l.gpsFix >= 3 ? t('{n} satellites', { n: l.satellites ?? 0 }) : t('no GPS fix')
  return (
    <div className="grid grid-cols-3 gap-1.5 max-[500px]:grid-cols-2">
      <Tile icon={<Navigation size={14} />} label={t('Mode')} v={`${l.mode ?? '–'}${l.armed ? ` · ${t('armed')}` : ''}`} />
      <Tile icon={<Battery size={14} />} label={t('Battery')} v={l.battery != null ? `${l.battery} %` : l.voltage ? `${l.voltage} V` : '–'} c={l.battery != null && l.battery < 25 ? RED : undefined} />
      <Tile icon={<Satellite size={14} />} label={t('GPS')} v={fix} />
      <Tile icon={<MapPin size={14} />} label={t('Height')} v={l.alt != null ? `${l.alt} m` : '–'} />
      <Tile icon={<Gauge size={14} />} label={t('Speed')} v={l.speed != null ? `${l.speed} m/s` : '–'} />
      <Tile icon={<Send size={14} />} label={t('Mission step')} v={l.mission ? `${l.missionItem ?? 0} / ${l.mission.count - 1}` : '–'} />
    </div>
  )
}

/** Live control of the connected drone: send one battery of the approved mission, then start, pause, resume, come
 * home or land. No motor stop: in the air that drops the drone. The pilot's controller can always take over. */
export function FlightControl({ link, setLink, record, mission, onErr }: {
  link: LinkStatus | null; setLink: (l: LinkStatus) => void; record: MissionRecord | null; mission: Mission | null; onErr: (e: string) => void
}) {
  const { t } = useT()
  const [sortie, setSortie] = useState(0)
  const [busy, setBusy] = useState<string | null>(null)
  const [clear, setClear] = useState(false)
  const live = !!link?.connected
  const approved = record?.status === 'approved'
  const onDrone = !!link?.mission && link.mission.id === record?.id
  const run = async (what: string, f: () => Promise<LinkStatus>) => {
    setBusy(what); onErr('')
    try { setLink(await f()) } catch (e) { onErr((e as Error).message) } finally { setBusy(null) }
  }
  const real = link?.kind === 'mavlink'
  const reason = !live ? t('Connect a drone or the simulator in the Drone step.') : !approved ? t('Approve the mission first.') : !onDrone ? t('Send the mission to the drone first.') : ''
  return (
    <div className="grid gap-2 text-body">
      {live && <Telemetry l={link!} />}
      {live && link!.kind === 'sitl' && <p className="m-0 font-semibold text-warn">{t('SIMULATOR: no real drone flies. Use it to practise and to test the link.')}</p>}
      <div className="flex flex-wrap items-end gap-2">
        {mission && mission.sorties.length > 1 && (
          <label className="grid gap-0.5">{t('Battery')}
            <select value={sortie} onChange={(e) => setSortie(+e.target.value)}>{mission.sorties.map((s) => <option key={s.index} value={s.index}>{t('Battery {n}', { n: s.index + 1 })}</option>)}</select>
          </label>
        )}
        <button disabled={!live || !approved || !!busy} onClick={() => run('send', () => flight.send(record!.id, sortie))}>
          <Send size={13} className="me-1 inline" />{busy === 'send' ? t('Sending…') : onDrone ? t('Send again') : t('Send mission to the drone')}</button>
        {onDrone && <span className="text-good">{t('On the drone: battery {n}, {m} steps', { n: link!.mission!.sortie + 1, m: link!.mission!.count })}</span>}
      </div>
      {real && onDrone && <label className="flex items-start gap-2"><input type="checkbox" className="mt-0.5" checked={clear} onChange={(e) => setClear(e.target.checked)} /><span>{t('The take-off area is clear and the pilot holds the controller, ready to take over.')}</span></label>}
      <div className="flex flex-wrap gap-1.5">
        <button className="primary inline-flex items-center gap-1" disabled={!!reason || !!busy || (real && !clear)} onClick={() => run('start', () => flight.command('start', clear))}><Play size={14} />{t('Start flight')}</button>
        <button className="inline-flex items-center gap-1" disabled={!live || !!busy} onClick={() => run('pause', () => flight.command('pause'))}><Pause size={14} />{t('Pause')}</button>
        <button className="inline-flex items-center gap-1" disabled={!live || !onDrone || !!busy} onClick={() => run('resume', () => flight.command('resume'))}><Play size={14} />{t('Resume')}</button>
        <button className="inline-flex items-center gap-1" disabled={!live || !!busy} onClick={() => run('rth', () => flight.command('rth'))}><Home size={14} />{t('Return home')}</button>
        <button className="inline-flex items-center gap-1 text-bad" disabled={!live || !!busy} onClick={() => run('land', () => flight.command('land'))}><PlaneLanding size={14} />{t('Land now')}</button>
      </div>
      <p className="m-0 flex items-center gap-1 text-mute">{reason || t('The pilot\'s controller can always take over.')}{!reason && <Info>{t('Pause holds the drone where it is. Land now lands it on the spot. The pilot\'s controller can take over at any time.')}</Info>}</p>
      {live && (link!.texts?.length ?? 0) > 0 && (
        <ul className="m-0 grid list-none gap-0.5 rounded-md bg-card2 p-2 text-meta" dir="ltr">
          {link!.texts!.slice().reverse().map((m, i) => <li key={i} className={m.severity <= 3 ? 'text-bad' : m.severity <= 4 ? 'text-warn' : 'text-ink/80'}>{new Date(m.at * 1000).toLocaleTimeString()} {m.text}</li>)}
        </ul>
      )}
    </div>
  )
}

const Tile = ({ icon, label, v, c }: { icon: React.ReactNode; label: string; v: string; c?: string }) => (
  <div className="grid gap-0.5 rounded-lg bg-card2 px-2 py-1.5"><span className="flex items-center gap-1 text-cap text-mute">{icon}{label}</span><b className="text-body" dir="auto" style={c ? { color: c } : undefined}>{v}</b></div>
)

const STATUS_C = { PASS: GREEN, FAIL: RED, UNVERIFIED: ORANGE } as const

/** After a flight: did the drone fly the approved mission? The engine compares, independently of the planner, what
 * the drone holds, the waypoints it reached and the photos it triggered (engine/flight/validate.py). A simulator flight
 * is checked by itself when it lands. Planned is dashed on the map, flown is solid. */
export function FlightCheck({ link, record, onShow, onFocus }: {
  link: LinkStatus | null; record: MissionRecord | null; onShow: (r: FlightResult | null) => void; onFocus: (p: { lat: number; lon: number }) => void
}) {
  const { t } = useT()
  const [runs, setRuns] = useState<FlightRun[]>([])
  const [sel, setSel] = useState<string | null>(null)
  const [res, setRes] = useState<FlightResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const wasArmed = useRef(false)
  const mid = record?.status === 'approved' ? record.id : null
  const liveId = link?.flight?.mission === mid ? link?.flight?.id ?? null : null

  useEffect(() => {   // this mission's flights; refreshed when a new one starts or the drone lands
    if (!mid) { setRuns([]); return }
    let gone = false
    flight.flights(mid).then((r) => {
      if (gone) return
      setRuns(r)   // a flight that just started is shown; otherwise keep the one chosen
      setSel((s) => (liveId && r.some((x) => x.id === liveId) ? liveId : s && r.some((x) => x.id === s) ? s : r[0]?.id ?? null))
    }).catch(() => undefined)
    return () => { gone = true }
  }, [mid, liveId, link?.armed])

  useEffect(() => {   // the chosen flight's result on the map
    if (!mid || !sel) { setRes(null); onShow(null); return }
    let gone = false
    flight.flightResult(mid, sel).then((r) => { if (!gone) { setRes(r.result); onShow(r.result) } }).catch(() => undefined)
    return () => { gone = true }
  }, [mid, sel]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => onShow(null), []) // eslint-disable-line react-hooks/exhaustive-deps

  const check = async (fid: string) => {
    if (!mid) return
    setBusy(true); setErr('')
    try {
      const r = await flight.checkFlight(mid, fid)
      setRes(r.result); onShow(r.result); setSel(fid)
      setRuns((rs) => rs.map((x) => (x.id === fid ? { ...x, state: r.state, completed: r.completed, check: r.check } : x)))
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }

  useEffect(() => {   // a simulator flight that just landed is checked by itself
    const armed = !!link?.armed
    if (wasArmed.current && !armed && liveId && link?.kind === 'sitl') {
      const id = liveId
      const tm = setTimeout(() => { void check(id) }, 3000)
      wasArmed.current = armed
      return () => clearTimeout(tm)
    }
    wasArmed.current = armed
  }, [link?.armed]) // eslint-disable-line react-hooks/exhaustive-deps

  if (!mid) return <p className="m-0 text-body text-mute">{t('Approve the mission and fly it: the check of the flight appears here.')}</p>
  if (!runs.length) return <p className="m-0 text-body text-mute">{t('No flight of this mission yet. Send it to the drone or the simulator in Flight control.')}</p>
  const run = runs.find((r) => r.id === sel) ?? runs[0]
  const flying = run.id === liveId && !!link?.armed
  const steps: [string, 'done' | 'now' | 'bad' | 'todo'][] = [
    [t('Planned'), 'done'], [t('Uploaded'), 'done'],
    [t('Executing'), flying ? 'now' : run.check || run.state !== 'uploaded' ? 'done' : 'todo'],
    [t('Completed'), flying ? 'todo' : run.completed === 'PASS' ? 'done' : run.completed ? 'bad' : 'todo'],
    [run.state === 'failed' ? t('Failed') : t('Validated'), run.state === 'validated' ? 'done' : run.state === 'failed' ? 'bad' : 'todo'],
  ]
  const c = res?.counts
  const fails = res?.checks.filter((x) => x.acceptance && x.status !== 'PASS') ?? []
  return (
    <div className="grid gap-2 text-body">
      <div className="flex flex-wrap items-center gap-2">
        {runs.length > 1 && (
          <select value={run.id} onChange={(e) => setSel(e.target.value)} aria-label={t('Flight')}>
            {runs.map((r) => <option key={r.id} value={r.id}>{new Date(r.uploadedAt * 1000).toLocaleString()} · {t('Battery {n}', { n: r.sortie + 1 })}{r.kind === 'sitl' ? ` · ${t('simulator')}` : ''}</option>)}
          </select>
        )}
        <ol className="m-0 flex list-none flex-wrap items-center gap-1 p-0" aria-label={t('Flight status')}>
          {steps.map(([label, st], i) => (
            <li key={i} className="flex items-center gap-1">
              {i > 0 && <span className="text-mute" aria-hidden>›</span>}
              <span className={`rounded-full px-2 py-0.5 text-meta ${st === 'todo' ? 'bg-card2 text-mute' : ''}`}
                style={st === 'todo' ? undefined : { background: `${st === 'bad' ? RED : st === 'now' ? ORANGE : GREEN}26`, color: st === 'bad' ? RED : st === 'now' ? ORANGE : GREEN }}>{label}</span>
            </li>
          ))}
        </ol>
        <span className="flex-1" />
        <button className="small inline-flex items-center gap-1" disabled={busy || flying} onClick={() => check(run.id)}>
          <ShieldCheck size={13} />{busy ? t('Checking…') : run.check ? t('Check again') : t('Check the flight')}</button>
      </div>
      {err && <p className="m-0 text-bad">{err}</p>}
      {res && c && (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <Pill c={res.overall === 'PASS' ? GREEN : RED}>{res.overall === 'PASS' ? t('Flown as approved') : t('Not flown as approved')}</Pill>
            {res.simulated && <span className="text-meta text-warn">{t('Simulator: shows that the mission file works, not how a real drone flies.')}</span>}
            <Info>{t('Compared with the approved mission by the engine, not by the planner: the mission read back from the drone, its telemetry and its own flight log. Each check passes, fails, or stays unverified when no log shows the event. Rules and geometry only, no AI.')}</Info>
          </div>
          <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">
            <Tile icon={<Navigation size={14} />} label={t('Waypoints reached')} v={`${c.reachedWaypoints} / ${c.plannedWaypoints}`} c={c.reachedWaypoints === c.plannedWaypoints ? GREEN : RED} />
            <Tile icon={<Check size={14} />} label={t('Photos triggered')} v={`${c.matchedTriggers} / ${c.plannedTriggers}${c.extraTriggers ? ` +${c.extraTriggers}` : ''}`} c={c.matchedTriggers === c.plannedTriggers && !c.extraTriggers ? GREEN : RED} />
            <Tile icon={<MapPin size={14} />} label={t('Photo position error')} v={res.deviation.triggers ? t('{a} m typical · {b} m max', { a: res.deviation.triggers.median.toFixed(1), b: res.deviation.triggers.max.toFixed(1) }) : '–'}
              c={res.deviation.triggers ? (res.deviation.triggers.max <= 2 ? GREEN : RED) : undefined} />
            <Tile icon={<ShieldCheck size={14} />} label={t('Checks passed')} v={`${c.passed} / ${c.checks}${c.unverified ? ` · ${t('{n} unverified', { n: c.unverified })}` : ''}`} c={c.passed === c.checks ? GREEN : RED} />
          </div>
          {fails.length > 0 && (
            <ul className="m-0 grid list-none gap-1 p-0">
              {fails.map((x) => (
                <li key={x.id} className="flex items-start gap-1.5" style={{ color: STATUS_C[x.status] }}>
                  {x.status === 'FAIL' ? <CircleAlert size={14} className="mt-0.5 shrink-0" /> : <CircleHelp size={14} className="mt-0.5 shrink-0" />}
                  <span><b>{t(x.name)}</b>{x.cause ? <span className="text-ink/80">: {x.cause}</span> : null}</span>
                </li>
              ))}
            </ul>
          )}
          <details className="text-meta">
            <summary className="cursor-pointer text-sky">{t('All checks, waypoints and photo triggers')}</summary>
            <table className="mt-1 w-full border-collapse text-meta">
              <tbody>
                {res.checks.map((x) => (
                  <tr key={x.id} className="border-0 border-t border-solid border-line">
                    <td className="py-0.5 pe-2 font-semibold" style={{ color: STATUS_C[x.status] }}>{x.status === 'PASS' ? t('Pass') : x.status === 'FAIL' ? t('Fail') : t('Unverified')}</td>
                    <td className="py-0.5 pe-2">{t(x.name)}{!x.acceptance && <span className="text-mute"> ({t('information')})</span>}</td>
                    <td className="py-0.5 text-ink/80" dir="auto">{x.value ?? ''}{x.criterion ? <span className="text-mute"> · {x.criterion}</span> : null}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="m-0 mt-2 text-mute">{t('Click a row to show it on the map.')}</p>
            <div className="mt-1 grid max-h-56 gap-0.5 overflow-auto sm:grid-cols-2">
              {res.triggers.map((r) => (
                <button key={`p${r.i}`} className="flex justify-between gap-2 rounded px-1.5 py-0.5 text-start text-meta" onClick={() => onFocus({ lat: r.execLat ?? r.lat, lon: r.execLon ?? r.lon })}>
                  <span>{t('Photo {n}', { n: r.i })}{res.waypoints[r.i - 1] && !res.waypoints[r.i - 1].reached ? ` · ${t('waypoint not reached')}` : ''}</span>
                  <b style={{ color: !r.matched ? RED : (r.devM ?? 0) > 2 ? ORANGE : GREEN }}>{r.matched ? `${r.devM?.toFixed(1)} m` : t('not triggered')}</b>
                </button>
              ))}
              {res.extraTriggers.map((r) => (
                <button key={`x${r.trigger}`} className="flex justify-between gap-2 rounded px-1.5 py-0.5 text-start text-meta" onClick={() => onFocus({ lat: r.lat, lon: r.lon })}>
                  <span>{t('Trigger {n}', { n: r.trigger })}</span><b style={{ color: RED }}>{t('not planned')}</b>
                </button>
              ))}
            </div>
          </details>
        </>
      )}
    </div>
  )
}
