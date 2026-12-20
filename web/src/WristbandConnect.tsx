import { useCallback, useEffect, useState } from 'react'
import { Copy, FlaskConical, Link2, Square } from 'lucide-react'
import { api, url, type WorkerRow } from './api'
import { useT } from './lang'
import { hhmm } from './WorkerPages'

export type SimScenario = 'normal' | 'strain' | 'emergency' | 'unwell' | 'lost' | 'obeys' | 'ignores' | 'sun_rest'
export const SIM_SCENARIOS: SimScenario[] = ['normal', 'strain', 'emergency', 'unwell', 'lost', 'obeys', 'ignores', 'sun_rest']
/** What each test makes the simulated wristband send (never a level: the agents and the risk engine decide). */
export const SIM_LABEL: Record<SimScenario, string> = { normal: 'Normal day', strain: 'Heat strain builds up', emergency: 'Emergency (heat stroke signs)',
  unwell: 'Worker presses "I feel unwell"', lost: 'Wristband lost (no signal)',
  obeys: 'Follows the wristband (goes to the shade)', ignores: 'Ignores the wristband (keeps working)', sun_rest: 'Stops, but rests in the sun' }

/** The worker's wristband in the registration form: is it sending, connect a real one (the site's live key and
 * address, shown once), or simulate it (test only: readings made up in real time by the engine, sent through the
 * same live path as a real wristband). */
export function WristbandConnect({ aid, wid, device, canManage }: { aid: string; wid: string; device: string; canManage: boolean }) {
  const { t } = useT()
  const [row, setRow] = useState<WorkerRow | null>(null)
  const [sim, setSim] = useState<SimScenario | null>(null)
  const [live, setLive] = useState<{ active: boolean; simulatedOnly?: boolean } | null>(null)
  const [key, setKey] = useState<{ key: string; endpoint: string; header: string } | null>(null)
  const [open, setOpen] = useState(false)
  const [scenario, setScenario] = useState<SimScenario>('normal')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [copied, setCopied] = useState('')
  const load = useCallback(async () => {
    const [w, s, l] = await Promise.all([api.workers(aid).catch(() => null), api.wristsim(aid).catch(() => null), api.liveStatus(aid).catch(() => null)])
    setRow(w?.workers.find((x) => x.id === wid) ?? null)
    setSim(s?.workers[wid]?.scenario ?? null)
    setLive(l)
  }, [aid, wid])
  useEffect(() => {
    load()
    const id = window.setInterval(load, 10000)   // the status follows the wristband
    return () => window.clearInterval(id)
  }, [load])
  const act = async (f: () => Promise<unknown>) => {
    setErr(''); setBusy(true)
    try { await f(); await load(); window.dispatchEvent(new Event('solguard:runs-changed')) } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  const copy = (v: string, what: string) => { navigator.clipboard?.writeText(v).then(() => setCopied(what), () => undefined) }
  const on = row && row.signal !== 'off'
  const state = !row ? { c: 'var(--muted)', text: t('Not connected yet: no reading from this wristband today') }
    : row.signal === 'lost' ? { c: '#f59e0b', text: t('No signal since {t}', { t: hhmm(row.last) }) }
    : row.signal === 'off' ? { c: 'var(--muted)', text: t('Outside working time: readings are not kept') }
    : { c: '#22c55e', text: t('Sending · last reading {t}', { t: hhmm(row.last) }) }
  const realKey = live?.active && !live.simulatedOnly
  return (
    <div className="grid gap-1.5 rounded-lg border border-solid border-line p-2 text-meta">
      <span className="flex items-center gap-1.5">
        <i className="h-2.5 w-2.5 flex-none rounded-full" style={{ background: state.c }} aria-hidden />
        <span className="flex-1">{state.text}</span>
        {on && row?.battery != null && <span className="text-mute">🔋 {Math.round(row.battery)} %</span>}
      </span>
      {sim && <span className="flex items-center gap-1.5 font-semibold text-sky"><FlaskConical size={13} />{t('Simulated wristband')} · {t(SIM_LABEL[sim])}</span>}
      {sim && !row && <span className="text-cap text-mute">{t('First reading within {s} s. Outside the site\'s working hours readings are not kept.', { s: 10 })}</span>}
      {canManage && (
        <span className="flex flex-wrap gap-1.5">
          <button className="small" onClick={() => setOpen(!open)}><Link2 size={12} className="me-1 align-[-2px]" />{t('Connect wristband')}</button>
          {sim
            ? <button className="small" disabled={busy} onClick={() => act(() => api.wristsimSet(aid, wid, false))}><Square size={11} className="me-1 inline align-[-1px] fill-bad text-bad" />{t('Stop simulation')}</button>
            : <span className="flex items-center gap-1">
                <select value={scenario} onChange={(e) => setScenario(e.target.value as SimScenario)} aria-label={t('Simulation')}>
                  {SIM_SCENARIOS.map((k) => <option key={k} value={k}>{t(SIM_LABEL[k])}</option>)}</select>
                <button className="small" disabled={busy} onClick={() => act(() => api.wristsimSet(aid, wid, true, scenario))}><FlaskConical size={12} className="me-1 align-[-2px]" />{t('Simulate this wristband')}</button>
              </span>}
        </span>
      )}
      {open && canManage && (
        <div className="grid gap-1.5 rounded-lg bg-card2 p-2">
          <span>{t('The wristband (or its phone app or gateway) sends its readings to the site\'s live address with the site key. Readings that carry the wristband ID {d} belong to this worker.', { d: device || wid })}</span>
          {key ? (
            <>
              {[['address', url(key.endpoint)], ['header', `${key.header}: ${key.key}`]].map(([k, v]) => (
                <span key={k} className="flex items-center gap-1.5"><code className="min-w-0 flex-1 truncate rounded bg-card px-1.5 py-0.5" dir="ltr">{v}</code>
                  <button className="small" onClick={() => copy(v, k)} aria-label={t('Copy')}><Copy size={12} /></button>{copied === k && <span className="text-ok">{t('Copied')}</span>}</span>
              ))}
              <span className="text-cap text-bad">{t('The key is shown only now: copy it into the wristband app or gateway.')}</span>
            </>
          ) : realKey ? (
            <span className="flex flex-wrap items-center gap-1.5">{t('The site\'s live connection is on: set the wristband up with the site key.')}
              <button className="small" disabled={busy} onClick={() => act(async () => setKey(await api.liveKey(aid, true, 'normal')))}>{t('New key (old devices stop)')}</button></span>
          ) : (
            <button className="small primary justify-self-start" disabled={busy} onClick={() => act(async () => setKey(await api.liveKey(aid, true, 'normal')))}>{t('Create the site key')}</button>
          )}
        </div>
      )}
      {err && <span className="text-bad" role="alert">{err}</span>}
    </div>
  )
}

/** Instructions & Alerts: simulate the wristbands of the registered workers, one test each, to watch the agents and
 * the risk engine react on the board (test only; the readings are made up in real time). */
export function SimPanel({ aid, onChange }: { aid: string; onChange: () => void }) {
  const { t } = useT()
  const [crew, setCrew] = useState<{ id: string; name: string; device?: string | null }[] | null>(null)
  const [sims, setSims] = useState<Record<string, { scenario: SimScenario }>>({})
  const [pick, setPick] = useState<Record<string, SimScenario>>({})
  const [err, setErr] = useState('')
  const load = useCallback(() => Promise.all([api.crew(aid).then(setCrew), api.wristsim(aid).then((s) => setSims(s.workers))]).catch((e) => setErr((e as Error).message)), [aid])
  useEffect(() => { load() }, [load])
  const act = async (f: () => Promise<unknown>) => { setErr(''); try { await f(); await load(); onChange() } catch (e) { setErr((e as Error).message) } }
  if (!crew) return <p className="muted">{t('Loading…')}</p>
  return (
    <div className="grid gap-2 text-meta">
      <p className="m-0 text-mute">{t('Each test only changes what the wristband sends (heart rate, skin temperature, motion, position, a symptom button or silence). The level always comes from all the agents and the risk engine. Readings arrive every 10 s, during the site\'s working hours.')}</p>
      {!crew.length && <p className="muted">{t('No one registered yet: register workers in Worker Records first.')}</p>}
      {crew.map((m) => {
        const on = sims[m.id]
        return (
          <div key={m.id} className="flex flex-wrap items-center gap-2 rounded-lg border border-solid border-line px-2.5 py-1.5">
            <b className="min-w-[120px] flex-1">{m.name} <span className="font-normal text-mute">· {m.device || m.id}</span></b>
            {on ? <>
              <span className="flex items-center gap-1 font-semibold text-sky"><FlaskConical size={13} />{t(SIM_LABEL[on.scenario])}</span>
              <button className="small" onClick={() => act(() => api.wristsimSet(aid, m.id, false))}><Square size={11} className="me-1 inline align-[-1px] fill-bad text-bad" />{t('Stop')}</button>
            </> : <>
              <select value={pick[m.id] ?? 'normal'} onChange={(e) => setPick({ ...pick, [m.id]: e.target.value as SimScenario })} aria-label={t('Simulation')}>
                {SIM_SCENARIOS.map((k) => <option key={k} value={k}>{t(SIM_LABEL[k])}</option>)}</select>
              <button className="small primary" onClick={() => act(() => api.wristsimSet(aid, m.id, true, pick[m.id] ?? 'normal'))}><FlaskConical size={12} className="me-1 align-[-2px]" />{t('Start')}</button>
            </>}
          </div>
        )
      })}
      {Object.keys(sims).length > 0 && <span className="flex flex-wrap gap-1.5">
        <button className="small" onClick={() => act(() => api.wristsimStop(aid, false))}>{t('Stop all simulations')}</button>
        <button className="small" onClick={() => act(() => api.wristsimStop(aid, true))}>{t('Stop and delete simulated readings')}</button></span>}
      {err && <span className="text-bad" role="alert">{err}</span>}
    </div>
  )
}
