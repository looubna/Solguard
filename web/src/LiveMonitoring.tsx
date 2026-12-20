import { useCallback, useEffect, useState } from 'react'
import { Activity, BatteryMedium, CircleAlert, Droplets, Gauge, PlugZap, RefreshCw, ScrollText, Sun, Thermometer, Wind } from 'lucide-react'
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, type LoggerIn, type LoggerMap, type LoggerTest, type StationRow } from './api'
import { useInterval } from './hooks'
import { useT } from './lang'
import { GREEN, Info, ORANGE, Pill, RED, SKY, card } from './kit'
import { StationIcon } from './icons'

type T = (s: string, p?: Record<string, string | number>) => string
const axis = { fontSize: 11, fill: 'var(--muted)' }
const tip = { background: 'var(--card)', border: '1px solid var(--line)', fontSize: 12 }
const STATE_C: Record<string, string> = { live: GREEN, stale: ORANGE, offline: RED, waiting: '#64748b', paused: '#64748b' }
const EVERY = [15, 30, 60, 120, 300, 600, 900]

function kindText(k: string | undefined, t: T) {
  return { average: t('average'), sample: t('sample'), maximum: t('maximum'), minimum: t('minimum') }[k ?? ''] ?? k ?? ''
}
const ago = (iso: string | null | undefined, t: T) => {
  if (!iso) return t('never')
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000)
  return s < 90 ? t('{n} s ago', { n: Math.round(s) }) : s < 5400 ? t('{n} min ago', { n: Math.round(s / 60) }) : t('{n} h ago', { n: Math.round(s / 3600) })
}

/** Live Environmental Monitoring (Weather tab): each data logger of the site with its connection, the latest
 * measurements (what each is: average, sample, maximum), the last 24 h, and what reaches the heat model. */
export function LiveMonitoring({ id, stations, onChanged, canManage }: { id: string; stations: StationRow[]; onChanged: () => void; canManage: boolean }) {
  const { t } = useT()
  const loggers = stations.filter((s) => s.logger)
  const [adding, setAdding] = useState(false)
  return (
    <section className="grid gap-2.5" aria-label={t('Live Environmental Monitoring')}>
      <div className="flex items-center gap-2">
        <Activity size={16} className="text-accent" />
        <h3 className="m-0 flex-1 text-title font-semibold">{t('Live Environmental Monitoring')}</h3>
        {canManage && !adding && <button className="small" onClick={() => setAdding(true)}><PlugZap size={13} className="me-1 inline align-[-2px]" />{t('Connect a data logger')}</button>}
      </div>
      {adding && <ConnectLogger id={id} onDone={() => { setAdding(false); onChanged() }} onCancel={() => setAdding(false)} />}
      {loggers.length === 0 && !adding && (
        <p className="m-0 rounded-lg border border-dashed border-line px-3 py-2.5 text-meta text-mute">
          {t('No data logger connected. Nothing is shown here until real measurements arrive.')}</p>
      )}
      {loggers.map((s) => <LoggerCard key={s.id} id={id} s={s} onChanged={onChanged} canManage={canManage} />)}
    </section>
  )
}

function LoggerCard({ id, s, onChanged, canManage }: { id: string; s: StationRow; onChanged: () => void; canManage: boolean }) {
  const { t } = useT()
  const lg = s.logger!
  const [series, setSeries] = useState<{ time: string; [k: string]: number | string | null }[]>([])
  const [events, setEvents] = useState<{ time: string; level: string; text: string }[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState('')
  const loadSeries = useCallback(() => api.stationSeries(id, s.id, 24).then((r) => setSeries(r.rows), () => setSeries([])), [id, s.id])
  useEffect(() => { loadSeries() }, [loadSeries, s.last?.time])
  useInterval(onChanged, Math.max(15, Math.min(lg.everyS ?? 60, 120)) * 1000)   // the card follows the pulls
  const state = lg.state
  const last = s.last
  const x = last?.extra ?? {}
  const m = lg.map ?? {}
  const stale = state !== 'live'
  const card_ = (icon: React.ReactNode, label: string, v: number | null | undefined, unit: string, mm?: LoggerMap[string], alt?: { v: number | null | undefined; kind: string }) => {
    const val = v ?? alt?.v
    const kind = v != null ? mm?.kind : alt?.kind
    return (
      <div className={`${card} grid gap-0.5 px-3 py-2 ${stale ? 'opacity-60' : ''}`} title={mm ? `${mm.field} (${mm.units})` : ''}>
        <span className="flex items-center gap-1.5 text-meta text-mute">{icon}{label}</span>
        <b className="text-[20px] leading-tight" dir="ltr">{val != null ? `${val} ${unit}` : '–'}</b>
        <span className="text-cap text-mute">{val == null ? t('not measured') : kind ? kindText(kind, t) : ''}
          {mm && !mm.forHeat && val != null && ['ta', 'rh', 'ws', 'ghi'].some((k) => m[k] === mm) && <span className="text-warn"> · {t('not used for heat')}</span>}</span>
      </div>
    )
  }
  const heat = (k: string) => m[k] ? (m[k].forHeat || lg.allowMax?.[k] ? (m[k].forHeat ? 'measured' : 'max') : 'notUsed') : 'missing'
  const inputs: [string, string][] = [[t('Air temperature'), heat('ta')], [t('Humidity'), heat('rh')], [t('Wind'), heat('ws')], [t('Solar radiation'), heat('ghi')]]
  const inText = (h: string) => ({ measured: t('measured by this station'), max: t('this station’s maximum (allowed by a supervisor)'),
    notUsed: t('recorded as maximum only: the forecast is used'), missing: t('not measured: the forecast is used') }[h] ?? h)
  return (
    <div className={`${card} grid gap-2.5 p-3`}>
      <div className="flex flex-wrap items-center gap-2">
        <StationIcon size={18} />
        <b className="text-body">{s.name}</b>
        <Pill c={STATE_C[state] ?? '#64748b'}>{{ live: t('Live'), stale: t('Stale data'), offline: t('Offline'), waiting: t('Waiting for data'), paused: t('Paused') }[state] ?? state}</Pill>
        <span className="text-meta text-mute">{lg.model ?? 'CR1000X'}{lg.table ? ` · ${lg.table}` : ''}{lg.format === 'toa5' ? ` · ${t('via LoggerNet')}` : ''}</span>
        <span className="flex-1" />
        {canManage && lg.format !== 'toa5' && (
          <>
            <label className="flex items-center gap-1 text-meta text-mute">{t('Refresh')}
              <select className="small" value={lg.everyS ?? 60} onChange={async (e) => { await api.editLogger(id, s.id, { everyS: +e.target.value }); onChanged() }}>
                {EVERY.map((v) => <option key={v} value={v}>{v < 60 ? `${v} s` : `${v / 60} min`}</option>)}
              </select></label>
            <button className="small" disabled={busy} onClick={async () => {
              setBusy(true); setMsg('')
              const r = await api.pullLogger(id, s.id).catch((e: Error) => ({ error: e.message }))
              setMsg('error' in r && r.error ? r.error : t('{n} new readings', { n: (r as { stored?: number }).stored ?? 0 }))
              setBusy(false); onChanged()
            }}><RefreshCw size={13} className={`me-1 inline align-[-2px] ${busy ? 'animate-spin' : ''}`} />{t('Check now')}</button>
          </>
        )}
        <button className="small" onClick={async () => setEvents(events ? null : await api.stationEvents(id, s.id))}><ScrollText size={13} className="me-1 inline align-[-2px]" />{t('Logs')}</button>
      </div>
      <p className="m-0 flex flex-wrap gap-x-4 gap-y-0.5 text-meta">
        <span><span className="text-mute">{t('Last measurement')}</span> <b dir="ltr">{last ? last.time.replace('T', ' ').slice(0, 19) : '–'}</b> {last && <span className="text-mute">({ago(last.time, t)})</span>}</span>
        <span><span className="text-mute">{t('Last successful sync')}</span> <b>{ago(lg.lastOk, t)}</b></span>
        {lg.intervalS && <span><span className="text-mute">{t('Recorded every')}</span> <b>{lg.intervalS < 60 ? `${lg.intervalS} s` : `${Math.round(lg.intervalS / 60)} min`}</b></span>}
      </p>
      {state === 'offline' && <p className="m-0 flex items-start gap-2 rounded-lg border border-solid border-bad/40 bg-bad/10 px-2.5 py-2 text-meta"><CircleAlert size={15} className="mt-px flex-none text-bad" />
        {t('No contact with the station for {a}. Values below are the last received, not current. The logger keeps recording: missed readings are fetched when the link is back. Meanwhile the heat maps use the forecast.', { a: ago(lg.lastOk ?? last?.time, t) })}
        {lg.lastError && <span className="text-mute"> {lg.lastError}</span>}</p>}
      {state === 'stale' && <p className="m-0 flex items-start gap-2 rounded-lg border border-solid border-warn/40 bg-warn/10 px-2.5 py-2 text-meta"><CircleAlert size={15} className="mt-px flex-none text-warn" />
        {t('The station answers, but its newest record is {a}: check the sensors and the logger program. These values are not used as current.', { a: ago(last?.time, t) })}</p>}
      {lg.clockProblem && <p className="m-0 flex items-start gap-2 rounded-lg border border-solid border-bad/40 bg-bad/10 px-2.5 py-2 text-meta"><CircleAlert size={15} className="mt-px flex-none text-bad" />{lg.clockProblem}</p>}
      {state === 'waiting' && !lg.clockProblem && <p className="m-0 text-meta text-mute">{lg.lastOk ? t('Connected; no usable measurement yet.') : t('Waiting for the first contact with the logger.')}</p>}
      {msg && <p className="m-0 text-meta text-mute">{msg}</p>}
      <div className="grid grid-cols-[repeat(auto-fill,minmax(140px,1fr))] gap-2">
        {card_(<Thermometer size={13} />, t('Air temperature'), last?.ta, '°C', m.ta, { v: x.ta_max, kind: 'maximum' })}
        {card_(<Droplets size={13} />, t('Humidity'), last?.rh, '%', m.rh, { v: x.rh_max, kind: 'maximum' })}
        {card_(<Wind size={13} />, t('Wind speed'), last?.ws, 'm/s', m.ws, { v: x.ws_max, kind: 'maximum' })}
        {card_(<Sun size={13} />, t('Global solar (GHI)'), last?.ghi, 'W/m²', m.ghi, { v: x.ghi_max, kind: 'maximum' })}
        {(m.dni || x.dni != null) && card_(<Sun size={13} />, t('Direct normal (DNI)'), x.dni, 'W/m²', m.dni)}
        {(m.dif || x.dif != null) && card_(<Sun size={13} />, t('Diffuse (DIF)'), x.dif, 'W/m²', m.dif)}
        {(m.batt || x.batt != null) && card_(<BatteryMedium size={13} />, t('Battery'), x.batt, 'V', m.batt)}
      </div>
      {series.length > 1 && <History rows={series} t={t} />}
      <div className="grid gap-1 rounded-lg bg-card2 px-2.5 py-2 text-meta">
        <b className="flex items-center gap-1.5"><Gauge size={13} />{t('What the heat model gets (WBGT)')}
          <Info>{t('WBGT = 0.7 natural wet bulb + 0.2 globe + 0.1 air temperature (ISO 7243). Wet bulb from air temperature and humidity (Stull 2011); globe temperature from the simulated radiant temperature and the wind at 1.1 m (ISO 7726), as in Kim & Ham (2024). Without a black-globe sensor the globe temperature is calculated, not measured.')}</Info></b>
        {inputs.map(([k, v]) => <span key={k}><span className="text-mute">{k}:</span> <span className={v === 'measured' ? 'text-good' : v === 'max' ? 'text-warn' : ''}>{inText(v)}</span></span>)}
        <span><span className="text-mute">{t('Direct / diffuse split')}:</span> {m.dif && m.dni ? t('measured (SPN1): replaces the model’s split of the solar radiation') : t('estimated by the model from the solar radiation')}</span>
        <span><span className="text-mute">{t('Globe temperature')}:</span> {m.tg ? t('measured by a black-globe sensor (used to check the model)') : t('calculated from the simulated radiant temperature (no black-globe sensor)')}</span>
        {canManage && (['ta', 'rh'] as const).some((k) => m[k] && !m[k].forHeat) && (
          <label className="flex items-start gap-1.5"><input type="checkbox" className="mt-0.5" checked={!!(lg.allowMax?.ta && lg.allowMax?.rh)}
            onChange={async (e) => { await api.editLogger(id, s.id, { allowMax: { ta: e.target.checked, rh: e.target.checked } }); onChanged() }} />
            <span>{t('Use the recorded maxima of air temperature and humidity for heat anyway (reads slightly high). Better: add averages (AirTC_Avg, RH) to the logger program.')}</span></label>
        )}
        {(lg.mapNotes ?? []).map((n) => <span key={n} className="text-warn">⚠ {n}</span>)}
      </div>
      {events && (
        <div className="max-h-[220px] overflow-auto rounded-lg border border-solid border-line bg-card2 px-2.5 py-2" dir="ltr">
          {events.length === 0 ? <span className="text-meta text-mute">{t('No log lines yet.')}</span>
            : events.map((e, i) => <div key={i} className={`font-mono text-cap ${e.level === 'error' ? 'text-bad' : e.level === 'warn' ? 'text-warn' : ''}`}>{e.time.replace('T', ' ')} {e.text}</div>)}
        </div>
      )}
    </div>
  )
}

function History({ rows, t }: { rows: { time: string; [k: string]: number | string | null }[]; t: T }) {
  const [v, setV] = useState<'ta' | 'rh' | 'ws' | 'ghi'>('ghi')
  const keyOf = (k: string) => rows.some((r) => r[k] != null) ? k : `${k}_max`
  const k = keyOf(v)
  const data = rows.map((r) => ({ t: String(r.time).slice(11, 16), y: r[k] as number | null, dni: r.dni as number | null, dif: r.dif as number | null }))
  return (
    <div className="grid gap-1">
      <div className="seg !m-0 justify-self-start" role="tablist" aria-label={t('Last 24 hours')}>
        {(['ta', 'rh', 'ws', 'ghi'] as const).map((x) => <button key={x} role="tab" aria-selected={v === x} className={v === x ? 'on' : ''} onClick={() => setV(x)}>
          {{ ta: t('Air temperature'), rh: t('Humidity'), ws: t('Wind'), ghi: t('Solar radiation') }[x]}</button>)}
      </div>
      <ResponsiveContainer width="100%" height={170}>
        <LineChart data={data} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
          <XAxis dataKey="t" tick={axis} interval="preserveStartEnd" axisLine={false} tickLine={false} minTickGap={30} />
          <YAxis tick={axis} axisLine={false} tickLine={false} domain={['auto', 'auto']} />
          <Tooltip contentStyle={tip} />
          <Line type="monotone" dataKey="y" name={k.endsWith('_max') ? `${t('maximum')}` : t('measured')} stroke={SKY} strokeWidth={2} dot={false} isAnimationActive={false} connectNulls={false} />
          {v === 'ghi' && data.some((d) => d.dni != null) && <Line type="monotone" dataKey="dni" name="DNI" stroke={ORANGE} strokeWidth={1.5} dot={false} isAnimationActive={false} />}
          {v === 'ghi' && data.some((d) => d.dif != null) && <Line type="monotone" dataKey="dif" name="DIF" stroke={GREEN} strokeWidth={1.5} dot={false} isAnimationActive={false} />}
        </LineChart>
      </ResponsiveContainer>
      <small className="text-mute">{t('Gaps are times without a measurement (no line is drawn through them).')}</small>
    </div>
  )
}

/** Connect a Campbell Scientific logger: its web address and a read-only login, tried before saving; or LoggerNet. */
export function ConnectLogger({ id, onDone, onCancel, onChosen }: { id?: string; onDone: () => void; onCancel: () => void
  onChosen?: (c: { kind: 'web'; logger: LoggerIn; test: LoggerTest } | { kind: 'loggernet'; name: string }) => void   // before the build: keep the choice
}) {
  const { t } = useT()
  const [how, setHow] = useState<'web' | 'loggernet'>('web')
  const [f, setF] = useState({ name: 'CR1000X', url: 'http://', username: '', password: '', table: '', everyS: 60 })
  const [test, setTest] = useState<LoggerTest | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [link, setLink] = useState<{ url: string | null; link: string } | null>(null)
  const body = () => ({ ...f, table: f.table || undefined, username: f.username || undefined, password: f.password || undefined, url: f.url.replace(/\/+$/, '') })
  const run = async (fn: () => Promise<unknown>) => { setBusy(true); setErr(''); try { await fn() } catch (e) { setErr((e as Error).message) } setBusy(false) }
  return (
    <div className={`${card} grid gap-2.5 p-3 text-body`}>
      <div className="seg !m-0 justify-self-start" role="tablist">
        <button role="tab" aria-selected={how === 'web'} className={how === 'web' ? 'on' : ''} onClick={() => setHow('web')}>{t('Logger web server (direct)')}</button>
        <button role="tab" aria-selected={how === 'loggernet'} className={how === 'loggernet' ? 'on' : ''} onClick={() => setHow('loggernet')}>{t('Through LoggerNet')}</button>
      </div>
      {how === 'web' ? (
        <>
          <p className="m-0 text-meta text-mute">{t('SolGuard reads the logger’s tables through its web server, read-only, and fetches anything missed after an outage. The 4G modem must forward the logger’s web port. Use a read-only web account; the password stays on the server.')}</p>
          <div className="grid grid-cols-2 gap-2 max-[520px]:grid-cols-1">
            <label className="grid gap-0.5 text-meta text-mute">{t('Name')}<input value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></label>
            <label className="grid gap-0.5 text-meta text-mute">{t('Web address')}<input dir="ltr" value={f.url} onChange={(e) => setF({ ...f, url: e.target.value })} placeholder="http://203.0.113.10:80" /></label>
            <label className="grid gap-0.5 text-meta text-mute">{t('User (read-only)')}<input dir="ltr" autoComplete="off" value={f.username} onChange={(e) => setF({ ...f, username: e.target.value })} /></label>
            <label className="grid gap-0.5 text-meta text-mute">{t('Password')}<input dir="ltr" type="password" autoComplete="new-password" value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} /></label>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <button disabled={busy || !/^https?:\/\/\S+/.test(f.url)} onClick={() => run(async () => setTest(await (id ? api.testLogger(id, body()) : api.probeLogger(body()))))}>{busy ? t('Checking…') : t('Test the connection')}</button>
            <button className="link" onClick={onCancel}>{t('Cancel')}</button>
          </div>
          {test && (
            <div className="grid gap-1.5 rounded-lg bg-card2 px-2.5 py-2 text-meta">
              <b className="text-good">✓ {t('Connected: {m}, OS {o}, program {p}', { m: test.model ?? 'logger', o: test.os ?? '?', p: test.program ?? '?' })}</b>
              <label className="flex items-center gap-1.5">{t('Table')}
                <select value={f.table || test.table} onChange={(e) => run(async () => { const tb = e.target.value; setF({ ...f, table: tb }); setTest(await (id ? api.testLogger(id, { ...body(), table: tb }) : api.probeLogger({ ...body(), table: tb }))) })}>
                  {test.tables.map((x) => <option key={x}>{x}</option>)}
                </select>
                {test.intervalS && <span className="text-mute">{t('recorded every {s} s', { s: test.intervalS })}</span>}</label>
              <table className="tbl"><thead><tr><th>{t('Measurement')}</th><th>{t('Logger field')}</th><th>{t('Units')}</th><th>{t('Kind')}</th><th>{t('Used for heat')}</th></tr></thead>
                <tbody>{Object.entries(test.map).map(([k, v]) => <tr key={k}><td>{k}</td><td dir="ltr">{v.field}</td><td dir="ltr">{v.units}</td><td>{kindText(v.kind, t)}</td>
                  <td>{['batt'].includes(k) ? '–' : v.forHeat ? t('yes') : <span className="text-warn">{t('no (maximum only)')}</span>}</td></tr>)}</tbody></table>
              {test.notes.map((n) => <span key={n} className="text-warn">⚠ {n}</span>)}
              <label className="flex items-center gap-1.5">{t('Refresh')}
                <select value={f.everyS} onChange={(e) => setF({ ...f, everyS: +e.target.value })}>{EVERY.map((v) => <option key={v} value={v}>{v < 60 ? `${v} s` : `${v / 60} min`}</option>)}</select></label>
              <button className="primary justify-self-start" disabled={busy} onClick={() => run(async () => { const q = { ...body(), table: f.table || test.table }; if (onChosen || !id) onChosen?.({ kind: 'web', logger: q, test }); else await api.addLogger(id, q); onDone() })}>{onChosen ? t('Use this station') : t('Connect this logger')}</button>
            </div>
          )}
        </>
      ) : (
        <>
          <p className="m-0 text-meta text-mute">{t('For a logger SolGuard cannot reach directly: LoggerNet keeps collecting, and a small program on the LoggerNet computer sends each new line of the data file (TOA5) to SolGuard, catching up after outages.')}</p>
          {!link ? (
            <div className="flex flex-wrap gap-1.5">
              <input value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} aria-label={t('Name')} />
              {id ? <button disabled={busy || !f.name.trim()} onClick={() => run(async () => { const a = await api.addStation(id, f.name.trim()); setLink({ url: a.url ?? null, link: a.link }) })}>{t('Create the upload address')}</button>
                : <button disabled={!f.name.trim()} onClick={() => { onChosen?.({ kind: 'loggernet', name: f.name.trim() }); onDone() }}>{t('Use LoggerNet (address shown after the build)')}</button>}
              <button className="link" onClick={onCancel}>{t('Cancel')}</button>
            </div>
          ) : (
            <div className="grid gap-1.5 text-meta">
              <span>{t('On the LoggerNet computer (Python 3), run:')}</span>
              <code className="block overflow-x-auto whitespace-pre rounded bg-card2 px-2 py-1.5" dir="ltr">{`python toa5_push.py "C:\\Campbellsci\\LoggerNet\\<station>_<table>.dat" ${link.url ?? '<public address>' + link.link}`}</code>
              {!link.url && <span className="text-warn">⚠ {t('Open the public station link first (tools/station_link.sh): the upload address must be reachable from the LoggerNet computer.')}</span>}
              <span className="text-mute">{t('The address is shown once. The program is in tools/stations/toa5_push.py.')}</span>
              <button className="primary justify-self-start" onClick={onDone}>{t('Done')}</button>
            </div>
          )}
        </>
      )}
      {err && <p className="error m-0">{err}</p>}
    </div>
  )
}
