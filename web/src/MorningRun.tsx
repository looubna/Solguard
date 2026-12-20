import { LiveMonitoring } from './LiveMonitoring'
import { useCallback, useEffect, useState } from 'react'
import { api, type StationLogRow, type StationRow, type StationsStatus, type Weather } from './api'
import { useInterval, useLiveFeed } from './hooks'
import { ClockIcon, DropIcon, LogIcon, StationIcon, SunIcon, ThermoIcon, WeatherLine, WindIcon } from './icons'
import { useT, weatherText } from './lang'

type Estimate = Awaited<ReturnType<typeof api.runEstimate>>
const later = (hhmm: string, min: number) => {
  const m = (+hhmm.slice(0, 2) * 60 + +hhmm.slice(3, 5) + min) % 1440
  return `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`
}

/** "Every morning at 05:00 → ready about 05:11" (duration measured on this site, or on the other sites here). */
export function MorningRun({ on, at, site, name, onChange }: {
  on: boolean; at: string; site?: string; name: string; firstRunLonger?: boolean; onChange: (on: boolean, at: string) => void
}) {
  const { t } = useT()
  const [est, setEst] = useState<Estimate | null>(null)
  useEffect(() => { api.runEstimate(site).then(setEst, () => setEst(null)) }, [site])
  const min = est ? Math.max(1, Math.round(est.seconds / 60)) : null
  return (
    <div className="morning">
      <label className="check morning-line">
        <input type="checkbox" checked={on} onChange={(e) => onChange(e.target.checked, at)} />
        <ClockIcon size={16} /> {t('Every morning at')}
        <input type="time" value={at} step={300} required onChange={(e) => e.target.value && onChange(on, e.target.value)} />
        {min != null && <span className="muted small">→ {t('ready about {r} ({m} min)', { r: later(at, min), m: min })}</span>}
      </label>
      {on && <p className="muted small">{t('Today’s maps appear as “{n} · morning forecast”.', { n: name })}</p>}
    </div>
  )
}

/** The site's morning run in Details: saved at once, with the next run. */
export function MorningRunSettings({ id, name, dailyAt, dailyDone }: { id: string; name: string; dailyAt?: string | null; dailyDone?: string }) {
  const { t } = useT()
  const [on, setOn] = useState(!!dailyAt)
  const [at, setAt] = useState(dailyAt ?? '05:00')
  const [saved, setSaved] = useState(false)
  useEffect(() => { setOn(!!dailyAt); setAt(dailyAt ?? '05:00'); setSaved(false) }, [id, dailyAt])
  const save = async (o: boolean, a: string) => {
    setOn(o); setAt(a)
    try { await api.setDaily(id, o ? a : null); setSaved(true) } catch { setSaved(false) }
  }
  const now = new Date()
  const today = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')}`
  const hm = `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}`
  const next = dailyDone === today || hm >= at ? t('tomorrow at {t}', { t: at }) : t('today at {t}', { t: at })
  return (
    <div>
      <MorningRun on={on} at={at} site={id} name={name} onChange={save} />
      {on && <p className="muted small">{t('Next run: {n}', { n: next })}{saved ? ' · ✓' : ''}</p>}
    </div>
  )
}

/** Environmental Heat → Weather: the weather method chosen in Site & Drone, the stations' status and every measurement
 * received (read-only: weather is set up in the Site & Drone hand-off). */
export function StationPanel({ id, source }: { id: string; source?: string }) {
  const { t } = useT()
  const [st, setSt] = useState<StationsStatus | null>(null)
  const [log, setLog] = useState<StationLogRow[]>([])
  const load = useCallback(() => api.stations(id).then(setSt, () => setSt(null)), [id])
  useEffect(() => { setLog([]); api.stationsLog(id, 100).then(setLog, () => setLog([])) }, [id])
  const onLive = useCallback((m: unknown) => {  // a station sent readings: new rows on top of the log, then the summary
    const msg = m as { type?: string; station: string; received: string; via: string; rows: ({ time: string } & Weather)[] }
    if (msg.type === 'readings') {
      setLog((old) => {
        const name = st?.stations.find((r) => r.id === msg.station)?.name ?? msg.station
        const add = [...msg.rows].reverse().map((r) => ({ ...r, station: msg.station, name, received: msg.received, via: msg.via, fresh: true }))
        const seen = new Set(add.map((r) => r.station + r.time))
        return [...add, ...old.filter((r) => !seen.has(r.station + r.time)).map((r) => ({ ...r, fresh: false }))].slice(0, 200)
      })
    }
    load()
  }, [load, st])
  useEffect(() => { load() }, [load])
  const live = useLiveFeed(st?.stations.length ? api.stationsLiveUrl(id) : null, onLive)
  useInterval(load, st?.stations.length ? 60000 : null)
  if (!st) return null
  const fresh = (r: StationRow) => !!r.last && Date.now() - new Date(r.last.time).getTime() < 30 * 60000
  const w = st.warnings[0]
  return (
    <div className="station">
      <div className="grid gap-1 rounded-lg border border-solid border-line bg-card2 px-2.5 py-2 text-meta">
        <b className="text-body">{t('Weather method')}</b>
        <span>{source ? weatherText(source) : t('Weather forecast (automatic)')}</span>
        {st.stations.length > 0
          ? <span className="text-mute">{t('Stations: {s}', { s: st.stations.map((r) => `${r.name} (${r.logger ? (r.logger.format === 'toa5' ? 'LoggerNet' : 'CR1000X') : r.source === 'metar' ? t('Airport') : r.source === 'meteoswiss' ? 'MeteoSwiss' : t('station link')})`).join(', ') })}</span>
          : <span className="text-mute">{t('No station: the forecast is used for every hour.')}</span>}
        <span className="text-cap text-mute">{t('Chosen in Site & Drone (Digital Twin hand-off).')}</span>
      </div>
      <LiveMonitoring id={id} stations={st.stations} onChanged={load} canManage={false} />
      {st.site && (
        <div className="site-now">
          <span className={`pulse ${live ? 'on' : ''}`} title={live ? t('Live') : t('Reconnecting…')} />
          <WeatherLine w={st.site} />
          {st.site.stations > 1 && <span className="muted small">{t('average of {n}', { n: st.site.stations })}</span>}
        </div>
      )}
      {w && <p className="warn small">⚠ {t('{a} reads {d} °C higher than {b}: is it in the sun?', { a: w.warmer, d: w.spreadC, b: w.cooler })}</p>}
      {st.stations.filter((r) => !r.logger).length > 0 && (
        <ul className="stations">{st.stations.filter((r) => !r.logger).map((r) => (
          <li key={r.id} className={fresh(r) ? 'on' : ''}>
            <span className="s-ico" title={fresh(r) ? t('Sending') : t('No recent reading')}><StationIcon size={20} /></span>
            <span className="s-body">
              <b>{r.name}</b>
              {r.last ? <span className="small"><span className="muted">{r.last.time.slice(11, 16)}</span> <WeatherLine w={r.last} /></span>
                : <span className="muted small">{t('waiting for data…')}</span>}
            </span>
          </li>
        ))}</ul>
      )}
      {log.length > 0 ? <StationLog rows={log} /> : <p className="muted small">{t('No measurement received yet.')}</p>}
    </div>
  )
}

const VIA: Record<string, string> = { link: 'link', websocket: 'WebSocket', http: 'HTTP', meteoswiss: 'MeteoSwiss', metar: 'Airport (METAR)', cr1000x: 'CR1000X', loggernet: 'LoggerNet' }

/** Every measurement as it arrives: received, station, measured time, values and how it came in (new rows light up). */
function StationLog({ rows }: { rows: StationLogRow[] }) {
  const { t } = useT()
  const [open, setOpen] = useState(true)
  const globe = rows.some((r) => r.tg != null)
  return (
    <div className="slog">
      <button className="link ih" onClick={() => setOpen(!open)} aria-expanded={open}><LogIcon size={16} /> {t('Measurements log')} <span className="muted small">({rows.length})</span></button>
      {open && (
        <div className="b-scroll">
          <table className="tbl slog-tbl">
            <thead><tr><th>{t('Received')}</th><th>{t('Station')}</th><th>{t('Measured')}</th>
              <th title={t('Air temperature (°C)')}><ThermoIcon size={13} /></th><th title={t('Humidity (%)')}><DropIcon size={13} /></th>
              <th title={t('Sun (W/m²)')}><SunIcon size={13} /></th><th title={t('Wind (m/s)')}><WindIcon size={13} /></th>
              {globe && <th title={t('Black-globe temperature (°C)')}>tg</th>}<th>{t('Via')}</th></tr></thead>
            <tbody>{rows.map((r) => (
              <tr key={r.station + r.time} className={r.fresh ? 'fresh' : ''}>
                <td dir="ltr">{r.received ? r.received.slice(11, 19) : '–'}</td><td>{r.name}</td><td dir="ltr">{r.time.slice(11, 16)}</td>
                <td>{r.ta ?? '–'}</td><td>{r.rh ?? '–'}</td><td>{r.ghi ?? '–'}</td><td>{r.ws ?? '–'}</td>{globe && <td>{r.tg ?? '–'}</td>}
                <td>{r.via ? <span className="tag">{VIA[r.via] ?? r.via}</span> : '–'}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      )}
    </div>
  )
}
