import { useEffect, useState } from 'react'
import { BreakPlans } from './BreakPlans'
import { HeatRulesPanel } from './HeatRules'
import { NIOSH_ROWS } from './AgentPages'
import { Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, type Analysis, type Control, type NowResult } from './api'
import { CAT_BOUNDS, CAT_COLOR, CAT_INK, CAT_LABEL } from './colors'
import { engineText, useT } from './lang'
import { MorningRunSettings, StationPanel } from './MorningRun'
import { ClockIcon, StationIcon } from './icons'
import { SimSettings } from './SimSettings'
import { TwinCheckPanel } from './TwinStatus'

export type Tab = 'alerts' | 'controls' | 'rules' | 'weather' | 'files' | 'sim' | 'check'
/** Digital Twin: is the site model right (check, simulation settings). Environmental Heat: the heat and what to do. */
export const TABS: Record<'twin' | 'heat', Tab[]> = { twin: ['check', 'sim', 'files'], heat: ['alerts', 'controls', 'rules', 'weather', 'files'] }

interface Props {
  analysis: Analysis; tab: Tab; setTab: (t: Tab) => void; onZone: (id: number) => void; onControl: (c: Control) => void; onCool: () => void
  onHour: (time: string) => void; onAddShade: (c: Control) => void; onRemoveShade: (i: number) => void; busy: string | null
  onApplySim: (agent: boolean) => void
  onWiden?: (marginM: number) => void; onStation?: (csv: string) => void
  live?: NowResult | null  // Live on: zones and alerts come from the latest live simulation
  mode: 'twin' | 'heat'; onGoWeather: () => void; onShowOnMap: (lat: number, lon: number) => void; canManage: boolean
}

/** What the "Actions recommended" figure counts: protective actions (monitoring sensors are listed apart). */
export const isAction = (c: Control) => c.kind !== 'sensor'
const toDo = (c: Control) => isAction(c) && !c.added

export function Panel({ analysis, tab, setTab, onZone, onControl, onCool, onHour, onAddShade, onRemoveShade, onApplySim, onWiden, onStation, busy, live, mode, onGoWeather, onShowOnMap, canManage }: Props) {
  const { t } = useT()
  const nActions = analysis.controls.filter(toDo).length
  return (
    <aside className="panel">
      <div className="tabs" role="tablist">
        {TABS[mode].map((k) => (
          <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>
            {k === 'alerts' ? `${t('Alerts')}${analysis.alerts.length ? ` (${analysis.alerts.length})` : ''}` : k === 'controls' ? `${t('Actions')}${nActions ? ` (${nActions})` : ''}` : k === 'rules' ? t('Work rules') : k === 'weather' ? t('Weather') : k === 'sim' ? t('Simulation') : k === 'check' ? t('Twin check') : t('Downloads')}
          </button>
        ))}
      </div>
      {busy && <p className="busy">{busy}</p>}
      {tab === 'alerts' && <Alerts a={analysis} live={live} onZone={onZone} onHour={onHour} />}
      {tab === 'controls' && <Actions a={analysis} busy={!!busy} onControl={onControl} onAddShade={onAddShade} onRemoveShade={onRemoveShade} onCool={onCool} />}
      {tab === 'weather' && <div className="details">
        {analysis.forecastOf ? <p className="muted">{t('This is the morning forecast of another site; it is updated automatically every morning.')}{analysis.updatedAt ? ` ${t('Last update: {t}.', { t: analysis.updatedAt.slice(11, 16) })}` : ''}</p>
          : <><h3 className="ih"><StationIcon size={16} /> {t('Weather stations')}</h3><StationPanel id={analysis.id} source={analysis.weatherSource} /></>}
      </div>}
      {tab === 'rules' && <><BreakPlans aid={analysis.id} canManage={canManage} /><HeatRulesPanel aid={analysis.id} onSaved={() => undefined} /></>}
      {tab === 'files' && <Downloads a={analysis} mode={mode} />}
      {tab === 'sim' && <SimSettings id={analysis.id} busy={!!busy} onApply={onApplySim} onWiden={onWiden} onStation={onStation} onGoWeather={onGoWeather} />}
      {tab === 'check' && <TwinCheckPanel aid={analysis.id} canManage={canManage} onShow={onShowOnMap} />}
    </aside>
  )
}

function Chip({ c }: { c: number }) {
  return <span className="chip" style={{ background: CAT_COLOR[c], color: CAT_INK[c] }}>{CAT_LABEL[c]}</span>
}

function Alerts({ a, live, onZone, onHour }: { a: Analysis; live?: NowResult | null; onZone: (id: number) => void; onHour: (t: string) => void }) {
  const { t } = useT()
  const banner = live && <p className="live-banner"><span className="pulse on" /> {t('Live: real measurements at {t}', { t: live.time.slice(11, 16) })}{live.wbgtMax != null ? ` · WBGT ${live.wbgtMax} °C` : ''}</p>
  if (live && !a.alerts.length) return <div className="calm">{banner}<b>{t('No heat risk right now')}</b><p>{t('The live map is below NIOSH category 1 everywhere on the site.')}</p></div>
  if (!a.alerts.length) {
    return (
      <div className="calm">
        <b>{t('No heat risk on this day')}</b>
        <p>{t('WBGT stays below NIOSH category 1 (25.6 °C) everywhere on the site; peak {v} °C at {t}. Normal work and water breaks.', { v: a.summary.peakWbgt, t: a.summary.peakTime })}</p>
        <DayChart a={a} />
      </div>
    )
  }
  return (
    <>
      {banner}
      <ol className="feed">
        {a.alerts.map((al, k) => (
          <li key={k} style={{ borderColor: CAT_COLOR[al.category] }}>
            <button className="time" onClick={() => onHour(al.time)}>{al.time}</button>
            <div>
              <Chip c={al.category} /> <span className="zones">{al.zones.map((z, i) => <button key={z} className="link" onClick={() => onZone(al.zoneIds[i])}>{engineText(z)}</button>)}</span>
            </div>
          </li>
        ))}
      </ol>
      <h3>{t('Zones')}</h3>
      <ZonesTable zones={a.zones} onZone={onZone} />
      {!live && <DayChart a={a} />}
    </>
  )
}

/** The heat zones with NIOSH's recommendation for each kind of work at the zone's heat category (Kim & Ham 2023,
 * Table 1, from NIOSH 2016): work/rest minutes each hour and water. Cells that need breaks carry the category colour. */
function ZonesTable({ zones, onZone }: { zones: Analysis['zones']; onZone: (id: number) => void }) {
  const { t } = useT()
  const work: [string, number][] = [[t('Easy work'), 250], [t('Moderate work'), 425], [t('Hard work'), 600]]
  return (
    <div className="grid gap-1.5">
      <div className="overflow-hidden rounded-lg border border-solid border-line">
        <table className="w-full border-collapse text-meta">
          <thead><tr className="bg-card2">
            <th className="px-2 py-1.5 text-start font-semibold">{t('Zone')}</th>
            {work.map(([n, w]) => <th key={w} className="px-1 py-1.5 text-center font-semibold leading-tight">{n}<br /><span className="text-cap font-normal text-mute">{w} W</span></th>)}
          </tr></thead>
          <tbody>{zones.map((z) => {
            const row = z.category ? NIOSH_ROWS[Math.min(z.category, 5) - 1] : null
            return (
              <tr key={z.id} onClick={() => onZone(z.id)} className="cursor-pointer border-0 border-t border-solid border-line hover:bg-card2">
                <td className="px-2 py-2 align-top">
                  <span className="flex flex-wrap items-center gap-1"><b>{engineText(z.label)}</b><Chip c={z.category} /></span>
                  <span className="text-cap text-mute">{t('peak {v} °C at {t}', { v: z.peakWbgt, t: z.peakTime })}<br />{t('{h} h at risk', { h: z.hoursAtRisk })}</span>
                </td>
                {row ? row.slice(1).map((x, n) => {
                  const [wr, q] = x as [string, number]
                  const brk = wr !== 'Unlimited'
                  return <td key={n} className="px-1 py-2 text-center align-top" style={brk ? { background: `${CAT_COLOR[z.category]}33` } : undefined}>
                    <b className={brk ? '' : 'font-normal text-mute'}>{brk ? wr : t('No limit')}</b>
                    <span className="block text-cap text-mute">💧 {Number.isInteger(q) ? q.toFixed(1) : q} qt/h</span></td>
                }) : <td colSpan={3} className="px-2 py-2 text-center text-mute">{t('Normal breaks and water')}</td>}
              </tr>
            )
          })}</tbody>
        </table>
      </div>
      <span className="text-cap text-mute">{t('Work/rest: minutes of work, then rest in a cool place, each hour. 1 qt ≈ 0.95 L. NIOSH 2016.')}</span>
    </div>
  )
}

function DayChart({ a }: { a: Analysis }) {
  const { t } = useT()
  return (
    <figure className="daychart">
      <figcaption>{t('WBGT on the site through the day (hottest, average, coolest spot)')}</figcaption>
      <ResponsiveContainer width="100%" height={150}>
        <LineChart data={a.series} margin={{ left: -22, right: 6, top: 6 }}>
          <XAxis dataKey="time" fontSize={10} interval={2} />
          <YAxis fontSize={10} domain={['auto', 'auto']} unit="°" />
          <Tooltip />
          {CAT_BOUNDS.slice(0, 3).map((b, k) => <ReferenceLine key={b} y={b} stroke={CAT_COLOR[k + 1]} strokeDasharray="3 3" />)}
          <Line dataKey="max" name={t('Hottest')} stroke="#d7301f" dot={false} strokeWidth={2} />
          <Line dataKey="mean" name={t('Average')} stroke="#f28c28" dot={false} strokeWidth={2} />
          <Line dataKey="min" name={t('Coolest')} stroke="#2b83ba" dot={false} strokeWidth={2} />
        </LineChart>
      </ResponsiveContainer>
    </figure>
  )
}


const PIN: Record<Control['kind'], string> = { shade: '▦', rest: 'R', sensor: 'S', schedule: '⏱' }

/** Recommended actions as a log: when to act, what, where, the effect; added sails can be removed; then monitoring. */
function Actions({ a, busy, onControl, onAddShade, onRemoveShade, onCool }: {
  a: Analysis; busy: boolean; onControl: (c: Control) => void; onAddShade: (c: Control) => void; onRemoveShade: (i: number) => void; onCool: () => void
}) {
  const { t } = useT()
  const peak = (c: Control) => a.zones.find((z) => z.id === c.zoneId)?.peakTime
  const when = (c: Control) => c.added ? t('added') : c.kind === 'schedule' ? t('shift') : c.kind === 'sensor' ? t('before work') : (c.effect.match(/at (\d{2}:\d{2})/)?.[1] ?? peak(c) ?? t('today'))
  const row = (c: Control, i: number) => (
    <li key={i} className={`act ${c.kind}${c.added ? ' added' : ''}`}>
      <span className="when">{when(c)}</span>
      <div>
        <b><span className={`ctl-pin ${c.kind} inline`}><span>{PIN[c.kind]}</span></span> {engineText(c.title)}</b>
        <p>{engineText(c.effect)}{c.estimated ? ` ${t('(estimate; adding it re-runs SOLWEIG with it)')}` : ''}</p>
        <div className="row">
          {c.where && <button className="link" onClick={() => onControl(c)}>{t('Show on map')}</button>}
          {c.kind === 'shade' && !c.added && <button className="primary small" disabled={busy} onClick={() => onAddShade(c)}>{t('Add shade and re-run')}</button>}
          {c.added && <><button className="small" disabled>{t('Added')}</button>
            <button className="small" disabled={busy} onClick={() => onRemoveShade(c.shadeIndex!)}>{t('Remove')}</button></>}
        </div>
      </div>
    </li>
  )
  const actions = a.controls.filter(isAction), monitoring = a.controls.filter((c) => !isAction(c))
  const todo = actions.filter((c) => !c.added).length
  return (
    <div className="controls">
      <h3>{t('Recommended actions')}{todo ? ` (${todo})` : ''}</h3>
      {actions.length ? <ul className="feed acts">{actions.map(row)}</ul> : <p className="calm">{t('No protective action needed on this day.')}</p>}
      {!!a.coolAreas?.length && (
        <>
          <h3>{t('Cool areas')} ({a.coolAreas.length})</h3>
          <div className="cool-sum">
            <i className="cool-swatch" />
            <p>{t('{m} m² of ground in the shade through the hot hours ({h}), for rest and cooling.', { m: a.coolAreas.reduce((s, c) => s + c.areaM2, 0).toLocaleString(), h: a.coolHours?.length ? `${String(+a.coolHours[0].slice(0, 2) - 1).padStart(2, '0')}:00–${a.coolHours[a.coolHours.length - 1]}` : ''  /* hourly values cover the hour before */ })}
              {a.coolAreas[0].coolerC ? ` ${t('About {d} °C WBGT cooler than in the sun.', { d: a.coolAreas[0].coolerC.toFixed(1) })}` : ''}</p>
            <button className="link" onClick={onCool}>{t('Show on map')}</button>
          </div>
        </>
      )}
      {monitoring.length > 0 && <><h3>{t('Monitoring')}</h3><ul className="feed acts">{monitoring.map(row)}</ul></>}
    </div>
  )
}

const TWIN_GROUPS = ['Drone model (WebODM)', 'Site model']

/** Downloads: the twin's files (Digital Twin) or the heat results and the morning run (Environmental Heat). */
function Downloads({ a, mode }: { a: Analysis; mode: 'twin' | 'heat' }) {
  const { t } = useT()
  const [files, setFiles] = useState<Awaited<ReturnType<typeof api.files>> | null>(null)
  useEffect(() => { setFiles(null); api.files(a.id).then(setFiles, () => setFiles([])) }, [a.id])
  const mb = (n: number | null) => (n == null ? '' : n < 1e6 ? `${Math.max(1, Math.round(n / 1e3))} kB` : `${(n / 1e6).toFixed(n < 1e8 ? 1 : 0)} MB`)
  const mine = files?.filter((f) => TWIN_GROUPS.includes(f.group) === (mode === 'twin'))
  return (
    <div className="details">
      {!mine ? <p className="muted">{t('Loading…')}</p> : !mine.length ? <p className="muted">{t('Nothing to download yet.')}</p>
        : [...new Set(mine.map((f) => f.group))].map((g) => (
          <div key={g} className="downloads">
            <h3>{t(g)}</h3>
            <ul>{mine.filter((f) => f.group === g).map((f) => (
              <li key={f.key}><a href={api.fileUrl(a.id, f.key)} download>{t(f.label)}</a> <span className="muted">{mb(f.size)}</span></li>
            ))}</ul>
          </div>
        ))}
      {mode === 'heat' && <>
        <h3 className="ih"><ClockIcon size={16} /> {t('Morning run')}</h3>
        {a.forecastOf ? <p className="muted">{t('Updated automatically every morning.')}</p>
          : <MorningRunSettings id={a.id} name={a.name} dailyAt={a.dailyAt} dailyDone={a.dailyDone} />}
      </>}
    </div>
  )
}
