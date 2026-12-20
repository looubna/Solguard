import { useEffect, useState } from 'react'
import { api, type Schedule, type WorkerRow } from './api'
import { tw, isWorkerLang, type WorkerLang } from './i18n'
import { useT } from './lang'

const KIND_COLOR = { rest: '#38bdf8', lunch: '#f59e0b', ban: '#a855f7' }
const toMin = (hm: string) => +hm.slice(0, 2) * 60 + +hm.slice(3, 5)

/** "Working until 10:45" / "On a break until 11:00": what the worker's plan says now. */
export function scheduleText(t: ReturnType<typeof useT>['t'], s?: Schedule | null): string | null {
  if (!s) return null
  if (s.state === 'rest') return t('On a break until {t}', { t: s.until ?? '' })
  if (s.state === 'lunch') return t('Lunch until {t}', { t: s.until ?? '' })
  if (s.state === 'ban') return t('Midday ban until {t}', { t: s.until ?? '' })
  return s.until ? t('Working until {t}', { t: s.until }) : t('Working')
}

/** The worker's breaks today on a time line (rest, lunch, midday ban), what the plan says now, and the messages sent
 * to their wristband when each break started. */
export function BreakTimeline({ aid, w }: { aid: string; w: WorkerRow }) {
  const { t, lang } = useT()
  const s = w.schedule
  const [msgs, setMsgs] = useState<{ at: string; kind: string; key: string; params: Record<string, string | number>; lang?: string | null }[]>([])
  useEffect(() => {
    let on = true
    const load = () => api.workerMessages(aid, w.id).then((x) => on && setMsgs(x.messages), () => undefined)
    load()
    const id = window.setInterval(load, 60000)
    return () => { on = false; window.clearInterval(id) }
  }, [aid, w.id])
  const wl: WorkerLang = isWorkerLang(w.lang) ? (w.lang as WorkerLang) : lang
  const text = (m: typeof msgs[number]) => tw(isWorkerLang(m.lang) ? (m.lang as WorkerLang) : wl, m.key,
    { ...m.params, ...(m.params.placeKey ? { place: tw(wl, String(m.params.placeKey)) } : {}) })
  const bl = s?.blocks ?? []
  const lo = Math.min(7 * 60, ...bl.map((b) => toMin(b.start))), hi = Math.max(19 * 60, ...bl.map((b) => toMin(b.end)))
  const pct = (m: number) => `${((m - lo) / (hi - lo)) * 100}%`
  const now = new Date(), nowM = now.getHours() * 60 + now.getMinutes()
  return (
    <>
      <div className="wp-charthead"><h2>{t('Work/rest plan today')} {s?.zone && <span className="muted small">{s.zone}</span>}</h2>
        {s && <b className="text-meta">{scheduleText(t, s)}</b>}</div>
      {!bl.length ? <p className="muted">{t('No breaks planned yet: a supervisor confirms each zone\'s work/rest plan and lunch (Environmental Heat, Breaks).')}</p> : <>
        <div className="relative h-7 overflow-hidden rounded-md bg-[#86c97a33]" dir="ltr" role="img" aria-label={t('Work/rest plan today')}>
          {bl.map((b, i) => <i key={i} title={`${b.start}–${b.end} · ${t(b.kind === 'rest' ? 'Break' : b.kind === 'lunch' ? 'Lunch' : 'Midday ban')}`} className="absolute inset-y-0"
            style={{ left: pct(toMin(b.start)), width: `calc(${pct(toMin(b.end))} - ${pct(toMin(b.start))})`, background: KIND_COLOR[b.kind] }} />)}
          {nowM >= lo && nowM <= hi && <i className="absolute inset-y-0 w-0.5 bg-ink" style={{ left: pct(nowM) }} title={t('Now')} />}
        </div>
        <div className="flex justify-between text-cap text-mute" dir="ltr"><span>{String(Math.floor(lo / 60)).padStart(2, '0')}:00</span><span>{String(Math.floor(hi / 60)).padStart(2, '0')}:00</span></div>
        <p className="legend"><span><i style={{ background: '#86c97a' }} />{t('Work')}</span><span><i style={{ background: KIND_COLOR.rest }} />{t('Break')}</span>
          <span><i style={{ background: KIND_COLOR.lunch }} />{t('Lunch')}</span><span><i style={{ background: KIND_COLOR.ban }} />{t('Midday ban')}</span></p>
      </>}
      <h3 className="mb-1 mt-2 text-meta">{t('Sent to the wristband today')}</h3>
      {msgs.length ? <ul className="m-0 grid list-none gap-1 p-0 text-meta">{msgs.map((m, i) => <li key={i}><b dir="ltr">{m.at.slice(11, 16)}</b> · {text(m)}</li>)}</ul>
        : <p className="muted small m-0">{t('No break message yet today.')}</p>}
    </>
  )
}
