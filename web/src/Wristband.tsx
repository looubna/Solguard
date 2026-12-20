import { useEffect, useState, type ReactNode } from 'react'
import { BatteryMedium, Bell, Brain, CircleCheck, Hand, HeartPulse, MapPin, MessageSquareText, Thermometer, Watch, Wifi } from 'lucide-react'
import type { WorkerRow } from './api'
import { instructionText } from './Assessment'
import { WatchFace } from './WristScreen'
import { WORKER_LANGS, isWorkerLang, t as tr, type WorkerLang } from './i18n'
import { useT } from './lang'
import { hhmm } from './WorkerPages'

const RED = '#ef4444', ORANGE = '#f59e0b', GREEN = '#22c55e', SKY = '#38bdf8'
const tone = (l: number) => (l >= 2 ? RED : l === 1 ? ORANGE : GREEN)

/** The worker's wristband, both ways (after the user's reference "Worker Smartwatch & AI-Cam Data Fusion"):
 * what it sends every minute (heart rate, skin temperature, 3-axis motion, GPS, battery, the "I feel unwell" button,
 * engine/heatsim/analysis_api.py Reading) and the alarm that comes back (Agent 6's one instruction, in the device's
 * language). Health values only in the medical view. */
export function WristbandLink({ rows, medical, card }: { rows: WorkerRow[]; medical: boolean; card: string }) {
  const { t, lang } = useT()
  const [id, setId] = useState<string | null>(null)
  const w = rows.find((r) => r.id === id) ?? rows[0]
  useEffect(() => { if (id && !rows.some((r) => r.id === id)) setId(null) }, [rows, id])
  const dl: WorkerLang = w?.lang && isWorkerLang(w.lang) ? w.lang : lang
  const sentAt = w ? lastChange(w) : null
  const esc = w?.plan?.escalation
  return (
    <section className={`${card} px-3.5 pb-3 pt-2.5`}>
      <header className="mb-2.5 flex flex-wrap items-center gap-2">
        <Watch size={18} className="text-sky" />
        <b className="text-title font-semibold">{t('Worker wristband: data in, alarms out')}</b>
        <span className="flex-1" />
        {rows.length > 0 && (
          <select value={w?.id ?? ''} onChange={(e) => setId(e.target.value)} aria-label={t('Worker')}
            className="h-8 rounded-lg border border-solid border-line bg-card2 px-2 text-body font-semibold text-ink">
            {rows.map((r) => <option key={r.id} value={r.id}>{r.name ?? r.id}</option>)}
          </select>
        )}
      </header>
      {!w ? <p className="m-0 text-body text-mute">{t('No wristband data yet.')}</p> : (
        <div className="grid grid-cols-[210px_minmax(0,1.25fr)_minmax(0,1fr)] gap-4 max-[1100px]:grid-cols-1">
          <div className="grid justify-items-center gap-1.5">
            <WatchFace w={w} dl={dl} width={210} vitals={medical ? undefined : null} />
            <small className="text-center text-cap text-mute">{t('What the wristband shows now ({l})', { l: WORKER_LANGS.find((x) => x.id === dl)?.name ?? dl })}</small>
          </div>

          <div className="min-w-0">
            <Flow title={t('Data in: read every minute')} dir="in" />
            <ul className="m-0 grid list-none grid-cols-2 gap-2 p-0 max-[700px]:grid-cols-1">
              <Sensor icon={<HeartPulse size={18} />} c={RED} name={t('Heart rate (optical sensor)')} use={t('Heat-strain model, body signs')}
                value={medical ? (w.physio?.heart_rate.now != null ? `${Math.round(w.physio.heart_rate.now)} bpm` : '–') : t('Medical staff only')}
                sub={medical && w.physio ? t('Signal quality {p}%', { p: Math.round(w.physio.quality.confidence * 100) }) : undefined} />
              <Sensor icon={<Thermometer size={18} />} c={ORANGE} name={t('Skin temperature')} use={t('Body signs')}
                value={medical ? (w.physio?.skin?.now != null ? `${w.physio.skin.now.toFixed(1)} °C` : '–') : t('Medical staff only')} />
              <Sensor icon={<Axes />} big c={SKY} name={t('Motion (3-axis accelerometer)')} use={t('Effort in watts; high heart rate while still')}
                value={medical && w.physio?.heart_rate.movement ? (w.physio.heart_rate.movement === 'still' ? t('Still') : t('Moving'))
                  : w.exposure ? stateText(w.exposure.state, t) : '–'} />
              <Sensor icon={<MapPin size={18} />} c="#a855f7" name={t('GPS position')} use={t('Heat where the worker stands')}
                value={w.position ? t('Fix at {t}', { t: hhmm(w.position.at) }) : t('No fix')}
                sub={w.exposure?.wbgt != null ? t('WBGT there: {w} °C', { w: w.exposure.wbgt.toFixed(1) }) : undefined} />
              <Sensor icon={<BatteryMedium size={18} />} c={GREEN} name={t('Battery and signal')} use={t('No signal in the heat is an alert')}
                value={`${w.battery != null ? `${Math.round(w.battery)}% · ` : ''}${w.signal === 'lost' ? t('No signal') : t('Connected')}`}
                sub={t('Last reading')+` ${hhmm(w.last)}`} />
              <Sensor icon={<Hand size={18} />} c={RED} name={t('"I feel unwell" button')} use={t('Goes straight to the first aider')}
                value={t('Always on, also in breaks')} />
            </ul>
          </div>

          <div className="min-w-0">
            <Flow title={t('Alarm out: when the instruction changes')} dir="out" />
            <ol className="m-0 grid list-none gap-2 p-0">
              <Step n={1} icon={<Brain size={16} />} c={tone(w.level)} title={t('The engine sets the level')}
                text={tr(lang, `level.${w.level}`)} time={sentAt} />
              <Step n={2} icon={<MessageSquareText size={16} />} c={SKY} title={t('The Instructions agent writes one instruction')}
                text={instructionText(w, lang) ?? (w.plan ? tr(lang, `pl.${w.plan.supervisor[0]?.key ?? 'none'}`, w.plan.supervisor[0]?.params ?? {}) : '–')} />
              <Step n={3} icon={<Wifi size={16} />} c={SKY} title={t('Sent to the wristband in {l}', { l: WORKER_LANGS.find((x) => x.id === dl)?.name ?? dl })}
                text={w.level >= 1 ? t('The worker sees it on the watch shown here') : t('Normal work: no alarm')} />
              <Step n={4} icon={esc?.state === 'handled' ? <CircleCheck size={16} /> : <Bell size={16} />} c={esc?.state === 'escalated' ? RED : esc?.state === 'waiting' ? ORANGE : GREEN}
                title={t('The supervisor confirms')}
                text={!esc || esc.state === 'none' ? t('Nothing to confirm') : esc.state === 'handled' ? t('Done: confirmed')
                  : esc.state === 'waiting' ? t('Waiting for "Done" ({m} min left)', { m: esc.left_min ?? esc.waiting_min ?? 0 })
                  : t('Not confirmed in time: sent to {to}', { to: esc.to.join(', ') })} />
            </ol>
          </div>
        </div>
      )}
    </section>
  )
}

/** When the worker's level last changed (the moment the current message was sent). */
function lastChange(w: WorkerRow): string | null {
  const s = w.series
  for (let i = s.length - 1; i > 0; i--) if (s[i].level !== s[i - 1].level) return hhmm(s[i].t)
  return s.length ? hhmm(s[0].t) : null
}

const stateText = (s: string, t: (x: string) => string) =>
  ({ work: t('Working'), hot_rest: t('Resting in the heat'), recovery: t('Cool rest'), unknown: t('Unknown') } as Record<string, string>)[s] ?? s

function Flow({ title, dir }: { title: string; dir: 'in' | 'out' }) {
  return (
    <div className="mb-2 flex items-center gap-2 text-body font-semibold">
      <span className="h-[2px] w-5 rounded" style={{ background: dir === 'in' ? SKY : ORANGE }} />
      <span className="flex items-center gap-1" style={{ color: dir === 'in' ? SKY : ORANGE }} dir="ltr">{dir === 'in' ? <><Watch size={14} />→ SOLGUARD</> : <>SOLGUARD →<Watch size={14} /></>}</span>
      <span>{title}</span>
    </div>
  )
}

function Sensor({ icon, c, name, use, value, sub, big }: { icon: ReactNode; c: string; name: string; use: string; value: string; sub?: string; big?: boolean }) {
  return (
    <li className="flex min-w-0 items-start gap-2.5 rounded-lg border border-solid border-line bg-card2 px-2.5 py-2">
      <span className={`grid flex-none place-items-center rounded-lg ${big ? 'h-12 w-12' : 'h-9 w-9'}`} style={{ background: `${c}22`, color: c }}>{icon}</span>
      <span className="grid min-w-0 flex-1 gap-0.5 leading-tight">
        <b className="text-meta">{name}</b>
        <span className="text-body font-semibold" style={{ color: c }}>{value}{sub && <small className="ms-1.5 font-normal text-mute">{sub}</small>}</span>
        <small className="text-cap text-mute">{use}</small>
      </span>
    </li>
  )
}

function Step({ n, icon, c, title, text, time }: { n: number; icon: ReactNode; c: string; title: string; text: string; time?: string | null }) {
  return (
    <li className="relative flex gap-2.5">
      <span className="grid h-7 w-7 flex-none place-items-center rounded-full" style={{ background: `${c}26`, color: c }}>{icon}</span>
      <span className="grid min-w-0 flex-1 leading-snug">
        <b className="text-meta">{n}. {title}{time && <span className="ms-2 font-normal text-mute">{time}</span>}</b>
        <small className="line-clamp-2 text-meta text-ink/85">{text}</small>
      </span>
    </li>
  )
}

/** Three axes with their movement ellipses, as the reference's motion-sensor drawings. */
function Axes() {
  return (
    <svg width="40" height="40" viewBox="0 0 40 40" fill="none" stroke="currentColor" strokeWidth="1.3" aria-hidden>
      <ellipse cx="20" cy="21" rx="14" ry="5.5" opacity=".9" />
      <ellipse cx="20" cy="21" rx="5.5" ry="14" opacity=".6" />
      <circle cx="20" cy="21" r="14" opacity=".35" />
      <path d="M20 21V4M20 21h17M20 21l-12 12" />
      <path d="M18 6l2-2 2 2M35 19l2 2-2 2M7 30l1 3 3-1" />
      <text x="23" y="7" fontSize="6" fill="currentColor" stroke="none">z</text>
      <text x="33" y="17" fontSize="6" fill="currentColor" stroke="none">x</text>
      <text x="3" y="35" fontSize="6" fill="currentColor" stroke="none">y</text>
    </svg>
  )
}

