import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { AnalyticsPage } from './Analytics'
import { Bar as RBar, BarChart, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis, Area, AreaChart } from 'recharts'
import {
  Activity, ArrowRight, BatteryMedium, ChevronDown, Brain, CalendarCheck, MapPinned, PersonStanding, ScanSearch, Cctv, ChartColumn, Clock, Flame, Gauge, HeartPulse, ListChecks, MessageSquareText, ShieldCheck,
  Signal, Thermometer, TriangleAlert, UserRound, Users, Wifi,
  Video,
} from 'lucide-react'
import { useAccount } from './account'
import { LockedChart } from './MedicalLock'
import { api, type AcclimDetail, type Analysis, type ExposureDetail, type WorkerRow, type WorkloadView } from './api'
import { ACTIVITY, CameraPanel, LiveView, WORKLOAD, WorkloadChip } from './Cameras'
import { CAT_COLOR, CAT_INK } from './colors'
import { useCrew, useInterval, useStoredState } from './hooks'
import { t as tr } from './i18n'
import { useT } from './lang'
import { BLUE, Bar, Card, card, Empty, Field, GREEN, Kpi, ORANGE, Pill, RED, SKY, VIOLET, lvColor, type Col, WorkerTable } from './kit'
import { hhmm } from './WorkerPages'
import { BreakStatus, instructionShort, instructionText } from './Assessment'
import { scheduleText } from './BreakTimeline'
import type { Page } from './Sidebar'

const axis = { fontSize: 11, fill: 'var(--muted)' }
const tip = { background: 'var(--card)', border: '1px solid var(--line)', fontSize: 12 }
const hm = (m: number) => (m >= 60 ? `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, '0')}` : `${m} min`)
const STATE_C: Record<string, string> = { work: ORANGE, hot_rest: RED, recovery: GREEN, unknown: '#64748b' }

/** One agent's page: intro, numbers, the workers table with a detail card, and an extra panel. */
function Layout({ intro, kpis, table, detail, extra, extraPosition = 'below', embedded }: { intro: ReactNode; kpis: ReactNode; table: ReactNode; detail: ReactNode; extra?: ReactNode; extraPosition?: 'top' | 'above' | 'below'; embedded?: boolean }) {
  if (embedded) return (   // inside another page: the tables and charts only
    <div className="grid gap-2.5">
      <div className="grid grid-cols-[minmax(0,1.9fr)_minmax(320px,1fr)] items-stretch gap-2.5 max-[1100px]:grid-cols-1">{table}{detail}</div>
      {extra}
    </div>
  )
  return (
    <div className="sg-enter grid min-h-0 flex-1 content-start gap-2.5 overflow-auto bg-bg p-2.5">
      {extraPosition === 'top' && extra}
      {intro}
      <div className="grid grid-cols-[repeat(auto-fit,minmax(200px,1fr))] gap-2.5">{kpis}</div>
      {extraPosition === 'above' && extra}
      <div className="grid grid-cols-[minmax(0,1.9fr)_minmax(320px,1fr)] items-stretch gap-2.5 max-[1100px]:grid-cols-1">{table}{detail}</div>
      {extraPosition === 'below' && extra}
    </div>
  )
}

/** The crew (with health values for medical staff), sorted by level, and the selected worker. */
function useWorkers(a: Analysis, forecast = false) {
  const { can } = useAccount()
  const medical = can('health', a.id)
  const crew = useCrew(a.id, medical, forecast)
  const rows = useMemo(() => [...(crew.data?.workers ?? []).filter((w) => w.signal !== 'off')]
    .sort((x, y) => y.level - x.level || (x.name ?? x.id).localeCompare(y.name ?? y.id)), [crew.data])
  const [sel, setSel] = useState<string | null>(null)
  const w = rows.find((r) => r.id === sel) ?? rows[0]
  return { ...crew, rows, medical, w, sel: w?.id ?? null, setSel, loading: crew.data === undefined }
}

/** The engine's missing-input codes (engine/central/engine.py) in words. */
export function missingText(code: string, t: (s: string) => string) {
  return ({ wristband: t('no wristband'), wristband_signal: t('wristband signal lost'), position: t('no position'),
    camera_workload: t('no camera reading of the effort'), acclimatization_history: t('no heat history') } as Record<string, string>)[code] ?? code
}

/** What a supervisor may see about one worker (no body values): the instruction now, why, the heat where they are and the
 * wristband. Fills the detail card of the body pages instead of a "medical staff only" note. */
function CrewCard({ w, showPrivacyNote = true }: { w: WorkerRow; showPrivacyNote?: boolean }) {
  const { t, lang } = useT()
  const say = instructionText(w, lang)
  // the instruction comes from the risk engine, so its reasons are shown (not one agent's own reason)
  const fmt = (params: Record<string, unknown>) => Object.fromEntries(Object.entries(params).map(([k, v]) => [k, Array.isArray(v) ? v.join(', ') : v as string | number]))
  const factors = (w.assessment?.factors ?? []).filter((f) => f.severity >= 1).sort((x, y) => y.severity - x.severity)
  const why = factors.length ? factors.map((f) => tr(lang, `f.${f.code}`, fmt(f.params))).join('; ')
    : (w.reasonKeys ?? []).map((k) => tr(lang, `r.${k}`)).join(', ')
  const lim = w.assessment?.limit, wr = w.assessment?.workRest
  return (
    <div className="grid gap-2">
      <div className="rounded-lg p-2.5" style={{ background: `${lvColor(w.level)}1a`, border: `1px solid ${lvColor(w.level)}55` }}>
        <span className="text-cap font-semibold uppercase tracking-[.06em] text-mute">{t('Instruction now')}</span>
        <p className="m-0 mt-0.5 text-body font-semibold leading-snug" dir="auto">{say ?? tr(lang, `level.${w.level}`)}</p>
        <BreakStatus w={w} className="mt-1.5" />
      </div>
      {why && <Field label={t('Why this instruction')}>{why}</Field>}
      <Field label={t('WBGT here')}>{w.exposure?.wbgt != null ? `${w.exposure.wbgt.toFixed(1)} °C` : '–'}</Field>
      {lim?.wbgt != null && <Field label={t('Heat limit for this worker')}>{`${lim.wbgt.toFixed(1)} °C`}</Field>}
      {wr ? <Field label={t('Worked this hour')}>{t('{w} of {a} min allowed', { w: wr.workedMin, a: wr.workMin })}</Field>
        : <Field label={t('Minutes in heat today')}>{w.exposure ? hm(w.exposure.minutesHot) : '–'}</Field>}
      <Field label={t('Wristband')}>{w.signal === 'lost' ? t('No signal') : t('Connected')}{w.battery != null ? ` · ${Math.round(w.battery)}%` : ''}</Field>
      {showPrivacyNote && <p className="m-0 flex items-center gap-1.5 text-meta text-mute"><ShieldCheck size={14} />{t('Body values are shown to medical staff only.')}</p>}
    </div>
  )
}

const MedOnly = () => { const { t } = useT(); return <span className="text-mute">{t('Medical staff only')}</span> }

// ---------------------------------------------------------------- Agent 1: Workload & Activity
export function WorkloadPage({ a }: { a: Analysis }) {
  const { t, lang } = useT()
  const { rows, w, sel, setSel, loading, reload } = useWorkers(a)
  const { can } = useAccount()
  const [wl, setWl] = useState<WorkloadView | null>(null)
  const [manage, setManage] = useState(false)
  const [watch, setWatch] = useState<{ camera: string; track: string; who: string } | null>(null)   // a worker's camera, live
  const load = () => { api.workload(a.id).then(setWl, () => setWl(null)) }
  useEffect(load, [a.id])  // eslint-disable-line react-hooks/exhaustive-deps
  useInterval(load, 60000)
  const watts = (r: WorkerRow) => r.assessment?.limit.metabolic_w
  const working = rows.filter((r) => watts(r) != null)
  const heavy = working.reduce<WorkerRow | null>((b, r) => (!b || watts(r)! > watts(b)! ? r : b), null)
  const cams = wl?.cameras ?? []
  const cols: Col<WorkerRow>[] = [
    { key: 'act', label: t('Activity'), cell: (r) => {
      const act = r.workload?.activity, tr = r.workload?.source === 'camera' ? r.workload.track : undefined
      if (!act) return <span className="text-mute">–</span>
      if (!tr) return t(ACTIVITY[act] ?? act)
      const cam = tr.slice(0, tr.lastIndexOf('-'))   // track "sim1-1115" -> camera "sim1"
      return <button className="link inline-flex items-center gap-1 p-0 text-start" title={t('See this worker on camera')}
        onClick={(e) => { e.stopPropagation(); setWatch({ camera: cam, track: tr, who: r.name ?? r.id }) }}>
        <Video size={13} />{t(ACTIVITY[act] ?? act)}</button>
    } },
    { key: 'cls', label: t('Workload'), cell: (r) => r.workload?.class ? <Pill c={wlColor(r.workload.class)}>{t(WORKLOAD[r.workload.class])}</Pill> : '–' },
    { key: 'w', label: t('Effort'), align: 'end', cell: (r) => watts(r) != null ? <b>{watts(r)} W{r.assessment?.niosh?.m_rel_err != null && <small className="font-normal text-mute"> ±{Math.round(r.assessment.niosh.m_rel_err * 100)}%</small>}</b> : '–' },
    { key: 'how', label: t('How it was measured'), cell: (r) => r.assessment?.limit.m_method ? <small>{tr(lang, `em.${r.assessment.limit.m_method}`)}</small> : '–' },
    { key: 'src', label: t('Seen by'), cell: (r) => r.workload?.source === 'camera' ? <Pill c={SKY} solid={false}>{t('Camera')}{r.workload.confidence != null ? ` ${Math.round(r.workload.confidence * 100)}%` : ''}</Pill> : <Pill c="#64748b" solid={false}>{t('Register')}</Pill> },
  ]
  return (
    <>{watch && <LiveView aid={a.id} camera={watch.camera} focus={watch.track} who={watch.who} onClose={() => setWatch(null)} />}
    <Layout
      intro={<Agent1Flow live={{
        people: cams.some((c) => c.stream?.people != null) ? cams.reduce((s, c) => s + (c.stream?.people ?? 0), 0) : null,
        linked: rows.filter((r) => r.workload?.linkedBy).length, workers: rows.length,
        watts: working.length ? Math.round(working.reduce((s, r) => s + watts(r)!, 0) / working.length) : null,
      }} />}
      kpis={<>
        <Kpi icon={<Cctv size={32} />} color={SKY} label={t('Seen by a camera now')} value={`${rows.filter((r) => r.workload?.source === 'camera').length}`} unit={` / ${rows.length}`} />
        <Kpi icon={<Cctv size={32} />} color={BLUE} label={t('Cameras')} value={cams.length} sub={t('{n} streaming now', { n: cams.filter((c) => c.stream?.state === 'online').length })} />
        <Kpi icon={<Gauge size={32} />} color={ORANGE} label={t('Average effort')} value={working.length ? Math.round(working.reduce((s, r) => s + watts(r)!, 0) / working.length) : '–'} unit={working.length ? ' W' : undefined} />
        <Kpi icon={<Flame size={32} />} color={RED} label={t('Hardest work now')} value={heavy ? watts(heavy)! : '–'} unit={heavy ? ' W' : undefined} sub={heavy ? heavy.name ?? heavy.id : undefined} />
      </>}
      table={<Card title={t('Workers: activity and effort')} icon={<Activity size={18} />}>
        {loading ? <Empty>{t('Loading…')}</Empty> : <WorkerTable aid={a.id} rows={rows} cols={cols} worker={(r) => r} sel={sel} onSel={setSel} empty={t('No wristband data yet.')} />}
      </Card>}
      detail={<Card title={w ? w.name ?? w.id : t('Worker')} icon={<UserRound size={18} />}>
        {!w ? <Empty>{t('No wristband data yet.')}</Empty> : <>
          <Field label={t('Activity')}>{w.workload?.activity ? t(ACTIVITY[w.workload.activity] ?? w.workload.activity) : '–'}</Field>
          <Field label={t('Workload')}>{w.workload?.class ? t(WORKLOAD[w.workload.class]) : '–'}</Field>
          <Field label={t('Effort')}>{watts(w) != null ? `${watts(w)} W` : '–'}</Field>
          <Field label={t('How it was measured')}>{w.assessment?.limit.m_method ? tr(lang, `em.${w.assessment.limit.m_method}`) : '–'}</Field>
          <Field label={t('Camera track')}>{w.workload?.track ?? '–'}</Field>
          <Field label={t('Linked to the worker by')}>{w.workload?.linkedBy === 'gps' ? t('GPS and movement match') : w.workload?.linkedBy === 'manual' ? t('By hand') : '–'}</Field>
          <Field label={t('Seen at')}>{w.workload?.at ? hhmm(w.workload.at) : '–'}</Field>
          <EffortChart w={w} />
        </>}
      </Card>}
      extra={<>      <Card title={t('Cameras')} icon={<Cctv size={18} />} extra={can('manage', a.id) ? <button className="small" onClick={() => setManage(!manage)}>{manage ? t('Close') : t('Manage cameras')}</button> : undefined}>
        {manage ? <div className="text-body"><CameraPanel aid={a.id} onChange={() => { load(); reload() }} /></div> : !cams.length ? <Empty>{t('No camera connected yet.')}</Empty> : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(220px,1fr))] gap-2.5">
            {cams.map((c) => (
              <figure key={c.camera} className="m-0 overflow-hidden rounded-lg border border-solid border-line bg-card2">
                {c.snapshot ? <img src={api.cameraSnapshotUrl(a.id, c.camera, Math.floor(Date.now() / 60000))} alt={t('Camera {c}', { c: c.camera })} className="aspect-video w-full object-cover" />
                  : <span className="grid aspect-video place-items-center text-mute"><Cctv size={28} /></span>}
                <figcaption className="grid gap-0.5 px-2.5 py-2 text-meta">
                  <b>{c.camera}</b>
                  <span className="text-mute">{c.calibrated ? t('Placed on the site map (±{m} m)', { m: c.errorM?.toFixed(1) ?? '?' }) : t('Not placed on the map yet')}</span>
                  <span style={{ color: c.stream?.state === 'online' ? GREEN : undefined }} className={c.stream?.state === 'online' ? '' : 'text-mute'}>
                    {c.stream ? `${t(c.stream.state === 'online' ? 'Streaming' : 'Not streaming')}${c.stream.people != null ? ` · ${t('{n} people seen now', { n: c.stream.people })}` : ''}` : t('Clip upload only')}</span>
                </figcaption>
              </figure>
            ))}
          </div>
        )}
      </Card></>} />
    </>
  )
}

/** Agent 1 as a flow: each model or formula, what kind it is, its job, what goes in and out, and where the result ends up. */
function Agent1Flow({ live }: { live: { people: number | null; linked: number; workers: number; watts: number | null } }) {
  const { t } = useT()
  const KIND = { ai: [VIOLET, t('AI model')], stat: [BLUE, t('Statistics')], formula: [ORANGE, t('Formulas')], rules: [GREEN, t('Rules')] } as const
  const steps: { icon: ReactNode; kind: keyof typeof KIND; title: string; model: string; job: ReactNode | ReactNode[]; inp: string; out: string; now?: string }[] = [
    { icon: <ScanSearch size={20} />, kind: 'ai', title: t('Find people'), model: 'YOLO11 + BoT-SORT',
      job: t('Finds every person in each camera picture and follows them over time.'),
      inp: t('Camera video'), out: t('A box and a track number per person'),
      now: live.people != null ? t('{n} people seen now', { n: live.people }) : undefined },
    { icon: <PersonStanding size={20} />, kind: 'ai', title: t('Body points'), model: 'RTMPose',
      job: t('Places 17 points on each body (hips, knees, wrists…) to read posture and movement.'),
      inp: t('Each person\'s box'), out: t('17 body points, 10 times a second') },
    { icon: <Brain size={20} />, kind: 'ai', title: t('Activity'), model: 'XGBoost · X-CLIP · InternVL3',
      job: [t('Names what the person is doing (carry, shovel, climb… 11 kinds).'), t('A video check every 30 s corrects the second-by-second guess.')],
      inp: t('Body points and the look of the scene'), out: t('Activity with its probability, every second') },
    { icon: <MapPinned size={20} />, kind: 'stat', title: t('Who is who'), model: t('GPS matching'),
      job: [t('Links each person on camera to the wristband whose GPS trail stays closest.'), t('No faces are used.')],
      inp: t('Camera tracks on the site map, wristband GPS'), out: t('The worker\'s name for each track'),
      now: t('{n} of {m} workers linked', { n: live.linked, m: live.workers }) },
    { icon: <Gauge size={20} />, kind: 'formula', title: t('Effort'), model: 'Pandolf · Garg · Compendium · XGBoost ×2',
      job: t('Turns activity, speed, slope, lifts and body weight into watts. Six methods; the table below shows when each one is used and its formula.'),
      inp: t('Activity, speed, slope, register (weight, height, age)'), out: t('Watts ± error, workload class, method used'),
      now: live.watts != null ? t('Average now: {w} W', { w: live.watts }) : undefined },
    { icon: <ShieldCheck size={20} />, kind: 'rules', title: t('Final decision'), model: t('Central engine'),
      job: [withNiosh(t('Harder work lowers the safe heat limit ({niosh}) and makes body temperature rise faster (ISO 7933).')),
        t('The Exposure & Recovery agent uses the activity to count work and rest minutes.')],
      inp: t('Watts and activity'), out: t('One instruction per worker') },
  ]
  const [fold, setFold] = useStoredState<'open' | 'closed'>('agent-flow-workload-v2', 'closed', (x): x is 'open' | 'closed' => x === 'open' || x === 'closed')
  const open = fold === 'open'
  return (
    <section className={`${card} px-3.5 pb-3 pt-2.5`}>
      <header className="flex min-h-[26px] flex-wrap items-center gap-2">
        <button type="button" aria-expanded={open} onClick={() => setFold(open ? 'closed' : 'open')}
          className="flex items-center gap-2 border-0 bg-transparent p-0 text-ink">
          <ChartColumn size={18} className="text-sky" />
          <b className="text-title font-semibold">{t('How the Workload & Activity agent works')}</b>
          <ChevronDown size={18} className="text-mute transition-transform duration-200" style={{ transform: open ? 'none' : 'rotate(-90deg)' }} aria-label={open ? t('Fold') : t('Unfold')} />
        </button>
        <span className="flex-1" />
        {open && <span className="flex flex-wrap gap-3 text-meta">{Object.values(KIND).map(([c, l]) => <span key={l} className="flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-sm" style={{ background: c }} />{l}</span>)}</span>}
      </header>
      <div className="grid transition-[grid-template-rows] duration-200 ease-out" style={{ gridTemplateRows: open ? '1fr' : '0fr' }}>
      <div className="min-h-0 overflow-hidden">
      <ol className="m-0 mt-2 grid list-none grid-cols-5 gap-3 p-0 max-[1300px]:grid-cols-6 max-[700px]:grid-cols-1">
        {steps.map((s, i) => {
          const [c, kind] = KIND[s.kind]
          const last = i === steps.length - 1
          return (
            <li key={s.title} className={`relative grid content-start gap-2 rounded-lg p-3 ${i < 3 ? 'max-[1300px]:col-span-2' : 'max-[1300px]:col-span-3'} max-[700px]:col-span-1`}
              style={{ background: last ? `${GREEN}14` : 'var(--card-2)', border: `1px solid ${c}55`, borderTop: `3px solid ${c}` }}>
              <span className="flex items-center gap-2">
                <span className="grid h-8 w-8 flex-none place-items-center rounded-full" style={{ background: `${c}22`, color: c }}>{s.icon}</span>
                <span className="grid leading-tight"><b className="text-body">{i + 1}. {s.title}</b><small className="text-cap font-semibold" style={{ color: c }}>{kind}</small></span>
              </span>
              <span className="w-fit rounded bg-card px-1.5 py-0.5 text-meta font-semibold">{s.model}</span>
              {Array.isArray(s.job) ? <ul className="m-0 grid list-disc gap-1 ps-4 text-meta leading-snug">{s.job.map((j, k) => <li key={k}>{j}</li>)}</ul>
                : <p className="m-0 text-meta leading-snug">{s.job}</p>}
              <dl className="m-0 mt-auto grid gap-1 border-0 border-t border-solid border-line pt-2 text-meta">
                <div className="flex gap-1"><dt className="flex-none font-semibold text-sky">{t('In')}:</dt><dd className="m-0 min-w-0">{s.inp}</dd></div>
                <div className="flex gap-1"><dt className="flex-none font-semibold text-good">{t('Out')}:</dt><dd className="m-0 min-w-0">{s.out}</dd></div>
              </dl>
              {s.now && <span className="w-fit rounded-full px-2 py-0.5 text-cap font-semibold" style={{ background: `${c}22`, color: c }}>{s.now}</span>}
              {!last && <ArrowRight size={16} className={`absolute -end-[14px] top-1/2 z-[1] text-mute max-[700px]:hidden ${i === 2 ? 'max-[1300px]:hidden' : ''} rtl:rotate-180`} aria-hidden />}
            </li>
          )
        })}
      </ol>
      <EffortTable />
      </div>
      </div>
    </section>
  )
}
/** Puts the NIOSH 2016 hover table where a translated sentence has {niosh}. */
function withNiosh(text: string) {
  const [a, b = ''] = text.split('{niosh}')
  return <>{a}<NioshHover />{b}</>
}

// NIOSH recommendations by heat category and work (Kim & Ham 2023, Table 1; same values as engine/heatsim/niosh.py ADVICE)
export const NIOSH_ROWS: [string, [string, number], [string, number], [string, number]][] = [
  ['25.6–27.8', ['Unlimited', 0.5], ['Unlimited', 0.75], ['40/20', 0.75]],
  ['27.8–29.4', ['Unlimited', 0.5], ['50/10', 0.75], ['30/30', 1.0]],
  ['29.4–31.1', ['Unlimited', 0.75], ['40/20', 0.75], ['30/30', 1.0]],
  ['31.1–32.2', ['Unlimited', 0.75], ['30/30', 0.75], ['20/40', 1.0]],
  ['32.2+', ['50/10', 1.0], ['20/40', 1.0], ['10/50', 1.0]],
]

/** "NIOSH 2016" with its work/rest and water table on hover (and on focus or tap). */
function NioshHover() {
  const { t } = useT()
  const ref = useRef<HTMLSpanElement>(null)
  const [pos, setPos] = useState<{ top: number; left: number; up: boolean } | null>(null)
  const timer = useRef<number>()
  const W = 600
  const show = () => {
    window.clearTimeout(timer.current)
    const r = ref.current!.getBoundingClientRect(), w = Math.min(W, window.innerWidth - 16)
    const up = window.innerHeight - r.bottom < 300 && r.top > 300
    setPos({ top: up ? r.top - 6 : r.bottom + 6, left: Math.max(8, Math.min(window.innerWidth - w - 8, r.left + r.width / 2 - w / 2)), up })
  }
  const hide = () => { timer.current = window.setTimeout(() => setPos(null), 120) }
  useEffect(() => () => window.clearTimeout(timer.current), [])
  const th = 'border border-solid border-line px-2 py-1 text-center font-semibold'
  const td = 'border border-solid border-line px-2 py-1 text-center'
  const wr = (x: string) => (x === 'Unlimited' ? t('Unlimited') : x)
  return (
    <>
      <span ref={ref} tabIndex={0} role="button" aria-expanded={pos !== null} onMouseEnter={show} onMouseLeave={hide} onFocus={show} onBlur={hide}
        onClick={() => (pos ? setPos(null) : show())}
        className="cursor-help font-semibold text-sky underline decoration-dotted underline-offset-2">NIOSH 2016</span>
      {pos && createPortal(
        <div role="tooltip" onMouseEnter={show} onMouseLeave={hide}
          className={`${card} sg-pop fixed z-[2000] grid gap-2 p-3 text-meta text-ink shadow-[0_12px_32px_rgba(0,0,0,.25)]`}
          style={{ top: pos.top, left: pos.left, width: Math.min(W, window.innerWidth - 16), transform: pos.up ? 'translateY(-100%)' : undefined }}>
          <b className="text-body">{t('Recommendations based on the NIOSH standards')}</b>
          <div className="overflow-x-auto">
            <table className="w-full border-collapse">
              <thead>
                <tr>
                  <th rowSpan={2} className={th}>{t('Heat category')}</th><th rowSpan={2} className={th}>WBGT (°C)</th>
                  <th colSpan={2} className={th}>{t('Easy work')} (250 W)</th><th colSpan={2} className={th}>{t('Moderate work')} (425 W)</th><th colSpan={2} className={th}>{t('Hard work')} (600 W)</th>
                </tr>
                <tr className="text-mute">{[0, 1, 2].map((k) => <Fragment key={k}><th className={th}>{t('Work/rest (min)')}</th><th className={th}>{t('Water (qt/h)')}</th></Fragment>)}</tr>
              </thead>
              <tbody>
                {NIOSH_ROWS.map(([wbgt, ...cells], i) => (
                  <tr key={wbgt}>
                    <td className={`${td} font-bold`} style={{ background: CAT_COLOR[i + 1], color: CAT_INK[i + 1] }}>{i + 1}</td>
                    <td className={`${td} whitespace-nowrap`}>{wbgt}</td>
                    {cells.map(([w, q], k) => <Fragment key={k}><td className={td}>{wr(w)}</td><td className={td}>{Number.isInteger(q) ? q.toFixed(1) : q}</td></Fragment>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="m-0 text-mute">{t('Work/rest: minutes of work, then minutes of rest in a cool place, each hour. 1 qt ≈ 0.95 L. Source: Kim & Ham 2023, Table 1, from NIOSH 2016.')}</p>
        </div>, document.body)}
    </>
  )
}

/** A formula typeset with KaTeX (left to right in every language). */
function Tex({ src }: { src: string }) {
  const html = useMemo(() => katex.renderToString(src, { throwOnError: false, output: 'html' }), [src])
  return <span dir="ltr" className="inline-block whitespace-nowrap py-1 text-[13px]" dangerouslySetInnerHTML={{ __html: html }} />
}

/** One worker's effort over the last hour: a point per minute, coloured like the methods of "How effort in watts is
 * calculated" (trained model / formula / rules), and the one-hour average the NIOSH limit uses. */
const METHOD_KIND: Record<string, 'ai' | 'formula' | 'rules'> = { pose_speed_model: 'ai', wrist_model: 'ai', pandolf: 'formula', garg: 'formula',
  activity_table: 'formula', register: 'rules' }
function EffortChart({ w }: { w: WorkerRow }) {
  const { t, lang } = useT()
  const s = w.workload?.mSeries ?? []
  const avg = w.assessment?.limit.metabolic_w ?? w.workload?.metabolicW   // the same watts as "Effort" above: what the heat limit uses
  if (s.length < 2) return <p className="m-0 mt-2 text-meta text-mute">{t('The effort chart appears after two minutes of measurements.')}</p>
  const C = { ai: VIOLET, formula: ORANGE, rules: GREEN }
  const rows = s.map((x) => ({ x: x.t.slice(11, 16), w: x.w, method: x.method }))
  const used = [...new Set(s.map((x) => x.method))]
  return (
    <div className="mt-3 grid gap-1">
      <b className="text-meta">{t('Effort over the last hour')}</b>
      <ResponsiveContainer width="100%" height={170}>
        <LineChart data={rows} margin={{ top: 6, right: 8, left: -14, bottom: 0 }}>
          <XAxis dataKey="x" tick={axis} interval="preserveStartEnd" axisLine={false} tickLine={false} minTickGap={30} />
          <YAxis tick={axis} axisLine={false} tickLine={false} unit=" W" width={58} domain={[0, 'auto']} />
          <Tooltip contentStyle={tip} formatter={(v, _n, p) => [`${v} W · ${tr(lang, `em.${(p.payload as { method: string }).method}`)}`, t('Effort')]} />
          {avg != null && <ReferenceLine y={avg} stroke="var(--muted)" strokeDasharray="5 4" label={{ value: t('used for the heat limit: {w} W', { w: avg }), position: 'insideTopRight', fontSize: 11, fill: 'var(--muted)' }} />}
          <Line dataKey="w" stroke="var(--muted)" strokeWidth={1} isAnimationActive={false}
            dot={(p: { cx?: number; cy?: number; index?: number; payload?: { method: string } }) => <circle key={p.index} cx={p.cx} cy={p.cy} r={3} fill={C[METHOD_KIND[p.payload?.method ?? ''] ?? 'rules']} stroke="none" />} />
        </LineChart>
      </ResponsiveContainer>
      <span className="flex flex-wrap gap-x-3 gap-y-0.5 text-cap text-mute">{used.map((m) => (
        <span key={m} className="flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-full" style={{ background: C[METHOD_KIND[m] ?? 'rules'] }} />{tr(lang, `em.${m}`)}</span>))}</span>
    </div>
  )
}

/** The six ways effort (M, W) is computed, in the order the engine tries them (engine/workload/effort.py). */
function EffortTable() {
  const { t } = useT()
  const rows: { m: string; kind: 'ai' | 'formula' | 'rules'; when: string; f: string; err: string; src: string; url: string }[] = [
    { m: t('Pose + speed model (XGBoost)'), kind: 'ai', when: t('Walking, seen from the side with clear body points, load not known'),
      f: String.raw`M = f_{\text{XGB}}(\theta_{\text{hip}},\, \theta_{\text{knee}},\, c,\, V,\, W,\, h) + 0.35\,W V G`, err: '±10 %', src: 'Slade et al. 2021', url: 'https://doi.org/10.1038/s41467-021-24173-x' },
    { m: 'Pandolf', kind: 'formula', when: t('Walking or carrying, when the camera measures the speed'),
      f: String.raw`M = 1.5\,W + 2.0\,(W+L)\left(\dfrac{L}{W}\right)^{2} + \eta\,(W+L)\left(1.5\,V^{2} + 0.35\,V G\right)`, err: '±13 %', src: 'Pandolf et al. 1977', url: 'https://doi.org/10.1152/jappl.1977.43.4.577' },
    { m: 'Garg', kind: 'formula', when: t('Lifting or lowering, when lift heights and lifts per minute are seen'),
      f: String.raw`M = 69.78\left[\,0.028\,W + 0.01\,n\left(0.325\,W\,(0.81 - H_1) + (1.41\,L + 0.76\,S L)(H_2 - H_1)\right)\right]`, err: '±20 %', src: 'Garg et al. 1978', url: 'https://doi.org/10.1080/0002889778507831' },
    { m: t('Activity table (Compendium 2024)'), kind: 'formula', when: t('All other work: shovelling, hand tools, overhead work, climbing…'),
      f: String.raw`M = \text{MET} \times 1.163 \times W`, err: '±20 %', src: 'Herrmann et al. 2024', url: 'https://doi.org/10.1016/j.jshs.2023.10.010' },
    { m: t('Wristband model (XGBoost)'), kind: 'ai', when: t('No camera sees the worker'),
      f: String.raw`M = f_{\text{XGB}}(a_1, \dots, a_9,\, \text{age},\, \text{sex},\, W,\, h)`, err: '±38 %', src: 'Gashi et al. 2022 (WEEE)', url: 'https://doi.org/10.1038/s41597-022-01643-5' },
    { m: t('Register'), kind: 'rules', when: t('No camera and no wristband reading'),
      f: String.raw`M = M_{\text{class}} \cdot \dfrac{W}{70}, \quad M_{\text{class}} \in \{115,\, 180,\, 300,\, 415,\, 520\}\ \text{W}`, err: '±30 %', src: 'NIOSH 2016 / ACGIH', url: 'https://doi.org/10.26616/NIOSHPUB2016106' },
  ]
  const C = { ai: VIOLET, formula: ORANGE, rules: GREEN }
  const th = 'border-0 border-b border-solid border-line px-2 py-1.5 text-start font-semibold'
  const td = 'border-0 border-b border-solid border-line px-2 py-2 align-top'
  return (
    <div className="mt-3 grid gap-2">
      <b className="text-body font-semibold">{t('How effort in watts is calculated')}</b>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[820px] border-collapse text-meta">
          <thead><tr className="text-mute">
            <th className={th}>#</th><th className={th}>{t('Method')}</th><th className={th}>{t('When it is used')}</th>
            <th className={th}>{t('Formula')}</th><th className={th}>{t('Typical error')}</th><th className={th}>{t('Paper')}</th>
          </tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={r.src}>
                <td className={`${td} text-mute`}>{i + 1}</td>
                <td className={td}><span className="flex items-center gap-1.5 font-semibold"><i className="h-2.5 w-2.5 flex-none rounded-sm" style={{ background: C[r.kind] }} />{r.m}</span></td>
                <td className={td}>{r.when}</td>
                <td className={`${td} pe-6`}><Tex src={r.f} /></td>
                <td className={`${td} whitespace-nowrap`}>{r.err}</td>
                <td className={td}><a href={r.url} target="_blank" rel="noopener noreferrer" className="whitespace-nowrap font-semibold text-sky hover:underline">{r.src} ↗</a></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="m-0 text-meta text-mute">{t('M effort (W) · W body weight (kg) · h height (m) · L load (kg), used only when known · V speed (m/s) · G uphill slope (%) · η ground type (1 on hard ground) · n lifts per minute · H₁, H₂ start and end height of a lift (m) · S 1 for men, 0 for women · MET the activity\'s energy multiple · f_XGB a trained XGBoost model · θ hip and knee angles · c steps per minute · a₁…a₉ wristband movement values · M_class typical rate of the register class (rest, light, moderate, heavy, very heavy). The methods are tried in this order; the first that fits is used. When the activity is uncertain, the watts are mixed by its probabilities.')}</p>
    </div>
  )
}
const wlColor =(c: string) => ({ rest: '#64748b', light: GREEN, moderate: '#eab308', heavy: '#f97316', very_heavy: RED } as Record<string, string>)[c] ?? '#64748b'

// ---------------------------------------------------------------- Agent 2: Exposure & Recovery
export function ExposurePage({ a }: { a: Analysis }) {
  const { t, lang } = useT()
  const { rows, w, sel, setSel, loading } = useWorkers(a)
  const [ex, setEx] = useState<Record<string, ExposureDetail> | null>(null)
  const load = () => { api.exposure(a.id).then((x) => setEx(x.workers), () => setEx({})) }
  useEffect(load, [a.id])  // eslint-disable-line react-hooks/exhaustive-deps
  useInterval(load, 60000)
  const hot = rows.filter((r) => r.exposure && r.exposure.state === 'work' && r.exposure.category >= 1)
  const short = rows.filter((r) => r.exposure?.recovery === 'short' || r.exposure?.recovery === 'insufficient')
  const most = rows.reduce<WorkerRow | null>((b, r) => (!b || (r.exposure?.minutesHot ?? 0) > (b.exposure?.minutesHot ?? 0) ? r : b), null)
  const longest = Math.max(0, ...Object.values(ex ?? {}).map((e) => e.high_risk?.longest_hot_period_min ?? 0))
  const d = w ? ex?.[w.id] : undefined
  const state = (s?: string) => ({ work: t('Working'), hot_rest: t('Resting in the heat'), recovery: t('Cool rest'), unknown: t('Unknown') } as Record<string, string>)[s ?? 'unknown']
  const cols: Col<WorkerRow>[] = [
    { key: 'wbgt', label: t('WBGT here'), cell: (r) => r.exposure?.wbgt != null ? <span className="rounded px-1.5 py-0.5 text-meta font-bold" style={{ background: CAT_COLOR[r.exposure.category], color: CAT_INK[r.exposure.category] }}>{r.exposure.wbgt.toFixed(1)} °C</span> : '–' },
    { key: 'st', label: t('Now'), cell: (r) => r.exposure ? <span style={{ color: STATE_C[r.exposure.state] }} className="font-semibold">{state(r.exposure.state)}</span> : '–' },
    { key: 'hot', label: t('In heat today'), align: 'end', cell: (r) => r.exposure ? hm(r.exposure.minutesHot) : '–' },
    { key: 'rest', label: t('Cool rest this hour'), width: '170px', cell: (r) => r.exposure && r.exposure.restRequired > 0 ? (
      <span className="grid gap-1"><small>{t('{d} of {r} min', { d: r.exposure.restDone, r: r.exposure.restRequired })}</small><Bar v={r.exposure.restDone} of={r.exposure.restRequired} c={r.exposure.restDone >= 0.9 * r.exposure.restRequired ? GREEN : ORANGE} /></span>)
      : <small className="text-mute">{t('No fixed break needed')}</small> },
    { key: 'src', label: t('Rule'), cell: (r) => r.exposure?.restSource ? <small>{tr(lang, `wr.src.${r.exposure.restSource}`)}</small> : '–' },
    { key: 'last', label: t('Last cool break'), align: 'end', cell: (r) => r.exposure?.minutesSinceRecovery != null ? t('{m} ago', { m: hm(r.exposure.minutesSinceRecovery) }) : <small className="text-mute">{t('none yet')}</small> },
  ]
  return (
    <Layout
      intro={<Agent2Flow />}
      kpis={<>
        <Kpi icon={<Thermometer size={32} />} color={RED} label={t('Working in heat now')} value={hot.length} unit={` / ${rows.length}`} sub={t('NIOSH category 1 or more')} />
        <Kpi icon={<Clock size={32} />} color={ORANGE} label={t('Most time in heat today')} value={most?.exposure ? hm(most.exposure.minutesHot) : '–'} sub={most ? most.name ?? most.id : undefined} />
        <Kpi icon={<TriangleAlert size={32} />} color={ORANGE} label={t('Cool break too short')} value={short.length} />
        <Kpi icon={<Flame size={32} />} color={RED} label={t('Longest hot stretch')} value={ex ? hm(longest) : '…'} />
      </>}
      table={<Card title={t('Workers: heat and recovery')} icon={<ShieldCheck size={18} />}>
        {loading ? <Empty>{t('Loading…')}</Empty> : <WorkerTable aid={a.id} rows={rows} cols={cols} worker={(r) => r} sel={sel} onSel={setSel} empty={t('No worker position yet.')} />}
      </Card>}
      detail={<Card title={w ? w.name ?? w.id : t('Worker')} icon={<UserRound size={18} />}>
        {!w ? <Empty>{t('No worker position yet.')}</Empty> : !d ? <Empty>{ex ? t('No position for this worker yet.') : t('Loading…')}</Empty> : <>
          <Field label={t('Heat here now')}>{d.current?.wbgt != null ? `${d.current.wbgt.toFixed(1)} °C WBGT${d.current.zone ? ` · ${d.current.zone}` : ''}` : '–'}</Field>
          <Field label={t('Minutes at category 1 or more')}>{d.high_risk?.minutes_cat1_plus ?? '–'}</Field>
          <Field label={t('Minutes at category 2 or more')}>{d.high_risk?.minutes_cat2_plus ?? '–'}</Field>
          <Field label={t('Hot stretches (10 min or more)')}>{d.high_risk ? `${d.high_risk.hot_periods} · ${t('longest {m}', { m: hm(d.high_risk.longest_hot_period_min) })}` : '–'}</Field>
          <Field label={t('Heat indicator (WBGT-hours)')}>{d.cumulative?.wbgt_hours.toFixed(1) ?? '–'}</Field>
          <Field label={t('Position known')}>{d.quality ? `${Math.round(d.quality.position_known_pct)} %` : '–'}</Field>
          <Field label={t('Activity known')}>{d.quality ? `${Math.round(d.quality.activity_known_pct)} %` : '–'}</Field>
        </>}
      </Card>}
      extra={<Card title={w ? t('{w}: work and rest today', { w: w.name ?? w.id }) : t('Work and rest today')} icon={<ListChecks size={18} />}
        extra={<span className="flex flex-wrap gap-3 text-meta">{(['work', 'hot_rest', 'recovery', 'unknown'] as const).map((s) => <span key={s} className="flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-sm" style={{ background: STATE_C[s] }} />{state(s)}</span>)}</span>}>
        {!d?.pattern?.length ? <Empty>{t('No position for this worker yet.')}</Empty> : <Pattern p={d.pattern} state={state} />}
      </Card>} />
  )
}

/** Agent 2 as a flow: position, heat and activity become a minute-by-minute exposure and recovery report. */
function Agent2Flow() {
  const { t } = useT()
  const KIND = { data: [SKY, t('Site data')], heat: [BLUE, t('Heat map')], rules: [GREEN, t('Rules')], calc: [ORANGE, t('Calculation')] } as const
  const steps: { icon: ReactNode; kind: keyof typeof KIND; title: string; model: string; job: string; inp: string; out: string }[] = [
    { icon: <MapPinned size={20} />, kind: 'data', title: t('Track position'), model: t('Wristband GPS + linked camera'),
      job: t('Use wristband GPS; fill gaps with the linked camera track.'),
      inp: t('Wristband GPS, linked camera track'), out: t('Worker position each minute') },
    { icon: <Thermometer size={20} />, kind: 'heat', title: t('Look up the heat'), model: 'SOLWEIG',
      job: t('Read the site’s hourly heat map at that position; under a roof, use the site air estimate.'),
      inp: t('Position, hourly site heat map'), out: t('WBGT, radiant heat, shade and heat category') },
    { icon: <Activity size={20} />, kind: 'rules', title: t('Work or rest?'), model: t('Activity, steps, GPS movement'),
      job: t('Use camera activity first, then wristband steps, then GPS movement. High effort is never treated as rest.'),
      inp: t('Activity, effort, steps, GPS speed'), out: t('Work, rest or unknown') },
    { icon: <PersonStanding size={20} />, kind: 'rules', title: t('Confirm cool recovery'), model: t('Cool-place checks'),
      job: t('Count rest as recovery only in a cool place with a recent GPS fix. Pauses under 3 minutes do not count.'),
      inp: t('Work or rest, heat, marked cool places'), out: t('Work, hot rest, cool recovery or unknown') },
    { icon: <Clock size={20} />, kind: 'rules', title: t('Set rest needed'), model: t('NIOSH + country rule + site plan'),
      job: t('Use the strictest applicable work/rest rule, then compare it with cool rest in the last hour.'),
      inp: t('Effort, WBGT, country rule, site plan'), out: t('Rest needed vs done, recovery status') },
    { icon: <ShieldCheck size={20} />, kind: 'calc', title: t('Report exposure'), model: t('Exposure & Recovery'),
      job: t('Summarize heat exposure, high-risk time, current conditions, recovery and data quality for the central engine.'),
      inp: t('Each minute of the worker’s shift'), out: t('Exposure and recovery results for the risk decision') },
  ]
  const [fold, setFold] = useStoredState<'open' | 'closed'>('agent-flow-exposure-v2', 'closed', (x): x is 'open' | 'closed' => x === 'open' || x === 'closed')
  const open = fold === 'open'
  return (
    <section className={`${card} px-3.5 pb-3 pt-2.5`}>
      <header className="flex min-h-[26px] flex-wrap items-center gap-2">
        <button type="button" aria-expanded={open} onClick={() => setFold(open ? 'closed' : 'open')}
          className="flex items-center gap-2 border-0 bg-transparent p-0 text-ink">
          <ShieldCheck size={18} className="text-sky" />
          <b className="text-title font-semibold">{t('How the Exposure & Recovery agent works')}</b>
          <ChevronDown size={18} className="text-mute transition-transform duration-200" style={{ transform: open ? 'none' : 'rotate(-90deg)' }} aria-label={open ? t('Fold') : t('Unfold')} />
        </button>
        <span className="flex-1" />
        {open && <span className="flex flex-wrap gap-3 text-meta">{Object.values(KIND).map(([c, l]) => <span key={l} className="flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-sm" style={{ background: c }} />{l}</span>)}</span>}
      </header>
      <div className="grid transition-[grid-template-rows] duration-200 ease-out" style={{ gridTemplateRows: open ? '1fr' : '0fr' }}>
        <div className="min-h-0 overflow-hidden">
          <ol className="m-0 mt-2 grid list-none grid-cols-6 gap-3 p-0 max-[1300px]:grid-cols-3 max-[700px]:grid-cols-1">
            {steps.map((s, i) => {
              const [c, kind] = KIND[s.kind]
              const last = i === steps.length - 1
              return (
                <li key={s.title} className="relative grid content-start gap-2 rounded-lg p-3"
                  style={{ background: last ? `${GREEN}14` : 'var(--card-2)', border: `1px solid ${c}55`, borderTop: `3px solid ${c}` }}>
                  <span className="flex items-center gap-2">
                    <span className="grid h-8 w-8 flex-none place-items-center rounded-full" style={{ background: `${c}22`, color: c }}>{s.icon}</span>
                    <span className="grid leading-tight"><b className="text-body">{i + 1}. {s.title}</b><small className="text-cap font-semibold" style={{ color: c }}>{kind}</small></span>
                  </span>
                  <span className="w-fit rounded bg-card px-1.5 py-0.5 text-meta font-semibold">{s.model}</span>
                  <p className="m-0 text-meta leading-snug">{s.job}</p>
                  <dl className="m-0 mt-auto grid gap-1 border-0 border-t border-solid border-line pt-2 text-meta">
                    <div className="flex gap-1"><dt className="flex-none font-semibold text-sky">{t('In')}:</dt><dd className="m-0 min-w-0">{s.inp}</dd></div>
                    <div className="flex gap-1"><dt className="flex-none font-semibold text-good">{t('Out')}:</dt><dd className="m-0 min-w-0">{s.out}</dd></div>
                  </dl>
                  {!last && <ArrowRight size={16} className={`absolute -end-[14px] top-1/2 z-[1] text-mute max-[700px]:hidden ${i === 2 ? 'max-[1300px]:hidden' : ''} rtl:rotate-180`} aria-hidden />}
                </li>
              )
            })}
          </ol>
        </div>
      </div>
    </section>
  )
}

type FlowStep = { icon: ReactNode; kind: string; title: string; model: string; job: string; inp: string; out: string }

/** Shared collapsible flow panel for the remaining agent and decision pages. */
function AgentFlow({ title, icon, color, stateKey, kinds, steps }: {
  title: string; icon: ReactNode; color: string; stateKey: string
  kinds: Record<string, { color: string; label: string }>; steps: FlowStep[]
}) {
  const { t } = useT()
  const [fold, setFold] = useStoredState<'open' | 'closed'>(`${stateKey}-v2`, 'closed', (x): x is 'open' | 'closed' => x === 'open' || x === 'closed')
  const open = fold === 'open'
  const columns = steps.length <= 5 ? 'grid-cols-5 max-[1300px]:grid-cols-6' : 'grid-cols-6 max-[1300px]:grid-cols-3'
  return (
    <section className={`${card} px-3.5 pb-3 pt-2.5`}>
      <header className="flex min-h-[26px] flex-wrap items-center gap-2">
        <button type="button" aria-expanded={open} onClick={() => setFold(open ? 'closed' : 'open')}
          className="flex items-center gap-2 border-0 bg-transparent p-0 text-ink">
          <span style={{ color }}>{icon}</span>
          <b className="text-title font-semibold">{title}</b>
          <ChevronDown size={18} className="text-mute transition-transform duration-200" style={{ transform: open ? 'none' : 'rotate(-90deg)' }} aria-label={open ? t('Fold') : t('Unfold')} />
        </button>
        <span className="flex-1" />
        {open && <span className="flex flex-wrap gap-3 text-meta">{Object.entries(kinds).map(([key, v]) => <span key={key} className="flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-sm" style={{ background: v.color }} />{v.label}</span>)}</span>}
      </header>
      <div className="grid transition-[grid-template-rows] duration-200 ease-out" style={{ gridTemplateRows: open ? '1fr' : '0fr' }}>
        <div className="min-h-0 overflow-hidden">
          <ol className={`m-0 mt-2 grid list-none ${columns} gap-3 p-0 max-[1300px]:grid-cols-3 max-[700px]:grid-cols-1`}>
            {steps.map((s, i) => {
              const k = kinds[s.kind]
              const last = i === steps.length - 1
              const span = steps.length <= 5 ? (i < 3 ? 'max-[1300px]:col-span-2' : 'max-[1300px]:col-span-3') : ''
              return (
                <li key={s.title} className={`relative grid content-start gap-2 rounded-lg p-3 ${span} max-[700px]:col-span-1`}
                  style={{ background: last ? `${GREEN}14` : 'var(--card-2)', border: `1px solid ${k.color}55`, borderTop: `3px solid ${k.color}` }}>
                  <span className="flex items-center gap-2">
                    <span className="grid h-8 w-8 flex-none place-items-center rounded-full" style={{ background: `${k.color}22`, color: k.color }}>{s.icon}</span>
                    <span className="grid leading-tight"><b className="text-body">{i + 1}. {s.title}</b><small className="text-cap font-semibold" style={{ color: k.color }}>{k.label}</small></span>
                  </span>
                  <span className="w-fit rounded bg-card px-1.5 py-0.5 text-meta font-semibold">{s.model}</span>
                  <p className="m-0 text-meta leading-snug">{s.job}</p>
                  <dl className="m-0 mt-auto grid gap-1 border-0 border-t border-solid border-line pt-2 text-meta">
                    <div className="flex gap-1"><dt className="flex-none font-semibold text-sky">{t('In')}:</dt><dd className="m-0 min-w-0">{s.inp}</dd></div>
                    <div className="flex gap-1"><dt className="flex-none font-semibold text-good">{t('Out')}:</dt><dd className="m-0 min-w-0">{s.out}</dd></div>
                  </dl>
                  {!last && <ArrowRight size={16} className={`absolute -end-[14px] top-1/2 z-[1] text-mute max-[700px]:hidden ${i === 2 ? 'max-[1300px]:hidden' : ''} rtl:rotate-180`} aria-hidden />}
                </li>
              )
            })}
          </ol>
        </div>
      </div>
    </section>
  )
}

const flowKinds = (t: (s: string) => string) => ({
  data: { color: SKY, label: t('Data') },
  formula: { color: ORANGE, label: t('Formulas') },
  model: { color: VIOLET, label: t('AI model') },
  rules: { color: GREEN, label: t('Rules') },
})

function StrainFlow() {
  const { t } = useT()
  return <AgentFlow title={t('How the heat-strain model works')} icon={<HeartPulse size={18} />} color={VIOLET} stateKey="agent-flow-strain" kinds={flowKinds(t)} steps={[
    { icon: <Signal size={20} />, kind: 'data', title: t('Clean heart-rate readings'), model: 'PPG quality + artefact rules',
      job: t('Drop weak signals, stuck readings and heart-rate jumps the movement cannot explain.'),
      inp: [t('Heart rate'), t('Sensor quality')].join(' · '), out: t('Clean readings for the model') },
    { icon: <Thermometer size={20} />, kind: 'formula', title: t('Estimate core temperature'), model: 'ECTemp · 1-minute filter',
      job: t('Use the cleaned heart-rate series to estimate core temperature; each reading is held on a minute grid for up to 10 minutes.'),
      inp: t('Clean heart-rate readings'), out: t('Estimated core temperature') },
    { icon: <Gauge size={20} />, kind: 'formula', title: t('Calculate the strain index'), model: 'PSI · Moran et al.',
      job: t('Combine core temperature and heart rate relative to the worker’s resting values into PSI, from 0 to 10.'),
      inp: [t('Core temperature'), t('Heart rate'), t('Resting heart rate')].join(' · '), out: 'PSI · 0–10' },
    { icon: <ChartColumn size={20} />, kind: 'model', title: t('Forecast 15 minutes ahead'), model: 'XGBoost · site or wristband model',
      job: t('Forecast core temperature from wrist readings and site heat; limit the forecast using the recent core-temperature trend.'),
      inp: [t('Heart rate'), t('Skin'), t('Heat here'), t('Clothing')].join(' · '), out: t('Core in 15 min') },
    { icon: <ShieldCheck size={20} />, kind: 'rules', title: t('Set the strain level'), model: t('Tested alert thresholds'),
      job: t('Use the worker’s estimated core temperature, how quickly their PSI is rising, and the 15-minute forecast to assign a strain level. Send that level and its reasons to the central engine.'),
      inp: [t('Core temperature'), 'PSI', t('Core in 15 min')].join(' · '), out: [t('Strain level'), t('Why')].join(' · ') },
  ]} />
}

function PhysiologyFlow() {
  const { t } = useT()
  return <AgentFlow title={t('How the Physiology agent works')} icon={<Activity size={18} />} color={PINK_} stateKey="agent-flow-physiology" kinds={flowKinds(t)} steps={[
    { icon: <Signal size={20} />, kind: 'rules', title: t('Check the sensor'), model: 'PPG quality + artefact rules',
      job: t('Ignore weak, stuck or unconfirmed readings so they do not create false body-strain signs.'),
      inp: [t('Heart rate'), t('Sensor quality')].join(' · '), out: [t('Clean readings for the model'), t('Sensor quality')].join(' · ') },
    { icon: <PersonStanding size={20} />, kind: 'data', title: t('Read movement and baseline'), model: 'Steps · accelerometer · worker register',
      job: t('Use movement to interpret heart rate; get resting heart rate from the register, earlier shifts, or a stated default.'),
      inp: [t('Steps'), t('Motion (3-axis accelerometer)'), t('Resting heart rate')].join(' · '), out: t('Moving or still, resting baseline') },
    { icon: <HeartPulse size={20} />, kind: 'formula', title: t('Track heart-rate response'), model: 'ACGIH · rolling trends',
      job: t('Report the 5-minute median and 20-minute trend; flag sustained heart rate above 180 minus age for 5 minutes.'),
      inp: [t('Clean readings for the model'), t('Age')].join(' · '), out: [t('Heart rate now'), t('Trend'), t('High for 5 min')].join(' · ') },
    { icon: <Clock size={20} />, kind: 'rules', title: t('Check recovery after work'), model: 'ACGIH · 1-minute recovery',
      job: t('After at least 5 minutes of work, check heart rate 1 minute into the break; above 120 bpm is slow recovery.'),
      inp: [t('Activity'), t('Heart rate')].join(' · '), out: t('Recovery after work') },
    { icon: <TriangleAlert size={20} />, kind: 'rules', title: t('Report body signs'), model: t('Device + supervisor reports'),
      job: t('Combine symptoms, heart-rate signs, skin-temperature trend and sensor confidence; heat-stroke symptoms are urgent.'),
      inp: [t('Symptoms'), t('Skin'), t('Sensor quality')].join(' · '), out: t('Body signs and confidence; values for medical staff only') },
  ]} />
}

function AcclimFlow() {
  const { t } = useT()
  return <AgentFlow title={t('How the Acclimatization agent works')} icon={<CalendarCheck size={18} />} color={SKY} stateKey="agent-flow-acclim" kinds={flowKinds(t)} steps={[
    { icon: <Flame size={20} />, kind: 'data', title: t('Count hot work days'), model: 'Exposure & Recovery daily summaries',
      job: t('Count a heat day after at least 60 minutes of work at NIOSH category 1 or higher; treat uncertain GPS gaps cautiously.'),
      inp: [t('Minutes in heat'), t('WBGT')].join(' · '), out: [t('Heat days (14 d)'), t('In a row')].join(' · ') },
    { icon: <CalendarCheck size={20} />, kind: 'data', title: t('Build the worker history'), model: t('60-day daily summaries + register'),
      job: t('Track recent heat days, gaps and absences alongside start date and past heat experience.'),
      inp: [t('Heat days (14 d)'), t('Worker registration')].join(' · '), out: [t('Heat days (14 d)'), t('In a row')].join(' · ') },
    { icon: <ChartColumn size={20} />, kind: 'rules', title: t('Set today’s build-up step'), model: 'NIOSH 2016 · 20% or 50% start',
      job: t('Use the gradual hot-work schedule: new workers start at 20%; experienced or returning workers start at 50%.'),
      inp: [t('Heat days (14 d)'), t('Worker registration')].join(' · '), out: [t('Hot work today'), t('Limit')].join(' · ') },
    { icon: <HeartPulse size={20} />, kind: 'formula', title: t('Check the body trend'), model: 'Physiology cleaned readings · matched work bands',
      job: t('Compare heart rate at similar heat and effort over days; flag a worsening trend when there is enough reliable data.'),
      inp: [t('Heart rate'), t('WBGT'), t('Effort')].join(' · '), out: [t('Heart rate'), t('Trend')].join(' · ') },
    { icon: <ShieldCheck size={20} />, kind: 'rules', title: t('Choose the heat limit'), model: 'NIOSH REL / RAL · ACGIH absence rules',
      job: t('After 7 heat days in a row (4 for experienced or returning workers), use REL; otherwise keep the stricter RAL.'),
      inp: [t('Heat-day run'), t('Experience'), t('Days away')].join(' · '), out: [t('Used to the heat?'), t('Limit'), t('Confidence')].join(' · ') },
  ]} />
}

function RiskFlow() {
  const { t } = useT()
  return <AgentFlow title={t('How the Risk Engine and the Instructions agent work')} icon={<Brain size={18} />} color={ORANGE} stateKey="agent-flow-risk" kinds={flowKinds(t)} steps={[
    { icon: <ListChecks size={20} />, kind: 'data', title: t('Gather agent results'), model: 'Worker agents + strain model',
      job: t('Bring together workload, exposure and recovery, body signs, acclimatization and the heat-strain model.'),
      inp: [t('Workload & Activity agent'), t('Exposure & Recovery agent'), t('Physiology agent'), t('Acclimatization agent')].join(' · '), out: t('Assessment inputs') },
    { icon: <Signal size={20} />, kind: 'rules', title: t('Check missing inputs'), model: t('Freshness + data-quality rules'),
      job: t('List missing or unreliable signals; uncertainty is shown and is never silently treated as safe.'),
      inp: [t('Wristband'), t('Heat here now'), t('Workload & Activity agent'), t('Acclimatization agent')].join(' · '), out: [t('Missing inputs'), t('Confidence')].join(' · ') },
    { icon: <Thermometer size={20} />, kind: 'formula', title: t('Calculate the heat limit'), model: 'NIOSH 2016 · REL or RAL',
      job: t('Choose REL or RAL from acclimatization, use effort and clothing, then compare with WBGT at the worker.'),
      inp: [t('Effort'), t('Acclimatization agent'), t('WBGT'), t('Clothing')].join(' · '), out: [t('Heat limit'), t('Heat vs limit')].join(' · ') },
    { icon: <TriangleAlert size={20} />, kind: 'rules', title: t('Score risk factors'), model: 'NIOSH · ACGIH · ISO 7933 · site rules',
      job: t('Score heat, rest, body signs, acclimatization and site rules from 0 to 3, with reasons for each factor.'),
      inp: [t('Exposure & Recovery agent'), t('Physiology agent'), t('Heat rules')].join(' · '), out: [t('Main reason'), t('Level')].join(' · ') },
    { icon: <Brain size={20} />, kind: 'rules', title: t('Choose the overall level'), model: 'Highest factor wins',
      job: t('Use the highest factor as the worker’s level; the result never drops below the heat-strain model, and emergency symptoms stay urgent.'),
      inp: t('All scored factors'), out: [t('Level'), t('Main reason'), t('Confidence')].join(' · ') },
    { icon: <MessageSquareText size={20} />, kind: 'rules', title: t('Send and escalate the instruction'), model: t('Instructions agent · worker + supervisor'),
      job: t('Send one worker instruction and prioritized supervisor actions; Urgent alerts the first aider and site manager (plus emergency services for heat-stroke signs), while an unanswered Act escalates after 10 minutes.'),
      inp: [t('Level'), t('Main reason'), t('Cool rest this hour')].join(' · '), out: [t('Instruction now'), t('Supervisor'), t('Escalation')].join(' · ') },
  ]} />
}

function Pattern({ p, state }: { p: NonNullable<ExposureDetail['pattern']>; state: (s: string) => string }) {
  const total = p.reduce((s, b) => s + b.minutes, 0) || 1
  return (
    <div className="grid gap-1.5" dir="ltr">
      <div className="flex h-9 overflow-hidden rounded-lg">
        {p.map((b, i) => (
          <span key={i} title={`${hhmm(b.start)}–${hhmm(b.end)} · ${state(b.state)} · ${b.minutes} min${b.wbgt_mean != null ? ` · WBGT ${b.wbgt_mean.toFixed(1)} °C` : ''}`}
            className="h-full border-0 border-e border-solid border-bg/60" style={{ width: `${(100 * b.minutes) / total}%`, background: STATE_C[b.state] }} />
        ))}
      </div>
      <div className="flex justify-between text-cap text-mute"><span>{hhmm(p[0].start)}</span><span>{hhmm(p[p.length - 1].end)}</span></div>
    </div>
  )
}

// ---------------------------------------------------------------- Heat-strain model
export function StrainPage({ a }: { a: Analysis }) {
  const { t, lang } = useT()
  const { rows, w, sel, setSel, loading, medical } = useWorkers(a)
  const lvl = (n?: number) => [t('Normal'), t('Body heating up'), t('Too hot: stop')][n ?? 0] ?? '–'
  const m = (r: WorkerRow) => r.measurements
  const coreMax = rows.reduce<WorkerRow | null>((b, r) => (m(r) && (!b || m(r)!.coreC > m(b)!.coreC) ? r : b), null)
  const psiMax = rows.reduce<WorkerRow | null>((b, r) => (m(r) && (!b || m(r)!.psi > m(b)!.psi) ? r : b), null)
  const cols: Col<WorkerRow>[] = [
    { key: 'lv', label: t('Strain level'), cell: (r) => <Pill c={lvColor(r.strainLevel ?? 0)}>{lvl(r.strainLevel)}</Pill> },
    { key: 'core', label: t('Core now'), align: 'end', cell: (r) => medical ? (m(r) ? `${m(r)!.coreC.toFixed(2)} °C` : '–') : <MedOnly /> },
    { key: 'c15', label: t('Core in 15 min'), align: 'end', cell: (r) => medical ? (m(r)?.core15C != null ? `${m(r)!.core15C!.toFixed(2)} °C` : '–') : <MedOnly /> },
    { key: 'psi', label: 'PSI', align: 'end', cell: (r) => medical ? (m(r) ? m(r)!.psi.toFixed(1) : '–') : <MedOnly /> },
    { key: 'why', label: t('Body strain reason'), cell: (r) => <small>{(r.reasonKeys ?? []).map((k) => tr(lang, `r.${k}`)).join(', ') || '–'}</small> },
  ]
  const shown = medical ? cols : cols.filter((c) => !['core', 'c15', 'psi'].includes(c.key))
  const rawTrend = useMemo(() => (medical ? (w?.measurements?.trend ?? []) : []), [medical, w])
  const trend = useMemo(() => {
    const observed = rawTrend.map((p) => ({ x: Date.parse(p.t), core: p.core }))
      .filter((p): p is { x: number; core: number } => Number.isFinite(p.x) && typeof p.core === 'number' && Number.isFinite(p.core))
      .sort((x, y) => x.x - y.x)
    if (!observed.length) return []
    const forecasts = new Map<number, number>()
    for (const p of rawTrend) {
      const x = Date.parse(p.t) + 15 * 60_000
      if (Number.isFinite(x) && p.forecast15 != null) forecasts.set(x, p.forecast15)
    }
    const times = [...new Set([...observed.map((p) => p.x), ...forecasts.keys()])].sort((x, y) => x - y)
    let right = 0
    return times.map((x) => {
      while (right < observed.length && observed[right].x < x) right++
      let core: number | null = null
      if (right < observed.length && observed[right].x === x) core = observed[right].core
      else if (right > 0 && right < observed.length) {
        const left = observed[right - 1], next = observed[right]
        const portion = (x - left.x) / (next.x - left.x)
        core = left.core + (next.core - left.core) * portion
      }
      return { x, core, forecast: forecasts.get(x) ?? null }
    })
  }, [rawTrend])
  const forecastCount = trend.filter((p) => p.forecast != null).length
  return (
    <Layout
      intro={<StrainFlow />}
      kpis={<>
        <Kpi icon={<HeartPulse size={32} />} color={ORANGE} label={t('Body heating up')} value={rows.filter((r) => (r.strainLevel ?? 0) >= 1).length} unit={` / ${rows.length}`} />
        <Kpi icon={<TriangleAlert size={32} />} color={RED} label={t('Too hot: stop')} value={rows.filter((r) => (r.strainLevel ?? 0) >= 2).length} />
        {medical ? <>
          <Kpi icon={<Thermometer size={32} />} color={RED} label={t('Highest core now')} value={coreMax ? coreMax.measurements!.coreC.toFixed(1) : '–'} unit={coreMax ? ' °C' : undefined} sub={coreMax?.name ?? undefined} />
          <Kpi icon={<Gauge size={32} />} color={VIOLET} label={t('Highest strain index (PSI)')} value={psiMax ? psiMax.measurements!.psi.toFixed(1) : '–'} sub={t('7 or more is high strain')} />
        </> : <Kpi icon={<Clock size={32} />} color={VIOLET} label={t('Limit expected within 15 min')} value={rows.filter((r) => r.reasonKeys?.includes('forecast_limit')).length} />}
      </>}
      table={<Card title={t('Workers: body heat')} icon={<HeartPulse size={18} />}>
        {loading ? <Empty>{t('Loading…')}</Empty> : <WorkerTable aid={a.id} rows={rows} cols={shown} worker={(r) => r} sel={sel} onSel={setSel} empty={t('No wristband data yet.')} />}
      </Card>}
      detail={<Card title={w ? w.name ?? w.id : t('Selected worker')} icon={<UserRound size={18} />}>
        {!w ? <Empty>{t('No wristband data yet.')}</Empty> : <CrewCard w={w} showPrivacyNote={false} />}
      </Card>}
      extraPosition="below"
      extra={<Card title={w ? t('{w}: core estimate and forecast', { w: w.name ?? w.id }) : t('Core estimate and forecast')} icon={<Thermometer size={18} />}>
        {!w ? <Empty>{t('No wristband data yet.')}</Empty> : !medical ? <LockedChart two note={t('Core temperature and its 15-minute forecast are health data.')} /> : !trend.length ? <Empty>{t('No reading yet.')}</Empty> : (
          <div className="grid gap-1.5">
            <ResponsiveContainer width="100%" height={230}>
              <LineChart data={trend} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                <XAxis dataKey="x" type="number" scale="time" domain={['dataMin', 'dataMax']} tick={axis}
                  tickFormatter={(x: number) => new Date(x).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                  interval="preserveStartEnd" axisLine={false} tickLine={false} />
                <YAxis tick={axis} domain={[36.5, 39.5]} axisLine={false} tickLine={false} />
                <Tooltip contentStyle={tip}
                  labelFormatter={(x) => new Date(Number(x)).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                  formatter={(v, name) => [typeof v === 'number' ? `${v.toFixed(2)} °C` : '–', name]} />
                <ReferenceLine y={38.5} stroke={RED} strokeDasharray="4 3" label={{ value: t('limit 38.5 °C'), fill: RED, fontSize: 10, position: 'insideTopRight' }} />
                <ReferenceLine y={38} stroke={ORANGE} strokeDasharray="4 3" label={{ value: t('not used to heat 38.0 °C'), fill: ORANGE, fontSize: 10, position: 'insideBottomRight' }} />
                <Line type="monotone" dataKey="core" name={t('Estimated core temperature')} stroke={SKY} strokeWidth={2.5} dot={false} />
                <Line type="monotone" dataKey="forecast" name={t('15-minute forecast')} stroke={VIOLET} strokeWidth={2} strokeDasharray="5 4"
                  dot={forecastCount === 1 ? { r: 4, fill: VIOLET, stroke: VIOLET } : false} />
              </LineChart>
            </ResponsiveContainer>
            <div className="flex flex-wrap justify-center gap-x-5 gap-y-1 text-cap">
              <span className="flex items-center gap-1.5"><i className="h-0.5 w-4" style={{ background: SKY }} />{t('Estimated core temperature')}</span>
              <span className="flex items-center gap-1.5"><i className="h-0.5 w-4" style={{ background: VIOLET }} />{t('15-minute forecast')}</span>
            </div>
            <p className="m-0 text-cap text-mute">{forecastCount > 1
              ? t('Past forecasts are shifted 15 minutes to their target time and compared with the later core estimate. On site, core temperature is estimated from wristband data, not measured directly.')
              : forecastCount === 1
                ? t('The latest forecast is shown 15 minutes ahead. A later estimate will appear after new readings; on site, core temperature is estimated from wristband data, not measured directly.')
                : t('No 15-minute forecast history is available for this worker yet.')}</p>
            <p className="m-0 text-cap text-mute">{t('Held-out PROSPIE validation against measured core: 0.31 °C RMSE with site inputs; 0.32 °C with wristband inputs alone.')}</p>
          </div>
        )}
      </Card>} />
  )
}

// ---------------------------------------------------------------- Agent 3: Physiology
export function PhysiologyPage({ a }: { a: Analysis }) {
  const { t, lang } = useT()
  const { rows, w, sel, setSel, loading, medical, measures } = useWorkers(a)
  const p = (r: WorkerRow) => r.physio
  const q = (r: WorkerRow) => r.physio?.quality ?? (r.quality ? { status: r.quality.status as 'good', confidence: r.quality.confidence, flags: r.quality.flags } : undefined)
  const qc = (s?: string) => (s === 'good' ? GREEN : s === 'fair' ? ORANGE : s === 'poor' ? RED : '#64748b')
  const cols: Col<WorkerRow>[] = [
    { key: 'sig', label: t('Signal'), cell: (r) => <span className="flex items-center gap-1.5"><Wifi size={14} style={{ color: r.signal === 'lost' ? RED : GREEN }} />{r.signal === 'lost' ? t('No signal') : t('Connected')}{r.battery != null && <small className="text-mute">· {Math.round(r.battery)}%</small>}</span> },
    { key: 'q', label: t('Sensor quality'), cell: (r) => q(r) ? <Pill c={qc(q(r)!.status)} solid={false}>{tr(lang, `q.${q(r)!.status}`)} {Math.round(q(r)!.confidence * 100)}%</Pill> : '–' },
    { key: 'hr', label: t('Heart rate'), align: 'end', cell: (r) => medical ? (p(r)?.heart_rate.now != null ? <span>{Math.round(p(r)!.heart_rate.now!)} bpm <small className="text-mute">{tr(lang, `b.${p(r)!.heart_rate.trend ?? 'unknown'}`)}</small></span> : '–') : <MedOnly /> },
    { key: 'sus', label: t('High for 5 min'), align: 'center', cell: (r) => medical ? (p(r)?.heart_rate.sustained_above_limit ? <Pill c={RED}>{t('Yes')}</Pill> : t('No')) : <MedOnly /> },
    { key: 'rec', label: t('Recovery after work'), align: 'end', cell: (r) => medical ? (p(r)?.recovery.last?.hr1 != null ? <span style={{ color: p(r)!.recovery.last!.status === 'slow' ? RED : undefined }}>{p(r)!.recovery.last!.hr1} bpm</span> : '–') : <MedOnly /> },
    { key: 'skin', label: t('Skin'), align: 'end', cell: (r) => medical ? (p(r)?.skin?.now != null ? `${p(r)!.skin!.now!.toFixed(1)} °C` : '–') : <MedOnly /> },
  ]
  const shown = medical ? cols : cols.filter((c) => !['hr', 'sus', 'rec', 'skin'].includes(c.key))
  const hr = w?.measurements?.trend?.map((x) => ({ t: x.t.slice(11, 16), hr: x.hr, skin: x.skin ?? null })) ?? []
  return (
    <Layout
      intro={<PhysiologyFlow />}
      kpis={<>
        <Kpi icon={<Signal size={32} />} color={GREEN} label={t('Wristbands connected')} value={rows.filter((r) => r.signal !== 'lost').length} unit={` / ${rows.length}`} />
        <Kpi icon={<BatteryMedium size={32} />} color={ORANGE} label={t('Sensor quality poor')} value={rows.filter((r) => q(r)?.status === 'poor').length} />
        {medical && <Kpi icon={<HeartPulse size={32} />} color={RED} label={t('High heart rate for 5 min')} value={rows.filter((r) => p(r)?.heart_rate.sustained_above_limit).length} />}
        <Kpi icon={<TriangleAlert size={32} />} color={RED} label={t('Symptoms reported today')} value={measures ? measures.symptoms : '…'} />
      </>}
      table={<Card title={t('Workers: body signs')} icon={<Activity size={18} />}>
        {loading ? <Empty>{t('Loading…')}</Empty> : <WorkerTable aid={a.id} rows={rows} cols={shown} worker={(r) => r} sel={sel} onSel={setSel} empty={t('No wristband data yet.')} />}
      </Card>}
      detail={<Card title={w ? (medical ? t('{w}: heart rate', { w: w.name ?? w.id }) : w.name ?? w.id) : t('Heart rate')} icon={medical ? <HeartPulse size={18} /> : <UserRound size={18} />}>
        {!w ? <Empty>{t('No wristband data yet.')}</Empty> : !medical ? <>
          <CrewCard w={w} />
          {q(w)?.flags.length ? <p className="m-0 mt-2 text-meta">{t('Sensor notes')}: {q(w)!.flags.join(', ')}</p> : null}
        </> : !hr.length ? <Empty>{t('No reading yet.')}</Empty> : <>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={hr} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
              <XAxis dataKey="t" tick={axis} interval="preserveStartEnd" axisLine={false} tickLine={false} />
              <YAxis tick={axis} domain={['auto', 'auto']} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={tip} />
              {w.physio?.heart_rate.baseline != null && <ReferenceLine y={w.physio.heart_rate.baseline} stroke={GREEN} strokeDasharray="4 3" label={{ value: t('resting'), fill: GREEN, fontSize: 10, position: 'insideBottomRight' }} />}
              <Line type="monotone" dataKey="hr" name={t('Heart rate')} stroke={RED} strokeWidth={2.5} dot={false} />
            </LineChart>
          </ResponsiveContainer>
          {q(w)?.flags.length ? <p className="m-0 text-meta">{t('Sensor notes')}: {q(w)!.flags.join(', ')}</p> : null}
        </>}
      </Card>} />
  )
}
const PINK_ = '#ec4899'

// ---------------------------------------------------------------- Agent 4: Acclimatization
export function AcclimPage({ a }: { a: Analysis }) {
  const { t, lang } = useT()
  const { rows, w, sel, setSel, loading } = useWorkers(a)
  const [det, setDet] = useState<Record<string, AcclimDetail> | null>(null)
  useEffect(() => { api.acclimatization(a.id).then((x) => setDet(x.workers), () => setDet({})) }, [a.id])
  const ac = (r: WorkerRow) => r.acclim
  const left = rows.filter((r) => ac(r)?.today).reduce<WorkerRow | null>((b, r) => (!b || ac(r)!.today!.left_min < ac(b)!.today!.left_min ? r : b), null)
  const stColor = (s?: string) => (s === 'acclimatized' ? GREEN : s === 'acclimatizing' || s === 'losing' ? ORANGE : s === 'unknown' ? '#64748b' : '#f97316')
  const cols: Col<WorkerRow>[] = [
    { key: 'st', label: t('Used to the heat?'), cell: (r) => ac(r) ? <Pill c={stColor(ac(r)!.status)}>{tr(lang, `ac.${ac(r)!.status}`)}</Pill> : '–' },
    { key: 'lim', label: t('Limit'), align: 'center', cell: (r) => ac(r) ? <Pill c={ac(r)!.limit === 'REL' ? GREEN : ORANGE} solid={false}>{ac(r)!.limit}</Pill> : '–' },
    { key: 'hd', label: t('Heat days (14 d)'), align: 'end', cell: (r) => ac(r)?.heatDays14 ?? '–' },
    { key: 'run', label: t('In a row'), align: 'end', cell: (r) => ac(r)?.runDays ?? '–' },
    { key: 'today', label: t('Hot work today'), width: '190px', cell: (r) => ac(r)?.today ? (
      <span className="grid gap-1"><small>{ac(r)!.today!.over ? <b style={{ color: RED }}>{t('Over today\'s step')}</b> : t('Day {d} of {n}: {l} min left', { d: ac(r)!.today!.day, n: ac(r)!.today!.of, l: ac(r)!.today!.left_min })}</small>
        <Bar v={ac(r)!.today!.used_min} of={ac(r)!.today!.allowed_min} c={ac(r)!.today!.over ? RED : SKY} /></span>) : <small className="text-mute">{t('No daily limit')}</small> },
  ]
  const hist = w ? det?.[w.id]?.history?.heat_min_by_day : undefined
  const days = hist ? Object.entries(hist).sort(([x], [y]) => x.localeCompare(y)).slice(-14).map(([d, m]) => ({ d: d.slice(5), m })) : []
  return (
    <Layout
      intro={<AcclimFlow />}
      kpis={<>
        <Kpi icon={<CalendarCheck size={32} />} color={GREEN} label={t('Used to the heat')} value={rows.filter((r) => ac(r)?.acclimatized).length} unit={` / ${rows.length}`} />
        <Kpi icon={<ShieldCheck size={32} />} color={ORANGE} label={t('Stricter limit (RAL)')} value={rows.filter((r) => ac(r)?.limit === 'RAL').length} />
        <Kpi icon={<TriangleAlert size={32} />} color={RED} label={t('Over today\'s step')} value={rows.filter((r) => ac(r)?.today?.over).length} />
        <Kpi icon={<Clock size={32} />} color={SKY} label={t('Least hot work left today')} value={left?.acclim?.today ? hm(left.acclim.today.left_min) : '–'} sub={left ? left.name ?? left.id : undefined} />
      </>}
      table={<Card title={t('Workers: getting used to the heat')} icon={<Users size={18} />}>
        {loading ? <Empty>{t('Loading…')}</Empty> : <WorkerTable aid={a.id} rows={rows} cols={cols} worker={(r) => r} sel={sel} onSel={setSel} empty={t('No wristband data yet.')} />}
      </Card>}
      detail={<Card title={w ? t('{w}: minutes in heat per day', { w: w.name ?? w.id }) : t('Minutes in heat per day')} icon={<ChartColumn size={18} />}>
        {!w ? <Empty>{t('No wristband data yet.')}</Empty> : !days.length ? <Empty>{det ? t('No heat day recorded yet.') : t('Loading…')}</Empty> : <>
          <ResponsiveContainer width="100%" height={190}>
            <BarChart data={days} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
              <XAxis dataKey="d" tick={axis} axisLine={false} tickLine={false} />
              <YAxis tick={axis} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={tip} formatter={(v: number) => `${v} min`} />
              <ReferenceLine y={60} stroke={ORANGE} strokeDasharray="4 3" label={{ value: t('heat day: 60 min'), fill: ORANGE, fontSize: 10, position: 'insideTopRight' }} />
              <RBar dataKey="m" name={t('Minutes in heat')} fill={SKY} radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          {w.acclim?.today && <Field label={t('Today')}>{t('Day {d} of {n}: {a} min allowed, {u} used', { d: w.acclim.today.day, n: w.acclim.today.of, a: w.acclim.today.allowed_min, u: w.acclim.today.used_min })}</Field>}
        </>}
      </Card>} />
  )
}

// ---------------------------------------------------------------- Central heat-risk engine
export function RiskPage({ a, embedded, onOpen }: { a: Analysis; embedded?: boolean; onOpen?: (id: string) => void }) {   // embedded: under the crew board
  const { t, lang } = useT()
  const all = useWorkers(a)
  const { sel, setSel, loading } = all
  // under the crew board: only the workers in alert (Slow down and up, or no signal)
  const rows = embedded ? all.rows.filter((r) => r.signal !== 'off' && (r.level >= 1 || r.signal === 'lost')) : all.rows
  const w = embedded && all.w && !rows.includes(all.w) ? rows[0] : all.w
  const as = (r: WorkerRow) => r.assessment
  const fmt = (params: Record<string, unknown>) => Object.fromEntries(Object.entries(params).map(([k, v]) => [k, Array.isArray(v) ? v.join(', ') : v as string | number]))
  const cols: Col<WorkerRow>[] = [
    { key: 'lv', label: t('Level'), cell: (r) => <Pill c={lvColor(r.level)}>{tr(lang, `level.${r.level}`)}</Pill> },
    { key: 'lim', label: t('Heat limit'), cell: (r) => as(r) ? <span>{as(r)!.limit.kind} <b>{as(r)!.limit.wbgt.toFixed(1)} °C</b> <small className="text-mute">{t('at {m} W', { m: as(r)!.limit.metabolic_w })}</small></span> : '–' },
    { key: 'mg', label: t('Heat vs limit'), align: 'end', cell: (r) => { const n = as(r)?.niosh; if (n?.margin_c == null) return '–'; const over = !n.below; return <b style={{ color: over ? RED : n.close_to_limit ? ORANGE : GREEN }}>{over ? '+' : '−'}{Math.abs(n.margin_c).toFixed(1)} °C</b> } },
    { key: 'why', label: t('Main reason'), cell: (r) => { const f = as(r)?.factors.filter((x) => x.severity >= 1).sort((x, y) => y.severity - x.severity)[0]; return f ? <small>{tr(lang, `f.${f.code}`, fmt(f.params))}</small> : <small className="text-mute">–</small> } },
    { key: 'miss', label: t('Missing inputs'), align: 'center', cell: (r) => as(r)?.missing.length ? <Pill c={ORANGE} solid={false}>{as(r)!.missing.length}</Pill> : <span className="text-mute">0</span> },
  ]
  if (embedded) {   // under the crew board: what each worker in alert must do, their state and wristband, then the reasons
    const keep = cols.filter((c) => c.key !== 'lim' && c.key !== 'miss')
    keep.splice(1, 0,
      { key: 'ins', label: t('Instruction'), cell: (r) => <small className="font-semibold">{instructionShort(r, lang) ?? '–'}</small> },
      { key: 'now', label: t('Now'), cell: (r) => <span className="grid justify-items-start gap-1"><BreakStatus w={r} short />{scheduleText(t, r.schedule) ? <small>{scheduleText(t, r.schedule)}</small> : r.plan?.compliance ? null : <small>–</small>}</span> },
      { key: 'wl', label: t('Workload'), cell: (r) => <WorkloadChip w={r.workload} small /> },
      { key: 'band', label: t('Wristband'), cell: (r) => <small className="whitespace-nowrap">{r.signal === 'lost' ? <span className="text-bad">{tr(lang, 'noSignal')}</span>
        : `${r.device ?? r.id}${r.battery != null ? ` · ${Math.round(r.battery)} %` : ''}`}</small> })
    if (onOpen) keep.push({ key: 'open', label: '', cell: (r) => <button className="small" onClick={(e) => { e.stopPropagation(); onOpen(r.id) }}>{t('Worker page')}</button> })
    cols.splice(0, cols.length, ...keep)
  }
  const counts = [0, 1, 2, 3].map((l) => rows.filter((r) => (l === 3 ? r.level >= 3 : r.level === l)).length)
  const fs = w?.assessment?.factors.slice().sort((x, y) => y.severity - x.severity) ?? []
  const n = w?.assessment?.niosh
  return (
    <Layout embedded={embedded}
      intro={<RiskFlow />}
      kpis={<>
        {counts.map((c, l) => <Kpi key={l} icon={<TriangleAlert size={30} />} color={lvColor(l)} label={tr(lang, `level.${l}`)} value={c} />)}
        <Kpi icon={<Signal size={30} />} color="#64748b" label={t('Missing inputs')} value={rows.filter((r) => as(r)?.missing.length).length} sub={t('treated with caution, never as "fine"')} />
      </>}
      table={<Card title={t('Workers: level and reasons')} icon={<Brain size={18} />}>
        {loading ? <Empty>{t('Loading…')}</Empty> : <WorkerTable aid={a.id} rows={rows} cols={cols} worker={(r) => r} sel={sel} onSel={setSel} empty={t('No wristband data yet.')} />}
      </Card>}
      detail={<Card title={w ? t('{w}: why this level', { w: w.name ?? w.id }) : t('Why this level')} icon={<ListChecks size={18} />}>
        {!w?.assessment ? <Empty>{t('No wristband data yet.')}</Empty> : <>
          <ul className="m-0 mb-2 grid list-none gap-1.5 p-0">
            {fs.filter((f) => f.severity >= 1 || f.params.supervisorOnly).slice(0, 6).map((f, i) => (
              <li key={i} className="grid grid-cols-[1fr_auto] items-center gap-2 text-meta">
                <span>{tr(lang, `f.${f.code}`, fmt(f.params))}{f.params.supervisorOnly ? <small className="text-mute"> · {t('supervisor only')}</small> : null}</span>
                <span className="flex gap-0.5">{[1, 2, 3].map((k) => <i key={k} className="h-2.5 w-4 rounded-sm" style={{ background: f.severity >= k ? lvColor(f.severity) : 'var(--card-2)' }} />)}</span>
              </li>
            ))}
            {!fs.some((f) => f.severity >= 1) && <Empty>{t('No reason for an alert now.')}</Empty>}
          </ul>
          {n && <>
            <Field label={t('Limit')}>{`${n.limit_type} ${n.limit_c} °C`}</Field>
            <Field label={t('Effort')}>{`${n.metabolic_w} W${n.m_rel_err != null ? ` ±${Math.round(n.m_rel_err * 100)} %` : ''}`}</Field>
            <Field label={t('Heat counted (WBGT + clothing)')}>{n.wbgt_eff_c != null ? `${n.wbgt_eff_c} °C (+${n.cav_c})` : '–'}</Field>
            <Field label={t('Heat vs limit')}>{n.margin_c != null ? `${n.below ? '−' : '+'}${Math.abs(n.margin_c).toFixed(1)} °C${n.close_to_limit ? ` · ${tr(lang, 'ni.close')}` : ''}` : '–'}</Field>
          </>}
          <Field label={t('Missing inputs')}>{w.assessment.missing.length ? w.assessment.missing.map((m) => missingText(m, t)).join(', ') : t('none')}</Field>
          <Field label={t('Confidence')}>{`${Math.round(w.assessment.confidence * 100)} %`}</Field>
        </>}
      </Card>}
      extra={<Card title={t('Levels over the shift')} icon={<ChartColumn size={18} />}>
        <LevelsChart rows={rows} />
      </Card>} />
  )
}

/** How many workers at each level, hour by hour (the crew's level history). */
function LevelsChart({ rows }: { rows: WorkerRow[] }) {
  const { lang } = useT()
  const byT = new Map<string, number[]>()
  for (const r of rows) for (const s of r.series) {
    const k = s.t.slice(11, 16)
    const c = byT.get(k) ?? [0, 0, 0, 0]
    c[Math.min(3, s.level)]++
    byT.set(k, c)
  }
  const d = [...byT.entries()].sort(([x], [y]) => x.localeCompare(y)).map(([k, c]) => ({ t: k, l0: c[0], l1: c[1], l2: c[2], l3: c[3] }))
  if (!d.length) return <Empty>{tr(lang, 'level.0')}</Empty>
  return (
    <ResponsiveContainer width="100%" height={170}>
      <AreaChart data={d} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
        <XAxis dataKey="t" tick={axis} interval="preserveStartEnd" axisLine={false} tickLine={false} />
        <YAxis tick={axis} allowDecimals={false} axisLine={false} tickLine={false} />
        <Tooltip contentStyle={tip} />
        {[0, 1, 2, 3].map((l) => <Area key={l} type="stepAfter" stackId="1" dataKey={`l${l}`} name={tr(lang, `level.${l}`)} stroke={lvColor(l)} fill={lvColor(l)} fillOpacity={0.85} />)}
      </AreaChart>
    </ResponsiveContainer>
  )
}

export const AGENT_PAGES: Partial<Record<Page, (p: { a: Analysis }) => JSX.Element>> = {
  workload: WorkloadPage, exposure: ExposurePage, strain: StrainPage, physiology: PhysiologyPage, acclim: AcclimPage, risk: RiskPage,
  analytics: AnalyticsPage,
}
