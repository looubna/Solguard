import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { BedDouble, Dumbbell, HeartPulse, Sun, UserCheck, UserRound, Watch } from 'lucide-react'
import { useAccount } from './account'
import { api, type Analysis, type WorkerRow } from './api'
import { BreakStatus, instructionText } from './Assessment'
import { useCrew } from './hooks'
import { isWorkerLang, t as tr, WORKER_LANGS, type WorkerLang } from './i18n'
import { Card, Empty, lvColor, Pill, type Col, WorkerTable } from './kit'
import { useT } from './lang'
import { BlurCell, MedicalOverlay } from './MedicalLock'
import { deviceMessage } from './Assessment'
import { WatchFace } from './WristScreen'

type Factor = NonNullable<WorkerRow['assessment']>['factors'][number]

/** Analytics: why each worker got their instruction, in the words of a construction site. Five plain questions (effort,
 * heat, breaks, used to the heat, body), each with its answer and whether it pushed towards stopping; then the decision,
 * the instruction to the supervisor and the message on the worker's wristband. Body values: medical staff only. */
export function AnalyticsPage({ a }: { a: Analysis }) {
  const { t, lang } = useT()
  const { can } = useAccount()
  const medical = can('health', a.id)
  const crew = useCrew(a.id, medical)
  const rows = useMemo(() => [...(crew.data?.workers ?? []).filter((w) => w.signal !== 'off')]
    .sort((x, y) => y.level - x.level || (x.name ?? x.id).localeCompare(y.name ?? y.id)), [crew.data])
  const [sel, setSel] = useState<string | null>(null)
  const w = rows.find((r) => r.id === sel) ?? rows[0]
  const cols: Col<WorkerRow>[] = [
    { key: 'lv', label: t('Decision now'), cell: (r) => <Pill c={lvColor(r.level)}>{tr(lang, `level.${Math.min(3, r.level)}`)}</Pill> },
  ]
  return (
    <div className="sg-enter grid min-h-0 flex-1 content-start gap-2.5 overflow-auto bg-bg p-2.5">
      <div className="grid grid-cols-[minmax(260px,1fr)_minmax(0,2.4fr)] items-start gap-2.5 max-[1100px]:grid-cols-1">
        <Card title={t('Workers')} icon={<UserRound size={18} />}>
          {crew.data === undefined ? <Empty>{t('Loading…')}</Empty>
            : <WorkerTable aid={a.id} rows={rows} cols={cols} worker={(r) => r} sel={w?.id ?? null} onSel={setSel} empty={t('No wristband data yet.')} />}
        </Card>
        {w ? <WhyCard aid={a.id} w={w} medical={medical} /> : <Card title={t('Why this instruction?')} icon={<UserRound size={18} />}><Empty>{t('No wristband data yet.')}</Empty></Card>}
      </div>
    </div>
  )
}

const WORK_EXAMPLE: Record<string, string> = {
  rest: 'resting', light: 'light work, like checking or measuring', moderate: 'normal work, like fixing formwork or tying rebar',
  heavy: 'heavy work, like carrying blocks or shovelling', very_heavy: 'very heavy work, like digging fast or lifting heavy loads',
}
const HOW_SEEN: Record<string, string> = { camera: 'seen by a site camera', register: 'from the job written in the register' }

function WhyCard({ aid, w, medical }: { aid: string; w: WorkerRow; medical: boolean }) {
  const { t, lang } = useT()
  const fs = (w.assessment?.factors ?? []).filter((f) => f.severity >= 1)
  const fmt = (p: Record<string, unknown>) => Object.fromEntries(Object.entries(p).map(([k, v]) => [k, Array.isArray(v) ? v.join(', ') : v as string | number]))
  const said = (f: Factor) => tr(lang, `f.${f.code}`, fmt(f.params))
  const pick = (test: (f: Factor) => boolean) => fs.filter(test)
  const used = new Set<Factor>()
  const take = (test: (f: Factor) => boolean) => { const r = pick((f) => !used.has(f) && test(f)); r.forEach((f) => used.add(f)); return r }
  const heatF = take((f) => ['heat_above_limit', 'resting_in_heat'].includes(f.code))
  const breakF = take((f) => f.agent === 'exposure' || f.agent === 'site_rules')
  const effortF = take((f) => f.agent === 'workload')
  const acclimF = take((f) => f.agent === 'acclimatization')
  const bodyF = take((f) => f.agent === 'physiological')
  const otherF = fs.filter((f) => !used.has(f))

  const wl = w.workload, ex = w.exposure, lim = w.assessment?.limit, wr = w.assessment?.workRest, ac = w.acclim, m = w.measurements
  const cls = wl?.class ?? lim?.workload ?? null
  const cap = (x: string) => x.charAt(0).toUpperCase() + x.slice(1)
  const effort = cap(cls ? t(WORK_EXAMPLE[cls] ?? cls) : t('not known yet'))
  const seen = wl?.mMethod === 'wrist_model' ? t('measured from the movement of the wristband') : wl?.source ? t(HOW_SEEN[wl.source]) : null
  const over = ex?.wbgt != null && lim?.wbgt != null ? ex.wbgt - lim.wbgt : null
  const strain = w.strainLevel ?? 0
  const lvl = Math.min(3, w.assessment?.level ?? w.level)
  const toSup = instructionText(w, lang)
  const dl: WorkerLang = isWorkerLang(w.lang) ? (w.lang as WorkerLang) : lang
  const dlName = WORKER_LANGS.find((l) => l.id === dl)?.name ?? dl

  return (
    <Card title={t('Why {w} got this instruction', { w: w.name ?? w.id })} icon={<UserRound size={18} />}>
      <div className="grid gap-2">
        <Question n={1} icon={<Dumbbell size={18} />} q={t('How hard is the work?')} problems={effortF.map(said)}
          a={<>{effort}</>} note={seen ?? undefined} />
        <Question n={2} icon={<Sun size={18} />} q={t('How hot is it where the worker is?')} problems={heatF.map(said)}
          a={ex?.wbgt != null ? <>{t('Heat level here: {h} °C', { h: ex.wbgt.toFixed(1) })}{lim?.wbgt != null && <> · {t('safe limit for this worker: {l} °C', { l: lim.wbgt.toFixed(1) })}</>}
            {over != null && <b style={{ color: over > 0 ? lvColor(2) : lvColor(0) }}> · {over > 0 ? t('{d} °C too hot', { d: over.toFixed(1) }) : t('within the safe limit')}</b>}</> : t('Not known yet: no position or heat map.')}
          info={over != null && over > 0 && !heatF.length ? t('Too hot to work without stopping: this is why breaks are needed (question 3).') : undefined}
          note={t('The heat level counts sun, air temperature, humidity and wind together. The safe limit is lower for harder work, for workers not used to the heat and for heavy clothes.')} />
        <Question n={3} icon={<BedDouble size={18} />} q={t('Has the worker had enough breaks?')} problems={breakF.map(said)}
          a={wr ? <>{t('Worked {w} min this hour; at this heat and effort the most is {a} min, then {r} min rest in the shade.', { w: wr.workedMin, a: wr.workMin, r: wr.restMin })}
            {ex && <> {t('Cool break taken this hour: {d} min.', { d: ex.restDone })}</>}</>
            : ex ? (ex.restRequired ? t('Cool break taken this hour: {d} of {r} min needed.', { d: ex.restDone, r: ex.restRequired }) : t('No break needed yet.')) : t('Not known yet.')} />
        <Question n={4} icon={<UserCheck size={18} />} q={t('Is the worker used to the heat?')} problems={acclimF.map(said)}
          a={ac ? (ac.acclimatized ? t('Yes: has worked in this heat for at least a week.')
            : <>{t('Not yet: new to this heat or back after time away.')}{ac.today && <> {t('Day {d} of {n} of getting used to it.', { d: ac.today.day, n: ac.today.of })}</>}</>) : t('Not known yet.')}
          info={ac && !ac.acclimatized && !acclimF.length ? t('Already counted: the lower safe limit in question 2 is used for this worker.') : undefined}
          note={t('Workers not used to the heat get a lower safe limit and shorter work time for their first days.')} />
        <Question n={5} icon={<HeartPulse size={18} />} q={t('How is the body coping?')} problems={bodyF.map(said)}
          a={<>{[t('Coping normally'), t('Body heating up'), t('Too hot: must stop')][Math.min(2, strain)]}
            {medical && m ? <> · {t('body temperature {c} °C (stop at 38.5), heart rate {h} per minute', { c: m.coreC.toFixed(1), h: m.hr })}</>
              : <> · {t('body temperature')} <BlurCell w={4} /> · {t('heart rate')} <BlurCell w={3} /></>}</>}
          note={t('Read from the wristband: heart rate and skin temperature give an estimate of the temperature inside the body.')}
          locked={!medical} />
        {otherF.length > 0 && <p className="m-0 text-meta text-mute">{t('Also counted')}: {otherF.map(said).join('; ')}</p>}

        <div className="mt-1 grid grid-cols-[minmax(0,1fr)_auto] items-center gap-4 rounded-xl p-3 max-[700px]:grid-cols-1"
          style={{ background: `${lvColor(lvl)}1a`, border: `1.5px solid ${lvColor(lvl)}` }}>
          <div className="grid gap-1.5">
            <span className="text-cap font-semibold uppercase tracking-[.06em] text-mute">{t('So the decision is')}</span>
            <b className="text-lg" style={{ color: lvColor(lvl) }}>{tr(lang, `level.${lvl}`)}</b>
            <span className="text-meta text-mute">{fs.length === 0 ? t('Nothing above pushed towards stopping.') : fs.length === 1 ? t('Because of 1 problem above.') : t('Because of {n} problems above.', { n: fs.length })}</span>
            {toSup && <>
              <span className="mt-1 text-cap font-semibold uppercase tracking-[.06em] text-mute">{t('What you should do')}</span>
              <p className="m-0 text-body font-semibold leading-snug" dir="auto">{toSup}</p>
              <BreakStatus w={w} />
            </>}
          </div>
          <div className="grid justify-items-center gap-1">
            <span className="flex items-center gap-1.5 text-cap font-semibold uppercase tracking-[.06em] text-mute"><Watch size={14} />{t('On the wristband ({l})', { l: dlName })}</span>
            <WristbandScreen aid={aid} medical={medical} w={w} dl={dl} />
            {dl !== lang && deviceMessage(w, lang) && <span className="max-w-[260px] text-center text-cap text-mute">{t('Meaning')}: {deviceMessage(w, lang)}</span>}
          </div>
        </div>
      </div>
    </Card>
  )
}

/** One plain question about the worker, its answer, and the problems it raised (red/orange dot) or a green tick. */
function Question({ n, icon, q, a, note, problems, locked, info }: { n: number; icon: ReactNode; q: string; a: ReactNode; note?: string; problems: string[]; locked?: boolean; info?: string }) {
  const { t } = useT()
  const c = problems.length ? lvColor(2) : info ? lvColor(1) : lvColor(0)
  return (
    <div className="relative grid grid-cols-[auto_minmax(0,1fr)] gap-3 rounded-xl border border-solid border-line p-3" style={problems.length ? { borderColor: c } : undefined}>
      <span className="grid h-9 w-9 place-items-center rounded-lg" style={{ background: `${c}22`, color: c }}>{icon}</span>
      <div className="grid gap-1">
        <b className="text-body">{n}. {q}</b>
        <span className="text-body">{a}</span>
        {problems.length > 0
          ? problems.map((p, i) => <span key={i} className="flex items-center gap-1.5 text-meta font-semibold" style={{ color: c }}><i className="h-2 w-2 flex-none rounded-full" style={{ background: c }} />{t('Problem')}: {p}</span>)
          : info ? <span className="text-meta font-semibold" style={{ color: c }}>! {info}</span>
          : <span className="text-meta" style={{ color: c }}>✓ {t('No problem here')}</span>}
        {note && <span className="text-cap text-mute">{note}</span>}
        {locked && <div className="relative mt-1 min-h-[150px] rounded-lg border border-dashed border-line"><MedicalOverlay note={t('Body temperature and heart rate are health data.')} /></div>}
      </div>
    </div>
  )
}

/** The SOLGUARD watch with what it shows now, in the device's language. Heart rate and skin temperature: the latest
 * reading for medical staff; a lock for everyone else. */
function WristbandScreen({ aid, medical, w, dl }: { aid: string; medical: boolean; w: WorkerRow; dl: WorkerLang }) {
  const [v, setV] = useState<{ hr?: number | null; skin?: number | null } | null>(null)
  useEffect(() => {
    if (!medical) { setV(null); return }
    let gone = false
    api.workerLog(aid, w.id).then((d) => {
      const r = d.rows.find((x) => x.hr != null || x.temp != null)
      if (!gone) setV(r ? { hr: r.hr as number | null, skin: r.temp as number | null } : {})
    }, () => undefined)
    return () => { gone = true }
  }, [medical, aid, w.id, w.last])
  return <WatchFace w={w} dl={dl} width={270} vitals={medical ? v ?? {} : null} />
}
