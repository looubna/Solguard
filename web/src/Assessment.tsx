import { useT } from './lang'
import type { AcclimInfo, Instruction, Plan, Physio, WorkerRow } from './api'
import { LEVEL_COLOR } from './colors'
import { dir, type Lang, t as tr, tw, type WorkerLang } from './i18n'
import { WORKER_ICON } from './workerLangs'

const ACC_COLOR: Record<AcclimInfo['status'], [string, string]> = {
  acclimatized: ['#dcfce7', '#14532d'], acclimatizing: ['#fef3c7', '#78350f'], new: ['#ffedd5', '#7c2d12'],
  returning: ['#ffedd5', '#7c2d12'], losing: ['#fef3c7', '#78350f'], not_acclimatized: ['#ffedd5', '#7c2d12'], held_back: ['#ffedd5', '#7c2d12'], unknown: ['#e5e7eb', '#374151'],
}

/** Agent 4 on a tile: shown only when the worker is not (yet) used to the heat. */
export function AcclimChip({ a, lang }: { a?: AcclimInfo; lang: Lang }) {
  if (!a || a.status === 'acclimatized' || a.status === 'unknown') return null
  const [bg, ink] = ACC_COLOR[a.status]
  return <span className="chip small" style={{ background: bg, color: ink }}>{tr(lang, `ac.${a.status}`)}</span>
}

/** Agent 4 on the worker card: status, today's step and hot-work minutes left. */
export function AcclimLine({ a, lang }: { a?: AcclimInfo; lang: Lang }) {
  if (!a) return null
  const [bg, ink] = ACC_COLOR[a.status]
  return (
    <p className="small" dir={dir(lang)}><span className="muted">{tr(lang, 'lbl.acclim')}:</span>{' '}
      <span className="chip small" style={{ background: bg, color: ink }}>{tr(lang, `ac.${a.status}`)}</span>
      {a.today && <> {a.today.over ? tr(lang, 'ac.over') : tr(lang, 'ac.day', { d: a.today.day, n: a.today.of, left: a.today.left_min })}</>}
      {!!a.estimatedMin14 && <span className="muted"> · {tr(lang, 'ac.estimated', { m: a.estimatedMin14 })}</span>}
      {a.simulatedDays > 0 && <span className="muted"> ({tr(lang, 'lbl.test')})</span>}
    </p>
  )
}

/** NIOSH check: below the REL (acclimatized) or RAL at the worker's effort, with WBGT + the clothing adjustment. */
export function NioshLine({ w, lang }: { w: WorkerRow; lang: Lang }) {
  const n = w.assessment?.niosh
  if (!n) return null
  if (n.below == null) return <p className="small muted" dir={dir(lang)}>{tr(lang, 'ni.na')}</p>
  const k = tr(lang, `ni.${n.limit_type}`)
  return (
    <p className={`small niosh ${n.below ? 'ok' : 'hot'}`} dir={dir(lang)}>
      <strong>{n.below ? '✓' : '✗'} {tr(lang, n.below ? 'ni.below' : 'ni.above', { k })}</strong>
      {n.close_to_limit && <> · {tr(lang, 'ni.close')}{n.m_rel_err != null && <> (M ±{Math.round(n.m_rel_err * 100)} %)</>}</>}
      <br /><span className="muted">{tr(lang, n.wbgt_basis?.startsWith('hour TWA') ? 'ni.detail_hour' : 'ni.detail', { e: n.wbgt_eff_c ?? '', w: n.wbgt_measured_c ?? '', c: n.cav_c, l: n.limit_c, m: n.metabolic_w, how: tr(lang, `em.${n.m_method ?? 'default (moderate)'}`) })}
        {w.exposure?.weather && <> · {w.exposure.weather === 'measured' ? tr(lang, 'wx.measured')
          : w.exposure.wbgtErr != null ? tr(lang, 'wx.forecast_err', { e: w.exposure.wbgtErr }) : tr(lang, 'wx.forecast')}</>}</span>
    </p>
  )
}

/** The hour minute by minute (work, rest, unknown), the work allowed per hour (NIOSH equations), and the site's rules
 * now: midday ban, TWL zone (Abu Dhabi). */
export function WorkRestLine({ w, lang }: { w: WorkerRow; lang: Lang }) {
  const r = w.assessment?.workRest, s = w.assessment?.siteRules
  if (!r && !s?.twl && !s?.banActive && !w.exposure?.banWorkMin) return null
  return (
    <p className="small" dir={dir(lang)}>
      {r && tr(lang, 'wr.line', { wk: r.workedMin, mw: r.mWork, rs: r.restedMin, rw: r.wbgtRest != null ? tr(lang, 'wr.rest_at', { t: r.wbgtRest }) : '',
        uk: r.unknownMin ? tr(lang, 'wr.unknown', { u: r.unknownMin, as: tr(lang, `wr.reg.${r.unknownAs ?? 'continuous'}`) }) : '',
        a: r.workMin, reg: tr(lang, `wr.reg.${r.regime}`) })}
      {r && r.restMin > 0 && r.coolRestMin != null && <><br />{tr(lang, 'wr.need', { n: r.restMin, src: tr(lang, `wr.src.${r.restSource ?? 'niosh'}`), d: r.coolRestMin })}
        {!!w.exposure?.restNotCounted && tr(lang, 'wr.not_counted', { n: w.exposure.restNotCounted })}
        {w.assessment?.bodyRecovery && w.assessment.bodyRecovery !== 'working' && tr(lang, `wr.body.${w.assessment.bodyRecovery}`)}</>}
      {!!w.exposure?.banWorkMin && <><br /><strong>{tr(lang, 'ban.worked', { n: w.exposure.banWorkMin })}</strong></>}
      {s?.twl && <><br />{tr(lang, 'twl.line', { t: s.twl.twl, z: tr(lang, `twl.${s.twl.zone}`), reg: tr(lang, `wr.reg.${s.twl.workRest}`), wa: s.twl.waterLPerH })}</>}
      {s?.banActive && <><br /><strong>{tr(lang, 'ban.on', { e: s.banEnd ?? '' })}</strong></>}
    </p>
  )
}

/** The central engine's reasons and Agent 6's plan: why this level, what to do, who has been told. */
/** The one instruction, large, in the colour of its urgency (no level word); an alarm sign for an emergency. */
export function InstructionCard({ w, lang }: { w: WorkerRow; lang: Lang }) {
  const i = w.plan?.instruction
  const text = instructionText(w, lang)
  if (!i || !text) return null
  return (
    <p className={`instruction tone${i.tone}`} dir={dir(lang)} role={i.tone >= 2 ? 'alert' : undefined}
      style={{ borderInlineStartColor: LEVEL_COLOR[i.tone], background: i.tone >= 2 ? `${LEVEL_COLOR[i.tone]}1f` : undefined }}>
      {i.tone >= 3 && <span aria-hidden="true">⚠ </span>}{text}
      <BreakStatus w={w} className="mt-1.5" />
    </p>
  )
}

export function PlanBlock({ w, lang }: { w: WorkerRow; lang: Lang }) {
  const a = w.assessment, p = w.plan
  if (!a || !p) return null
  const fmt = (params: Record<string, unknown>) => Object.fromEntries(Object.entries(params).map(([k, v]) => [k, Array.isArray(v) ? v.join(', ') : v as string | number]))
  return (
    <div className="plan" dir={dir(lang)}>
      <InstructionCard w={w} lang={lang} />
      <NioshLine w={w} lang={lang} />
      <WorkRestLine w={w} lang={lang} />
      {p.supervisor.length > 0 && <>
        <span className="muted small">{tr(lang, 'lbl.todo')}:</span>
        <ul className="todo">{p.supervisor.slice(0, 3).map((s) => <li key={s.key}>{tr(lang, `pl.${s.key}`, s.params)}</li>)}</ul>
        {p.supervisor.length > 3 && <details className="small"><summary>{tr(lang, 'lbl.more', { n: p.supervisor.length - 3 })}</summary>
          <ul className="todo">{p.supervisor.slice(3).map((s) => <li key={s.key}>{tr(lang, `pl.${s.key}`, s.params)}</li>)}</ul></details>}
      </>}
      {a.factors.length > 0 && <p className="muted small">{tr(lang, 'lbl.why')}: {a.factors.map((f) => tr(lang, `f.${f.code}`, fmt(f.params))).join('; ')}
        {' · '}{tr(lang, 'lbl.limit', { l: a.limit.wbgt })} ({a.limit.kind})</p>}
      <Escalation e={p.escalation} lang={lang} />
    </div>
  )
}

function Escalation({ e, lang }: { e: Plan['escalation']; lang: Lang }) {
  if (e.state === 'none') return null
  const to = e.to.map((x) => tr(lang, `esc.${x}`)).join(', ')
  const cls = e.state === 'escalated' ? 'esc hot' : 'esc'
  return <p className={cls}>{e.state === 'escalated' ? tr(lang, 'esc.escalated', { to }) : e.state === 'waiting' ? tr(lang, 'esc.waiting', { m: e.left_min ?? 0 }) : tr(lang, 'esc.handled')}</p>
}

/** Agent 3 (health & safety view): heart rate and trend, recovery after work, wrist skin, signal quality. */
export function BodyLine({ p, lang }: { p?: Physio; lang: Lang }) {
  if (!p || p.heart_rate.now == null) return null
  const tw = (x?: string) => tr(lang, `b.${x ?? 'unknown'}`)
  const parts = [tr(lang, 'b.hr', { h: p.heart_rate.now, t: tw(p.heart_rate.trend) })]
  if (p.recovery.last?.hr1 != null) parts.push(tr(lang, 'b.rec', { h: p.recovery.last.hr1 }))
  if (p.skin?.now != null) parts.push(tr(lang, 'b.skin', { s: p.skin.now, t: tw(p.skin.trend) }))
  parts.push(tr(lang, 'b.q', { q: tr(lang, `q.${p.quality.status}`) }))
  return <p className="small" dir={dir(lang)}><span className="muted">{tr(lang, 'lbl.body')}:</span> {parts.join(' · ')}</p>
}

/** Where to go: the nearest cool place Agent 2 found (named A/C room, numbered shaded area), with distance and direction. */
function placeText(p: Instruction['params'], l: WorkerLang): string {
  const tr = tw
  const kind = p.place_kind
  const name = kind === 'cooled' ? (p.place_name ? tr(l, 'pl.place.cooled', { name: p.place_name }) : tr(l, 'pl.place.cooled_noname'))
    : kind === 'shade' ? tr(l, 'pl.place.shade', { n: p.place_n }) : tr(l, 'pl.place.any')
  const at = p.dist == null ? '' : Number(p.dist) === 0 ? tr(l, 'pl.place.here') : tr(l, 'pl.place.at', { d: p.dist, dir: tr(l, `dir.${p.dir}`) })
  return name + at
}

function filled(i: Instruction, l: WorkerLang): Record<string, string | number> {
  const tr = tw
  return { ...i.params, place: placeText(i.params, l), fa: i.params.fa ? `${i.params.fa}${i.params.phone ? ` (${i.params.phone})` : ''}` : tr(l, 'pl.fa.none') }
}

/** The instruction for the supervisor (or the worker), one sentence with the place, minutes and times. */
export function instructionText(w: WorkerRow, l: WorkerLang, who: 'sup' | 'worker' = 'sup'): string | null {
  const tr = tw
  const i = w.plan?.instruction
  if (!i) return null
  const base = who === 'sup' ? i.key : i.worker_key
  const key = (i.what === 'normal' || i.what === 'back_to_work') && i.params.next == null ? `${base}_nonext` : base
  let s = tr(l, `pl.${key}`, filled(i, l))
  const onBreak = w.plan?.compliance?.state === 'on_break'
  if (who === 'sup' && i.confirm_by && i.what !== 'emergency' && i.what !== 'urgent_cool' && !onBreak)
    s += tr(l, REST_WHAT.has(i.what) ? 'pl.confirm_rest' : 'pl.confirm', { t: i.confirm_by })
  if (who === 'sup' && i.recheck) s += tr(l, 'pl.recheck', { t: i.recheck })
  return s
}

/** A few words for a tile or a map pin. */
export const instructionShort = (w: WorkerRow, l: Lang) => w.plan?.instruction ? tr(l, `is.${w.plan.instruction.what}`, w.plan.instruction.params) : null

/** The message for the worker's device, from Agent 6, in the device's language. */
export function deviceMessage(w: WorkerRow, l: WorkerLang): string | null {
  if (!w.plan) return null
  const icon = WORKER_ICON[w.plan.instruction?.what ?? '']  // a picture first, for a worker who reads little
  const text = instructionText(w, l, 'worker') ?? tw(l, `pl.${w.plan.worker_message.key}`, w.plan.worker_message.params)
  return icon ? `${icon} ${text}` : text
}

/** The instructions that ask the worker to stop and rest: GPS + wristband confirm them by themselves. */
export const REST_WHAT = new Set(['stop_rest', 'rest_owed', 'move_cool', 'extend', 'body_check', 'stop_zone', 'ban', 'no_more_hot_work'])

/** Is the worker doing what the wristband asked? From GPS (in a cool place) and the wristband (resting), every minute:
 * green on the break, orange resting in the sun, red still working (after the deadline: the site manager is told). */
export function breakState(w: WorkerRow, short = false): { tone: 'good' | 'warn' | 'bad' | 'none'; icon: string; key: string; params: Record<string, string | number> } | null {
  const c = w.plan?.compliance
  if (!c || w.signal === 'off') return null
  const done = c.restDone ?? 0, need = c.restNeed ?? 0
  if (c.state === 'on_break') return { tone: 'good', icon: '✅', key: short ? (need ? 'On break · {d}/{n} min' : 'On break') : need ? 'On break as asked · {d} of {n} min' : 'On break as asked', params: { d: done, n: need } }
  if (c.state === 'resting_in_sun') return { tone: 'warn', icon: '☀️', key: short ? 'Resting in the sun' : 'Resting, but not in the shade', params: {} }
  if (c.state === 'working') {
    const late = w.plan?.escalation.state === 'escalated'
    return late ? { tone: 'bad', icon: '⛔', key: short ? 'Still working' : 'Still working: site manager alerted', params: {} }
      : { tone: 'bad', icon: '🚶', key: short || !c.confirmBy ? 'Not on the break yet' : 'Not on the break yet · shade by {t}', params: { t: c.confirmBy ?? '' } }
  }
  // no clear minute yet: a GPS position from the last 5 min means the check is still running (a few calm minutes are needed)
  const fix = w.position?.at ? Date.parse(w.position.at) : NaN, last = w.last ? Date.parse(w.last) : NaN
  const gps = Number.isFinite(fix) && Number.isFinite(last) && last - fix <= 5 * 60_000
  return gps ? { tone: 'none', icon: '⏳', key: short ? 'Checking…' : 'Checking with GPS and wristband…', params: {} }
    : { tone: 'none', icon: '📡', key: short ? 'No GPS' : 'No GPS now: press Action done when the worker rests', params: {} }
}
const BREAK_C = { good: '#16a34a', warn: '#f59e0b', bad: '#ef4444', none: '#64748b' }

export function BreakStatus({ w, className = '', short = false }: { w: WorkerRow; className?: string; short?: boolean }) {
  const { t } = useT()
  const b = breakState(w, short)
  if (!b) return null
  const c = BREAK_C[b.tone]
  return (
    <span className={`flex w-fit items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-0.5 ${short ? 'text-cap' : 'text-meta'} font-semibold ${className}`}
      style={{ background: `${c}22`, color: c, border: `1px solid ${c}66` }} role="status">
      <span aria-hidden>{b.icon}</span>{t(b.key, b.params)}
    </span>
  )
}
