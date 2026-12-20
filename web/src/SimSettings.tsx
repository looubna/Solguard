import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { ArrowDown, ArrowRight, Bot, BookOpen, Box, ChevronDown, CircleAlert, CircleCheck, ExternalLink, FlaskConical, Info as InfoIcon, Play, RefreshCw } from 'lucide-react'
import { api, type SimSetting, type SimSettings as Sim } from './api'
import { useAccount } from './account'
import { useInterval, useStoredState } from './hooks'
import { queueText } from './NewAnalysis'
import { engineText, useT } from './lang'
import { card, Empty, Info, Pill, Skeleton } from './kit'

const HOW_C: Record<string, string> = { rule: '#38bdf8', fit: '#22c55e', fixed: '#64748b', site: '#a855f7', agent: '#f59e0b', user: '#ec4899' }

/** Agent 5 on the Digital Twin: every SOLWEIG setting for this site, who chose it and why, the reasoning agent's
 * proposal and evidence, and the re-run with the new settings. Problems first; reasons behind a click. */
export function SimSettings({ id, onApply, busy, onWiden, onStation, onGoWeather }: { id: string; onApply: (agent: boolean) => void; busy: boolean
  onWiden?: (marginM: number) => void; onStation?: (csv: string) => void; onGoWeather?: () => void }) {
  const { t, lang } = useT()
  const { can } = useAccount()
  const [s, setS] = useState<Sim | null>(null)
  const [err, setErr] = useState('')
  const [diff, setDiff] = useState(false)   // the list of settings that differ from the run on screen
  const load = useCallback(() => api.simSettings(id).then((x) => (setS(x), setErr('')), (e) => setErr((e as Error).message)), [id])
  useEffect(() => { setS(null); load() }, [load])
  useInterval(load, s?.run.running ? 4000 : null)
  if (err) return <p className="error">{err}</p>
  if (!s) return <div className="grid gap-2 pt-2"><Skeleton h={56} /><Skeleton h={180} /></div>
  const manage = can('manage', id)
  const how = (c: SimSetting) => (c.user ? 'user' : c.agent ? 'agent' : c.how)
  const howLabel: Record<string, string> = { rule: t('Rule'), fit: t('Field-tested'), fixed: t('Standard'), site: t('This site'), agent: t('AI assistant'), user: t('You') }
  const setValue = (key: string, value: number | boolean | null) => api.simValue(id, key, value).then((x) => (setS(x), setErr('')), (e) => setErr((e as Error).message))
  const bad = s.checks.filter((c) => !c.ok), good = s.checks.length - bad.length
  const groups = Object.keys(s.groups)
  const show = (v: number | boolean | null, unit: string) => v === null ? '–' : typeof v === 'boolean' ? (v ? t('Yes') : t('No'))
    : unit === 'day of year' ? new Date(2025, 0, Number(v)).toLocaleDateString(lang, { day: 'numeric', month: 'short' })
    : `${+Number(v).toFixed(2)}${unit && !unit.includes('0–1') ? ` ${t(unit)}` : ''}`
  const start = () => api.simAgent(id).then(load, (e) => setErr((e as Error).message))
  return (
    <div className="grid gap-3 pb-4 pt-2 text-body">
      <div className="flex items-center gap-2">
        <FlaskConical size={18} className="text-sky" />
        <b className="text-title">{t('Simulation settings')}</b>
        <Info>
          <span>{t('The Simulation settings agent chooses the SOLWEIG settings for this site: rules from published sources, values checked on field measurements, and an AI settings assistant that searches the literature and tests settings in a copy of the simulation. The simulation itself is physics (SOLWEIG).')}</span>
          <span className="text-mute">{t('Nothing changes until a supervisor re-runs the analysis with the new settings.')}</span>
        </Info>
        <span className="flex-1" />
        <span className="flex items-center gap-1 text-meta text-mute">{t('Expected error')} ±{s.expected.tmrtRmse} °C
          <Info bang label={t('Field tests behind this number')}>
            <span>{t('Not measured on this site: the average gap between SOLWEIG and real radiant temperature in {n} field tests ({k} measurements). A black-globe thermometer on the site gives its own error.', { n: s.expected.tests?.length ?? 0, k: s.expected.tests?.reduce((a, x) => a + x.n, 0) ?? 0 })}</span>
            {!!s.expected.tests?.length && (
              <table className="tbl text-meta">
                <thead><tr><th>{t('Field test')}</th><th>{t('Measurements')}</th><th>{t('Error')}</th><th>{t('Source')}</th></tr></thead>
                <tbody>{s.expected.tests.map((x) => (
                  <tr key={x.id}><td>{engineText(x.place.split(';')[0])}</td><td>{x.n}</td><td className="whitespace-nowrap">±{x.rmse} °C</td>
                    <td className="grid gap-0.5">
                      {x.papers?.map((r) => <a key={r.url} href={r.url} target="_blank" rel="noreferrer" className="text-sky">{r.label}</a>)}
                      {x.data && (x.data.url ? <a href={x.data.url} target="_blank" rel="noreferrer" className="text-sky">{t('Data')}: {x.data.label}</a> : <span className="text-mute">{t('Data')}: {engineText(x.data.label)}</span>)}
                    </td></tr>
                ))}</tbody>
              </table>
            )}
          </Info>
        </span>
      </div>

      <Agent5Flow />

      {bad.map((c) => (
        <div key={c.text} className="m-0 grid gap-1.5 rounded-lg border border-solid border-warn/40 bg-warn/10 px-2.5 py-2 text-meta">
          <span className="flex items-start gap-2"><CircleAlert size={15} className="mt-px flex-none text-warn" />{engineText(c.text)}</span>
          {manage && c.action?.kind === 'widen_survey' && onWiden && (
            <button className="small w-fit" onClick={() => onWiden(c.action!.marginM ?? 0)}>{t('Plan a wider drone flight')}</button>)}
          {manage && c.action?.kind === 'add_globe' && (onGoWeather || onStation) && (
            <span className="flex flex-wrap items-center gap-2">
              {onStation && <label className="cursor-pointer text-mute underline" title={t('CSV with columns time, ta, rh, ghi, ws and tg (black-globe temperature, °C)')}>
                {t('Upload black-globe readings (CSV)')}
                <input type="file" accept=".csv,text/csv" className="hidden" onChange={async (e) => {
                  const f = e.target.files?.[0]; e.target.value = ''
                  if (!f) return
                  const text = await f.text()
                  const head = text.split(/\r?\n/)[0].toLowerCase().split(',').map((x) => x.trim())
                  if (!head.includes('tg')) { setErr(t('This file has no tg column (black-globe temperature).')); return }
                  onStation(text)
                }} />
              </label>}
            </span>)}
        </div>))}
      {good > 0 && <details className="text-meta text-mute"><summary className="cursor-pointer">{t('{n} checks passed', { n: good })}</summary>
        <ul className="m-0 mt-1 grid list-none gap-1 p-0">{s.checks.filter((c) => c.ok).map((c) => <li key={c.text} className="flex gap-1.5"><CircleCheck size={14} className="flex-none text-good" />{c.text}</li>)}</ul></details>}

      <section className="grid gap-2 rounded-xl border border-solid border-line bg-card2 p-3">
        <div className="flex items-center gap-2">
          <Bot size={17} className="text-[#f59e0b]" /><b>{t('AI settings assistant')}</b>
          <span className="flex-1" />
          {s.run.running ? <span className="flex items-center gap-1.5 text-meta text-sky"><i className="sg-live" />{s.run.queued && s.run.position ? queueText(s.run.position, s.run.waitS ?? 0) : t('Working…')}</span>
            : manage && s.agentAvailable && <button className="small" onClick={start}>{s.agent ? <><RefreshCw size={13} className="me-1 align-[-2px]" />{t('Ask again')}</> : <><Play size={13} className="me-1 align-[-2px]" />{t('Ask the assistant')}</>}</button>}
        </div>
        {!s.agentAvailable && <Empty>{t('The AI settings assistant needs its model endpoint (AGENT5_BASE_URL and AGENT5_API_KEY in engine/.env). The rules and field-tested values are used meanwhile.')}</Empty>}
        {s.run.error && <p className="m-0 text-meta text-bad">{s.run.error}</p>}
        {s.agent && !s.run.running && <AssistantResult a={s.agent} settings={s.settings} onUndo={manage ? (k) => setValue(k, s.settings.find((c) => c.key === k)?.value ?? null) : undefined} />}
      </section>

      {groups.map((g) => {
        const rows = s.settings.filter((c) => c.group === g)
        return (
          <section key={g} className="grid gap-px">
            <b className="pb-1 text-cap font-semibold uppercase tracking-[.06em] text-mute">{t(s.groups[g])}</b>
            {rows.map((c) => {
              const v = c.user ? c.user.value : c.agent ? c.agent.value : c.value
              return (
                <details key={c.key} id={`sim-${c.key}`} className="group scroll-mt-16 rounded-lg px-2 py-1.5 hover:bg-card2 open:bg-card2">
                  <summary className="flex cursor-pointer list-none items-center gap-2">
                    <span className="min-w-0 flex-1 truncate">{t(c.name)}</span>
                    {c.changed && <span title={t('Different from the run on screen')} className="h-2 w-2 flex-none rounded-full bg-[#f59e0b]" />}
                    <b className="flex-none tabular-nums">{show(v, c.unit)}</b>
                    <Pill c={HOW_C[how(c)]} solid={false}>{howLabel[how(c)]}</Pill>
                  </summary>
                  <div className="grid gap-1 pb-1 pt-1.5 text-meta leading-snug">
                    <span className="text-mute">{t(c.meaning)}</span>
                    <span dir="auto">{c.agent ? c.agent.why : c.why}</span>
                    {c.current !== null && c.changed && <span className="text-mute">{t('Run on screen')}: {show(c.current, c.unit)}</span>}
                    {manage && c.editable && (
                      <span className="flex flex-wrap items-center gap-2 pt-1">
                        <b className="font-semibold">{t('Your value')}</b>
                        {c.boolean
                          ? <label className="flex items-center gap-1"><input type="checkbox" checked={!!v} onChange={(e) => setValue(c.key, e.target.checked)} />{v ? t('Yes') : t('No')}</label>
                          : <input type="number" className="w-24" defaultValue={Number(v)} key={`${c.key}-${String(v)}`} min={c.min} max={c.max}
                              step={c.unit === 'day of year' ? 1 : (c.max ?? 1) - (c.min ?? 0) > 20 ? 1 : 0.01}
                              onBlur={(e) => { const x = +e.target.value; if (e.target.value !== '' && x !== Number(v)) setValue(c.key, x) }}
                              onKeyDown={(e) => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur() }} />}
                        {!c.boolean && <span className="text-cap text-mute">{t('allowed {a}–{b}', { a: c.min ?? '', b: c.max ?? '' })}{c.unit === 'day of year' ? ` (${t('day of the year')})` : ''}</span>}
                        {c.user && <button className="link small" onClick={() => setValue(c.key, null)}>{t('Back to the suggested value')}</button>}
                      </span>
                    )}
                    {!c.editable && <span className="text-cap text-mute">{t('Fixed by the standard: not editable.')}</span>}
                    {c.agent ? c.agent.sources.map((u) => u.startsWith('library:')
                      ? <span key={u} className="text-cap text-mute">{t('Reference library')}: {u.slice(8)}</span>
                      : <a key={u} href={u} target="_blank" rel="noreferrer noopener" className="flex items-center gap-1 truncate text-sky"><ExternalLink size={12} className="flex-none" />{u.replace(/^https?:\/\//, '').slice(0, 60)}</a>)
                      : <span className="text-cap text-mute">{c.source}</span>}
                  </div>
                </details>
              )
            })}
          </section>
        )
      })}

      {s.pointResults.length > 0 && (
        <section className="grid gap-1">
          <b className="text-cap font-semibold uppercase tracking-[.06em] text-mute">{t('Comfort at points (hottest hour)')}</b>
          <table className="tbl"><thead><tr><th>{t('Point')}</th><th>Tmrt</th><th>PET</th><th>UTCI</th></tr></thead>
            <tbody>{s.pointResults.map((p) => <tr key={p.id}><td>{t(p.name)} <small className="text-mute">{p.time}</small></td><td>{p.tmrt} °C</td><td>{p.pet} °C</td><td>{p.utci} °C</td></tr>)}</tbody></table>
        </section>
      )}

      {manage && (s.changes > 0 || s.heatDone === false) && (
        <div className="sticky bottom-0 grid gap-1.5 border-0 border-t border-solid border-line bg-card pb-1 pt-2.5">
          {s.changes > 0 && <>
          <button className="flex w-full items-center gap-1.5 border-0 bg-transparent p-0 text-start text-meta text-mute hover:text-ink" onClick={() => setDiff(!diff)} aria-expanded={diff}>
            <span className="h-2 w-2 flex-none rounded-full bg-[#f59e0b]" />{t('{n} settings differ from the run on screen.', { n: s.changes })}
            <span className="ms-auto text-sky">{diff ? t('Hide') : t('Show')}</span></button>
          {diff && (
            <ul className="m-0 grid max-h-48 list-none gap-0.5 overflow-auto p-0 text-meta">
              {s.settings.filter((c) => c.changed).map((c) => {
                const nv = c.user ? c.user.value : c.agent ? c.agent.value : c.value
                return (
                  <li key={c.key}>
                    <button className="flex w-full items-center gap-2 rounded-md border-0 bg-card2 px-2 py-1 text-start hover:bg-accent/10" onClick={() => {
                      const el = document.getElementById(`sim-${c.key}`) as HTMLDetailsElement | null
                      if (el) { el.open = true; el.scrollIntoView({ behavior: 'smooth', block: 'center' }) }
                    }}>
                      <span className="min-w-0 flex-1 truncate">{t(c.name)}</span>
                      <span className="tabular-nums text-mute">{show(c.current, c.unit)}</span><span>→</span><b className="tabular-nums">{show(nv, c.unit)}</b>
                      <Pill c={HOW_C[how(c)]} solid={false}>{howLabel[how(c)]}</Pill>
                    </button>
                  </li>
                )
              })}
            </ul>
          )}
          </>}
          {s.heatDone === false && <p className="m-0 text-meta text-mute">{t('No heat simulation yet for this site: check the settings, then run it.')}</p>}
          <button className="primary" disabled={busy || s.run.running} onClick={() => onApply(!!s.agent)}>{s.heatDone === false ? t('Run the heat simulation') : t('Run the simulation with these settings')}</button>
        </div>
      )}
    </div>
  )
}

type Agent5Step = { icon: ReactNode; kind: 'site' | 'research' | 'agent' | 'validation' | 'review'; title: string; model: string; job: string; inp: string; out: string }

/** Agent 5 as a flow: site facts and evidence guide settings; checks precede a supervisor's rerun. */
function Agent5Flow() {
  const { t } = useT()
  const kinds = {
    site: { color: '#38bdf8', label: t('Site data') },
    research: { color: '#a855f7', label: t('Published evidence') },
    agent: { color: '#f59e0b', label: t('AI assistant') },
    validation: { color: '#22c55e', label: t('Field-tested') },
    review: { color: '#64748b', label: t('Supervisor') },
  } as const
  const steps: Agent5Step[] = [
    { icon: <Box size={19} />, kind: 'site', title: t('Inspect this site'), model: 'Digital twin + starting settings',
      job: t('Start with published defaults and inspect the twin: materials, trees, walls, height, sky view and weather.'),
      inp: t('Digital twin, weather, field checks'), out: t('Starting values and site checks') },
    { icon: <BookOpen size={19} />, kind: 'research', title: t('Check published evidence'), model: 'Reference library + paper search',
      job: t('Read relevant methods and studies for this site; prefer measured radiant-temperature comparisons when sources disagree.'),
      inp: t('Site facts and published studies'), out: t('Cited evidence for candidate settings') },
    { icon: <Bot size={19} />, kind: 'agent', title: t('Try changes in a copy'), model: 'SOLWEIG sandbox trials',
      job: t('Test allowed setting changes on a copy of the site; compare radiant temperature with the standard run, especially in hot hours.'),
      inp: t('Candidate values and site model'), out: t('Change from the standard run') },
    { icon: <CircleCheck size={19} />, kind: 'validation', title: t('Check against measurements'), model: 'Field datasets · measured Tmrt',
      job: t('Validate promising surface changes against measured field data; report error and bias. A larger model change alone is not proof.'),
      inp: t('Candidate surface settings and field readings'), out: t('Measured error and bias checks') },
    { icon: <Play size={19} />, kind: 'review', title: t('Propose, review, rerun'), model: 'Supervisor applies settings',
      job: t('Propose only supported values within allowed ranges, with reasons and sources. A supervisor reviews and reruns the simulation.'),
      inp: t('Evidence, checks and allowed ranges'), out: t('Approved settings and a new heat map') },
  ]
  const [fold, setFold] = useStoredState<'open' | 'closed'>('agent-flow-agent5-v2', 'closed', (x): x is 'open' | 'closed' => x === 'open' || x === 'closed')
  const open = fold === 'open'
  // the flow lives in a side panel or a full page: lay it out by its own width, not the window's
  const box = useRef<HTMLElement>(null)
  const [w, setW] = useState(0)
  useEffect(() => {
    const el = box.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const cols = w >= 1100 ? 5 : w >= 640 ? 2 : 1
  return (
    <section ref={box} className={`${card} px-3.5 pb-3 pt-2.5`}>
      <header className="flex min-h-[26px] flex-wrap items-center gap-2">
        <button type="button" aria-expanded={open} onClick={() => setFold(open ? 'closed' : 'open')}
          className="flex items-center gap-2 border-0 bg-transparent p-0 text-ink">
          <FlaskConical size={18} className="text-sky" />
          <b className="text-title font-semibold">{t('How the Simulation settings agent chooses settings')}</b>
          <ChevronDown size={18} className="text-mute transition-transform duration-200" style={{ transform: open ? 'none' : 'rotate(-90deg)' }} aria-label={open ? t('Fold') : t('Unfold')} />
        </button>
        <span className="flex-1" />
        {open && <span className="flex flex-wrap gap-3 text-meta">{Object.entries(kinds).map(([key, v]) => <span key={key} className="flex items-center gap-1"><i className="h-2.5 w-2.5 rounded-sm" style={{ background: v.color }} />{v.label}</span>)}</span>}
      </header>
      <div className="grid transition-[grid-template-rows] duration-200 ease-out" style={{ gridTemplateRows: open ? '1fr' : '0fr' }}>
        <div className="min-h-0 overflow-hidden">
          <ol className="m-0 mt-2 grid list-none gap-3 p-0" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
            {steps.map((s, i) => {
              const k = kinds[s.kind], last = i === steps.length - 1
              return <li key={s.title} className="relative grid content-start gap-2 rounded-lg p-3"
                style={{ background: last ? '#22c55e14' : 'var(--card-2)', border: `1px solid ${k.color}55`, borderTop: `3px solid ${k.color}` }}>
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
                {!last && cols === 5 && <ArrowRight size={16} className="absolute -end-[14px] top-1/2 z-[1] text-mute rtl:rotate-180" aria-hidden />}
                {!last && cols === 1 && <ArrowDown size={16} className="absolute -bottom-[14px] start-1/2 z-[1] text-mute" aria-hidden />}
              </li>
            })}
          </ol>
        </div>
      </div>
    </section>
  )
}

type AgentResult = NonNullable<Sim['agent']>

/** The assistant's answer as a card: verdict, a few findings, what each test run did (bars), field checks, changes.
 * The full reasoning stays behind a link. */
function AssistantResult({ a, settings, onUndo }: { a: AgentResult; settings: SimSetting[]; onUndo?: (key: string) => void }) {
  const { t } = useT()
  const [more, setMore] = useState(false)
  const name = (k: string) => { const c = settings.find((x) => x.key === k); return c ? t(c.name) : k }
  const firstSentence = (a.summary ?? '').split(/(?<=\.)\s/)[0].replace(/\s+(for|on|at)\s+[a-z0-9]+(?:-[a-z0-9]+)*-[0-9a-f]{4}\b/i, '')   // older runs: no site codes on the card
  const headline = a.headline || (a.changes.length ? t('{n} settings proposed', { n: a.changes.length }) : firstSentence.slice(0, 140))
  const ok = a.changes.length === 0
  const tone = { good: ['#22c55e', <CircleCheck key="g" size={14} className="mt-px flex-none" />], warn: ['#f59e0b', <CircleAlert key="w" size={14} className="mt-px flex-none" />],
    info: ['#38bdf8', <InfoIcon key="i" size={14} className="mt-px flex-none" />] } as const
  const trials = a.trials.filter((x) => x.meanChangeC != null)
  const scale = Math.max(0.5, ...trials.flatMap((x) => [Math.abs(x.meanChangeC ?? 0), Math.abs(x.hottestHour?.meanChangeC ?? 0)]))
  const bar = (v: number | undefined) => {
    const w = Math.min(50, (50 * Math.abs(v ?? 0)) / scale)
    return (
      <span className="relative block h-2.5 rounded-full bg-line/60">
        <span className="absolute inset-y-0 start-1/2 w-px bg-mute/60" />
        <span className="absolute inset-y-0 rounded-full" style={{ background: (v ?? 0) >= 0 ? '#ef4444' : '#38bdf8', width: `${w}%`, [(v ?? 0) >= 0 ? 'left' : 'right']: '50%' }} />
      </span>
    )
  }
  const label = (x: AgentResult['trials'][number]) => x.changes ? Object.entries(x.changes).map(([k, v]) => `${name(k)} → ${+Number(v).toFixed(2)}`).join(', ') : x.label
  const checks = (a.validations ?? []).flatMap((v) => Object.entries(v).filter(([k]) => k !== 'changes').map(([d, r]) => ({ d, r: r as { current?: { rmse?: number }; withChange?: { rmse?: number } }, ch: v.changes })))
  return (
    <div className="grid gap-2.5">
      <div className="flex items-start gap-2 rounded-lg px-2.5 py-2 text-body font-semibold" style={{ background: ok ? '#22c55e1f' : '#f59e0b1f', color: ok ? '#15803d' : '#b45309' }}>
        {ok ? <CircleCheck size={17} className="mt-px flex-none" /> : <CircleAlert size={17} className="mt-px flex-none" />}
        <span dir="auto">{ok ? t('No change needed') : t('{n} settings proposed', { n: a.changes.length })}<span className="block text-meta font-normal text-ink/80">{headline}</span></span>
      </div>
      {(a.findings ?? []).length > 0 && (
        <ul className="m-0 grid list-none gap-1 p-0 text-meta">{a.findings!.map((f) => (
          <li key={f.text} className="flex items-start gap-1.5" style={{ color: tone[f.tone][0] }}>{tone[f.tone][1]}<span className="text-ink" dir="auto">{f.text}</span></li>))}</ul>
      )}
      {a.changes.length > 0 && (
        <>
          <p className="m-0 rounded-lg border border-solid border-[#f59e0b]/40 bg-[#f59e0b]/10 px-2.5 py-2 text-meta">
            {t('Entered in the settings below (orange tag). Check them, undo any you disagree with, then run the simulation.')}</p>
          <ul className="m-0 grid list-none gap-1 p-0 text-meta">{a.changes.map((c) => {
            const cur = settings.find((x) => x.key === c.key)
            const undone = !!cur?.user
            const fmt = (v: number | boolean | undefined) => v === undefined ? '–' : typeof v === 'number' ? String(+v.toFixed(2)) : v ? t('Yes') : t('No')
            return (
              <li key={c.key} className={`grid gap-0.5 rounded-md border border-solid border-line px-2 py-1.5 ${undone ? 'opacity-60' : ''}`}>
                <span className="flex items-center gap-2"><b className="min-w-0 flex-1 truncate">{name(c.key)}</b>
                  <span className="tabular-nums text-mute">{fmt(cur?.value)}</span><span>→</span><Pill c="#f59e0b" solid={false}>{fmt(c.value)}</Pill>
                  {onUndo && !undone && <button className="link small" onClick={() => onUndo(c.key)}>{t('Undo')}</button>}
                  {undone && <span className="text-cap text-mute">{t('undone')}</span>}</span>
                <span className="text-mute" dir="auto">{c.why}</span></li>
            )
          })}</ul>
        </>
      )}
      {trials.length > 0 && (
        <div className="grid gap-1.5">
          <b className="text-cap font-semibold uppercase tracking-[.06em] text-mute">{t('Test runs: change in radiant temperature')}</b>
          {trials.map((x) => (
            <div key={x.label} className="grid gap-0.5 text-cap">
              <span className="truncate font-semibold" title={label(x)}>{label(x)}</span>
              <span className="grid grid-cols-[70px_1fr_52px] items-center gap-1.5"><span className="text-mute">{t('whole day')}</span>{bar(x.meanChangeC)}<span className="text-end tabular-nums">{(x.meanChangeC ?? 0) >= 0 ? '+' : ''}{x.meanChangeC} °C</span></span>
              {x.hottestHour?.meanChangeC != null && <span className="grid grid-cols-[70px_1fr_52px] items-center gap-1.5"><span className="text-mute">{t('hottest hour')}</span>{bar(x.hottestHour.meanChangeC)}<span className="text-end tabular-nums">{x.hottestHour.meanChangeC >= 0 ? '+' : ''}{x.hottestHour.meanChangeC} °C</span></span>}
            </div>
          ))}
          <span className="text-cap text-mute">{t('Red: warmer than now; blue: cooler. Tested on a copy of the site, the maps are unchanged.')}</span>
        </div>
      )}
      {checks.length > 0 && (
        <div className="grid gap-1">
          <b className="text-cap font-semibold uppercase tracking-[.06em] text-mute">{t('Checked against measured data (error, °C)')}</b>
          {checks.map(({ d, r }) => {
            const now = r.current?.rmse ?? 0, nw = r.withChange?.rmse ?? 0, mx = Math.max(now, nw, 1)
            return (
              <span key={d} className="grid grid-cols-[34px_1fr] items-center gap-1.5 text-cap">
                <b>{d}</b>
                <span className="grid gap-0.5">
                  <span className="flex items-center gap-1"><i className="block h-2 rounded-full bg-mute/50" style={{ width: `${(70 * now) / mx}%` }} />{now} {t('now')}</span>
                  <span className="flex items-center gap-1"><i className="block h-2 rounded-full" style={{ width: `${(70 * nw) / mx}%`, background: nw <= now ? '#22c55e' : '#ef4444' }} />{nw} {t('with the change')}</span>
                </span>
              </span>
            )
          })}
        </div>
      )}
      <span className="flex flex-wrap items-center gap-x-3 text-cap text-mute">
        <span>{t('{n} searches', { n: a.searches.length })}</span><span>{t('{n} sandbox runs', { n: a.trials.length })}</span><span>{a.at.slice(0, 16).replace('T', ' ')}</span>
        {a.summary && <button className="link small" onClick={() => setMore(!more)}>{more ? t('Hide the reasoning') : t('Read the reasoning')}</button>}
      </span>
      {more && a.summary && <p className="m-0 rounded-lg bg-card px-2.5 py-2 text-meta leading-snug" dir="auto">{a.summary}</p>}
      {a.refused.length > 0 && <details className="text-cap text-mute"><summary className="cursor-pointer">{t('{n} values refused by the safety limits', { n: a.refused.length })}</summary>{a.refused.map((r) => <div key={r}>{r}</div>)}</details>}
    </div>
  )
}
