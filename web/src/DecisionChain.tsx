import { ArrowDown, Brain, Gauge, HeartPulse, MessageSquareText, Sun, Thermometer, UserCheck } from 'lucide-react'
import type { ReactNode } from 'react'
import type { WorkerRow } from './api'
import { t as tr, type Lang } from './i18n'
import { LEVEL_COLOR } from './colors'
import { useT } from './lang'
import { instructionText } from './Assessment'

/** How one worker's decision was made, right now: what each agent found, which of it the risk engine counted as a
 * reason, the final level and the one instruction sent. Body values appear only when the engine sent them (medical
 * staff); supervisors see that the agent ran and the reasons it raised. */
export function DecisionChain({ w, lang }: { w: WorkerRow; lang: Lang }) {
  const { t } = useT()
  const fs = w.assessment?.factors ?? []
  const raised = (agents: string[]) => fs.filter((f) => agents.includes(f.agent) && f.severity >= 1).sort((x, y) => y.severity - x.severity)
  const fmt = (p: Record<string, unknown>) => Object.fromEntries(Object.entries(p).map(([k, v]) => [k, Array.isArray(v) ? v.join(', ') : v as string | number]))
  const m = w.measurements, wl = w.workload, ex = w.exposure, ac = w.acclim, ph = w.physio
  // the method names of "How effort in watts is calculated" (Workload & Activity page), one name everywhere
  const method = (k?: string | null) => (k ? `· ${tr(lang, `em.${k}`)}` : `· ${t('not estimated yet')}`)
  const body = t('body values: medical staff only')
  const steps: { icon: ReactNode; who: string; found: string; agents: string[] }[] = [
    { icon: <Gauge size={15} />, who: t('Workload & Activity agent'), agents: ['workload'],
      found: wl?.metabolicW ? `${t('Effort')} ${Math.round(wl.metabolicW)} W ${method(wl.mMethod)}` : t('Effort from the registered intensity (no motion or camera yet)') },
    { icon: <Sun size={15} />, who: t('Exposure & Recovery agent'), agents: ['exposure', 'site_rules'],
      found: ex ? `${t('Heat here')} ${ex.wbgt != null ? `WBGT ${ex.wbgt.toFixed(1)} °C` : '–'} · ${ex.restRequired ? t('rest {d} of {r} min', { d: ex.restDone, r: ex.restRequired }) : t('no rest needed yet')}` : t('No position or heat map yet') },
    { icon: <HeartPulse size={15} />, who: t('Physiology agent'), agents: ['physiological'],
      found: ph?.heart_rate?.now != null ? `${t('Heart rate')} ${ph.heart_rate.now} bpm${ph.heart_rate.trend ? ` · ${t(ph.heart_rate.trend)}` : ''}` : w.signal === 'lost' ? t('No signal from the wristband') : `${t('Body signs checked')} (${body})` },
    { icon: <UserCheck size={15} />, who: t('Acclimatization agent'), agents: ['acclimatization'],
      found: ac ? `${ac.acclimatized ? t('Used to the heat') : t('Not yet used to the heat')} · ${t('limit {l}', { l: ac.limit })}` : t('Not assessed yet') },
    { icon: <Thermometer size={15} />, who: t('Heat-strain model'), agents: [],
      found: m ? `${t('Estimated core temperature')} ${m.coreC.toFixed(1)} °C` : `${t('Core temperature estimated')} (${body})` },
  ]
  const lvl = w.assessment?.level ?? w.level
  const say = instructionText(w, lang)
  return (
    <div className="grid gap-1.5 text-meta">
      {steps.map((s) => {
        const r = raised(s.agents)
        return (
          <div key={s.who} className="grid grid-cols-[auto_minmax(0,1fr)] gap-2 rounded-lg border border-solid border-line px-2.5 py-1.5"
            style={r.length ? { borderColor: LEVEL_COLOR[Math.min(3, r[0].severity)] } : undefined}>
            <span className="mt-0.5 text-mute">{s.icon}</span>
            <span className="grid gap-0.5">
              <b>{s.who}</b><span>{s.found}</span>
              {r.map((f, i) => <span key={i} className="flex items-center gap-1.5"><i className="h-2 w-2 flex-none rounded-full" style={{ background: LEVEL_COLOR[Math.min(3, f.severity)] }} />
                <span>{t('Reason for the risk engine')}: {tr(lang, `f.${f.code}`, fmt(f.params))}</span></span>)}
            </span>
          </div>
        )
      })}
      <ArrowDown size={16} className="justify-self-center text-mute" aria-hidden />
      <div className="grid grid-cols-[auto_minmax(0,1fr)] gap-2 rounded-lg px-2.5 py-2" style={{ background: `${LEVEL_COLOR[Math.min(3, lvl)]}22`, border: `1.5px solid ${LEVEL_COLOR[Math.min(3, lvl)]}` }}>
        <Brain size={15} className="mt-0.5" />
        <span className="grid gap-0.5"><b>{t('Risk engine · final decision')}</b>
          <span><b>{tr(lang, `level.${Math.min(3, lvl)}`)}</b>{w.assessment ? ` · ${(() => { const n = fs.filter((f) => f.severity >= 1).length; return n === 1 ? t('one reason weighed') : n ? t('{n} reasons weighed', { n }) : t('no reason for an alert') })()} · ${t('confidence {c} %', { c: Math.round(w.assessment.confidence * 100) })}` : ''}</span></span>
      </div>
      {say && <>
        <ArrowDown size={16} className="justify-self-center text-mute" aria-hidden />
        <div className="grid grid-cols-[auto_minmax(0,1fr)] gap-2 rounded-lg border border-solid border-line px-2.5 py-1.5">
          <MessageSquareText size={15} className="mt-0.5 text-mute" />
          <span className="grid gap-0.5"><b>{t('Instructions agent · instruction sent')}</b><span>{say}</span></span>
        </div>
      </>}
    </div>
  )
}
