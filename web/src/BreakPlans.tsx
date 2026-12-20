import { useCallback, useEffect, useState } from 'react'
import { Check, Coffee, Pencil, Trash2 } from 'lucide-react'
import { api, type BreakPlans as Plans, type ZonePlan } from './api'
import { useT } from './lang'
import { Info } from './kit'

/** Breaks: for each heat zone, NIOSH's work/rest recommendation that the supervisor confirms or replaces (together or
 * staggered, during the zone's hours at risk or the whole shift), and lunch time to approve. Nothing applies until
 * confirmed; confirmed plans go to every worker in the zone (timetable, the agents, one wristband message per break). */
export function BreakPlans({ aid, canManage }: { aid: string; canManage: boolean }) {
  const { t } = useT()
  const [d, setD] = useState<Plans | null>(null)
  const [edit, setEdit] = useState<number | null>(null)
  const [err, setErr] = useState('')
  const load = useCallback(() => api.breaks(aid).then(setD, (e) => setErr((e as Error).message)), [aid])
  useEffect(() => { load() }, [load])
  const act = async (f: () => Promise<unknown>) => { setErr(''); try { await f(); setEdit(null); await load() } catch (e) { setErr((e as Error).message) } }
  if (!d) return null
  return (
    <div className="mt-2 grid gap-2">
      <h3 className="m-0 flex items-center gap-1.5">{t('Breaks')}
        <Info>{t('Nothing applies until a supervisor confirms it. A confirmed plan goes to every worker in the zone (from their wristband position): their timetable, the agents (rest counted, working through a break becomes a reason for the risk engine) and one wristband message when each break starts.')}</Info></h3>
      {err && <p className="error m-0">{err}</p>}
      {d.zones.map((z) => {
        const p = z.plan
        return (
          <div key={z.id} className="grid gap-1 rounded-lg border border-solid border-line px-2.5 py-2 text-meta">
            <span className="flex flex-wrap items-center gap-1.5">
              <b className="flex-1">{z.label}</b>
              {p ? <span className="text-ok">✓ {t('{w} min work / {r} min rest', { w: p.work, r: p.rest })} · {t(p.stagger === 'staggered' ? 'staggered ({g} groups)' : 'together', { g: p.groups })}</span>
                : <span className="text-[#f59e0b]">{t('Waiting for approval')}</span>}
            </span>
            <span className="text-mute">{z.niosh ? t('NIOSH recommends {w}/{r} for hard work', { w: z.niosh.work, r: z.niosh.rest }) : t('NIOSH: no rest needed for heat in this zone')}
              {' · '}{z.hours.length ? t('hours at risk: {h}', { h: z.hours.map((h) => `${String(+h.slice(0, 2) - 1).padStart(2, '0')}–${h.slice(0, 2)}`).join(', ') + ' h' }) : t('no hour at risk today')}</span>
            {p && <span className="text-cap text-mute">{p.source === 'niosh' ? t('NIOSH confirmed') : t('Own plan')} · {t(p.span === 'shift' ? 'the whole shift' : 'during the hours at risk')} · {p.by ?? ''} {p.at?.slice(11, 16) ?? ''}
              {p.belowNiosh && <b className="text-bad"> · {t('less rest than NIOSH ({n} min)', { n: p.nioshRest ?? 0 })}</b>}</span>}
            {canManage && edit !== z.id && <span className="flex flex-wrap gap-1.5">
              {z.niosh && <button className="small primary" onClick={() => act(() => api.breaksZone(aid, z.id, { source: 'niosh', work: z.niosh!.work, rest: z.niosh!.rest, stagger: p?.stagger ?? 'together', groups: p?.groups ?? 2, span: p?.span ?? 'risk' }))}>
                <Check size={12} className="me-1 align-[-2px]" />{t('Confirm NIOSH')}</button>}
              <button className="small" onClick={() => setEdit(z.id)}><Pencil size={12} className="me-1 align-[-2px]" />{t('Set my own')}</button>
              {p && <button className="small" onClick={() => act(() => api.breaksZoneDelete(aid, z.id))}><Trash2 size={12} className="me-1 align-[-2px]" />{t('Remove')}</button>}
            </span>}
            {edit === z.id && <PlanForm z={z} onCancel={() => setEdit(null)} onSave={(q) => act(() => api.breaksZone(aid, z.id, q))} />}
          </div>
        )
      })}
      {!d.zones.length && <p className="muted m-0">{t('No heat zones on this site yet.')}</p>}
      <Lunch aid={aid} d={d} canManage={canManage} act={act} />
    </div>
  )
}

function PlanForm({ z, onCancel, onSave }: { z: Plans['zones'][number]; onCancel: () => void; onSave: (q: ZonePlan) => void }) {
  const { t } = useT()
  const p = z.plan
  const [work, setWork] = useState(p?.work ?? z.niosh?.work ?? 45)
  const [stagger, setStagger] = useState<'together' | 'staggered'>(p?.stagger ?? 'together')
  const [groups, setGroups] = useState(p?.groups ?? 2)
  const [span, setSpan] = useState<'risk' | 'shift'>(p?.span ?? 'risk')
  const rest = 60 - work
  const below = z.niosh && rest < z.niosh.rest
  return (
    <div className="grid gap-1.5 rounded-lg bg-card2 p-2">
      <label className="flex flex-wrap items-center gap-1.5">{t('Each hour')}
        <select value={work} onChange={(e) => setWork(+e.target.value)}>
          {[60, 50, 45, 40, 35, 30, 20, 15].map((w) => <option key={w} value={w}>{w === 60 ? t('continuous work') : t('{w} min work / {r} min rest', { w, r: 60 - w })}</option>)}
        </select></label>
      <label className="flex flex-wrap items-center gap-1.5">{t('Breaks')}
        <select value={stagger} onChange={(e) => setStagger(e.target.value as 'together' | 'staggered')}>
          <option value="together">{t('together: the whole zone rests at once')}</option>
          <option value="staggered">{t('staggered: groups take turns, work goes on')}</option></select>
        {stagger === 'staggered' && <select value={groups} onChange={(e) => setGroups(+e.target.value)} aria-label={t('Groups')}>
          {[2, 3, 4].map((g) => <option key={g} value={g}>{t('{g} groups', { g })}</option>)}</select>}</label>
      <label className="flex flex-wrap items-center gap-1.5">{t('Applies')}
        <select value={span} onChange={(e) => setSpan(e.target.value as 'risk' | 'shift')}>
          <option value="risk">{t('during the hours at risk')}</option><option value="shift">{t('the whole shift')}</option></select></label>
      {below && <span className="text-bad">{t('Less rest than NIOSH recommends ({n} min). The risk engine still checks each worker against NIOSH at their measured effort.', { n: z.niosh!.rest })}</span>}
      <span className="flex gap-1.5">
        <button className="small primary" onClick={() => onSave({ source: z.niosh && rest === z.niosh.rest ? 'niosh' : 'custom', work, rest, stagger, groups, span })}>{t('Confirm this plan')}</button>
        <button className="small" onClick={onCancel}>{t('Cancel')}</button></span>
    </div>
  )
}

function Lunch({ aid, d, canManage, act }: { aid: string; d: Plans; canManage: boolean; act: (f: () => Promise<unknown>) => Promise<void> }) {
  const { t } = useT()
  const [start, setStart] = useState(d.lunch?.start ?? d.lunchProposal.start)
  const [end, setEnd] = useState(d.lunch?.end ?? d.lunchProposal.end)
  return (
    <div className="grid gap-1 rounded-lg border border-solid border-line px-2.5 py-2 text-meta">
      <span className="flex flex-wrap items-center gap-1.5"><Coffee size={14} /><b className="flex-1">{t('Lunch time')}</b>
        {d.lunch ? <span className="text-ok">✓ {d.lunch.start}–{d.lunch.end} · {d.lunch.by ?? ''}</span> : <span className="text-[#f59e0b]">{t('Waiting for approval')}</span>}</span>
      {canManage && <span className="flex flex-wrap items-center gap-1.5">
        <input type="time" value={start} onChange={(e) => setStart(e.target.value)} aria-label={t('Start')} /> –
        <input type="time" value={end} onChange={(e) => setEnd(e.target.value)} aria-label={t('End')} />
        <button className="small primary" onClick={() => act(() => api.breaksLunch(aid, start, end))}><Check size={12} className="me-1 align-[-2px]" />{d.lunch ? t('Change') : t('Approve')}</button>
        {d.lunch && <button className="small" onClick={() => act(() => api.breaksLunchDelete(aid))}>{t('Remove')}</button>}
      </span>}
      <span className="text-cap text-mute">{t('The midday ban is set below and confirmed each day.')}</span>
    </div>
  )
}
