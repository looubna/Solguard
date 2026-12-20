import { useEffect, useState } from 'react'
import { Check, PenLine, Save, ScanSearch, Spline, Trash2, X } from 'lucide-react'
import { api, follow, type AreaType, type WorkArea } from './api'
import { useT } from './lang'
import { Info } from './kit'

/** Site work areas on the Camera Coverage page: found in the drone survey (image model + 3D model) as candidates to
 * confirm, or drawn by hand. Confirmed areas set where the camera plan looks first, with a priority per kind. */

export const AREA_TYPES: AreaType[] = ['excavation', 'storage', 'loading', 'work', 'road']
export const AREA_COLOR: Record<AreaType, string> = { excavation: '#f97316', storage: '#facc15', loading: '#ec4899', work: '#22d3ee', road: '#d946ef' }
export const AREA_LABEL: Record<AreaType, string> = { excavation: 'Excavation', storage: 'Material storage', loading: 'Loading and unloading', work: 'Construction work area', road: 'Access road' }
export type Level = 'high' | 'medium' | 'normal'

/** What the drone survey showed for a found area, and who found it, in the dashboard language. */
export function whyText(t: ReturnType<typeof useT>['t'], a: WorkArea): string {
  const w = a.why
  if (!w) return ''
  const what = w.code === 'below' ? t('{m} m below the ground around it', { m: w.v ?? '?' })
    : w.code === 'pile' ? t('piles about {m} m high', { m: w.v ?? '?' })
    : w.code === 'vehicle' ? t('a vehicle-sized object on open ground')
    : w.code === 'strip' ? t('a long flat strip of bare soil')
    : t('{p} % bare soil or site sheeting', { p: w.v ?? '?' })
  const who = a.method === '3d' ? t('3D model and colours') : a.method === 'both' ? t('image model and 3D model') : t('image model, checked with the 3D model')
  return `${who}: ${what}`
}

export function WorkAreas({ aid, areas, last, searching, canManage, onChanged, sel, onSel, drawing, onDraw, prio, onPrio, editing, onEdit, onSaveOutline }: {
  aid: string; areas: WorkArea[]; last: { at: string; candidates: number } | null | undefined; searching: string | null; canManage: boolean
  onChanged: () => void; sel: string | null; onSel: (id: string) => void; drawing: AreaType | null; onDraw: (t: AreaType | null) => void
  prio: Record<AreaType, Level>; onPrio: (k: AreaType, l: Level) => void
  editing: string | null; onEdit: (id: string | null) => void; onSaveOutline: () => void
}) {
  const { t } = useT()
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [kind, setKind] = useState<AreaType>('excavation')
  const run = async (start: () => Promise<{ jobId: string }>) => {
    setErr(''); setBusy(true)
    try {
      const { jobId } = await start()
      window.dispatchEvent(new Event('solguard:runs-changed'))   // shown in the top bar, with Stop
      await follow(jobId, () => undefined)
      onChanged()
    } catch (e) { if (!/^Stopped by /.test((e as Error).message)) setErr((e as Error).message) } finally { setBusy(false) }
  }
  // a search started earlier (or in another tab) is followed, not started twice
  useEffect(() => { if (searching && !busy) run(async () => ({ jobId: searching })) }, [searching])  // eslint-disable-line react-hooks/exhaustive-deps
  const save = async (a: Partial<WorkArea>) => {
    setErr('')
    try { await api.areaSave(aid, a); onChanged() } catch (e) { setErr((e as Error).message) }
  }
  const drop = async (id: string) => {
    setErr('')
    try { await api.areaDelete(aid, id); onChanged() } catch (e) { setErr((e as Error).message) }
  }
  const groups: [string, WorkArea[]][] = [
    [t('To check: found in the drone survey'), areas.filter((a) => a.status === 'candidate')],
    [t('Confirmed work areas'), areas.filter((a) => a.status === 'confirmed')],
    [t('Rejected'), areas.filter((a) => a.status === 'rejected')],
  ]
  const todo = groups[0][1]
  return (
    <div className="grid gap-3 text-body">
      {err && <p role="alert" className="m-0 rounded-lg border border-solid border-bad/40 bg-bad/10 px-3 py-2 text-bad">{err}</p>}
      {canManage && (
        <div className="grid gap-1.5 rounded-lg border border-solid border-line p-2">
          <span className="flex items-center gap-1.5"><ScanSearch size={14} /><b className="text-meta">{t('Find work areas in the drone survey')}</b>
            <Info>{t('An image model reads the drone photo and suggests excavations, material storage, loading areas, construction work areas and access roads. The 3D model then checks each one and draws its outline: a pit lies below the ground around it, a pile stands above it, a road is a long flat strip of bare soil. Every result is a suggestion: confirm, correct or reject it. Loading areas are often missed: draw them.')}</Info></span>
          <span className="flex flex-wrap items-center gap-1.5">
            <button className="small primary" disabled={busy} onClick={() => run(() => api.areaSearch(aid))}>{busy ? t('Looking…') : t('Find work areas')}</button>
            <span className="text-cap text-mute">{last ? t('Last search: {n} found', { n: last.candidates }) : t('About a minute. Nothing to upload.')}</span>
          </span>
          <span className="flex flex-wrap items-center gap-1.5 border-0 border-t border-solid border-line pt-1.5">
            <select value={kind} onChange={(e) => setKind(e.target.value as AreaType)} aria-label={t('Kind of area')}>
              {AREA_TYPES.map((k) => <option key={k} value={k}>{t(AREA_LABEL[k])}</option>)}
            </select>
            <button className={`small ${drawing ? 'primary' : ''}`} onClick={() => onDraw(drawing ? null : kind)}><PenLine size={12} className="me-1 align-[-2px]" />{drawing ? t('Cancel drawing') : t('Draw an area')}</button>
          </span>
        </div>
      )}

      <div className="grid gap-1">
        <b className="flex items-center gap-1.5 text-cap uppercase tracking-[.06em] text-mute">{t('Priority for the camera plan')}
          <Info>{t('High: cameras must see the work clearly enough for the Workload & Activity agent to tell what is being done. Medium: clearly enough to spot workers. Normal: no target. Only confirmed areas count.')}</Info></b>
        {AREA_TYPES.map((k) => (
          <label key={k} className="flex items-center gap-2 text-meta">
            <i className="h-3 w-3 flex-none rounded-sm" style={{ background: AREA_COLOR[k] }} /><span className="flex-1">{t(AREA_LABEL[k])}</span>
            <select value={prio[k]} disabled={!canManage} onChange={(e) => onPrio(k, e.target.value as Level)}>
              <option value="high">{t('High')}</option><option value="medium">{t('Medium')}</option><option value="normal">{t('Normal')}</option>
            </select>
          </label>
        ))}
      </div>

      {groups.map(([title, list], gi) => list.length > 0 && (
        <div key={title} className="grid gap-1">
          <b className="flex items-center gap-1.5 text-cap uppercase tracking-[.06em] text-mute"><span className="flex-1">{title} ({list.length})</span>
            {gi === 0 && canManage && todo.length > 1 && <button className="small" onClick={async () => { for (const a of todo) await api.areaSave(aid, { ...a, status: 'confirmed' }).catch(() => undefined); onChanged() }}>{t('Confirm all')}</button>}</b>
          {list.map((a) => (
            <div key={a.id} onClick={() => onSel(a.id)} className={`grid cursor-pointer gap-0.5 rounded-lg border border-solid px-2 py-1.5 ${a.id === sel ? 'border-accent bg-accent/8' : 'border-line'}`}>
              <span className="flex items-center gap-1.5">
                <i className={`h-3 w-3 flex-none rounded-sm ${a.status === 'candidate' ? 'border-2 border-dashed bg-transparent' : ''}`} style={a.status === 'candidate' ? { borderColor: AREA_COLOR[a.type] } : { background: AREA_COLOR[a.type] }} />
                <b className="text-meta">{a.id}</b>
                {canManage && a.status !== 'rejected'
                  ? <select className="min-w-0 flex-1" value={a.type} onClick={(e) => e.stopPropagation()} onChange={(e) => save({ ...a, type: e.target.value as AreaType })} aria-label={t('Kind of area')}>
                      {AREA_TYPES.map((k) => <option key={k} value={k}>{t(AREA_LABEL[k])}</option>)}</select>
                  : <span className="flex-1 text-meta">{t(AREA_LABEL[a.type])}</span>}
                <span className="text-cap text-mute">{Math.round(a.areaM2).toLocaleString()} m²</span>
                {canManage && a.status !== 'confirmed' && <button className="small" title={t('Confirm')} aria-label={t('Confirm')} onClick={(e) => (e.stopPropagation(), save({ ...a, status: 'confirmed' }))}><Check size={13} className="text-ok" /></button>}
                {canManage && a.status === 'candidate' && <button className="small" title={t('Reject')} aria-label={t('Reject')} onClick={(e) => (e.stopPropagation(), save({ ...a, status: 'rejected' }))}><X size={13} className="text-bad" /></button>}
                {canManage && a.status !== 'candidate' && <button className="small" title={t('Remove')} aria-label={t('Remove')} onClick={(e) => (e.stopPropagation(), drop(a.id))}><Trash2 size={13} /></button>}
              </span>
              {a.why && <span className="text-cap text-mute">{whyText(t, a)}</span>}
              {canManage && a.status !== 'rejected' && a.id === sel && (editing === a.id
                ? <span className="grid gap-1 pt-1" onClick={(e) => e.stopPropagation()}>
                    <span className="text-cap text-sky">{t('Drag the corners on the map to make the area larger or smaller. Drag the middle of an edge to add a corner; right-click a corner to remove it.')}</span>
                    <span className="flex gap-1.5">
                      <button className="small primary" onClick={onSaveOutline}><Save size={12} className="me-1 align-[-2px]" />{t('Save outline')}</button>
                      <button className="small" onClick={() => onEdit(null)}>{t('Cancel')}</button></span>
                  </span>
                : <button className="small justify-self-start" onClick={(e) => (e.stopPropagation(), onEdit(a.id))}><Spline size={12} className="me-1 align-[-2px]" />{t('Change outline')}</button>)}
            </div>
          ))}
        </div>
      ))}
      {!areas.length && <span className="text-meta text-mute">{t('No work areas yet. Find them in the drone survey or draw them; without them the plan relies on heat maps and worker data.')}</span>}
    </div>
  )
}
