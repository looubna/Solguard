import { useEffect, useState } from 'react'
import { AlertTriangle, Check, Crosshair, ImageUp, Plus, X } from 'lucide-react'
import { api, follow, type CovState, type InvCamera } from './api'
import { stageText } from './NewAnalysis'
import { useT } from './lang'
import { ConfirmButton, FileInput } from './ui'
import { GREEN, Info, ORANGE, Pill, RED, SKY } from './kit'

/** Existing cameras of the site (Camera Coverage page): what the drone photos suggest, what the supervisor confirms
 * or adds by hand, and what is still unknown. Unknown stays unknown: the record is flagged, never filled in. */

/** The camera search's progress in the dashboard language ("Looking for cameras: photo 12 of 100"). */
export const searchText = (x: { stage: string; detail?: string; position?: number; waitS?: number }, t: ReturnType<typeof useT>['t']) => {
  const m = x.stage === 'camdetect' && /photo (\d+) of (\d+)/.exec(x.detail ?? '')
  return m ? t('Looking for cameras: photo {i} of {n}', { i: m[1], n: m[2] }) : x.stage === 'camdetect' ? t('Looking for cameras…') : stageText(x)
}

export type InvDraft = Partial<InvCamera> & { lat: number | null; lon: number | null }
type Num = 'heightM' | 'widthPx' | 'heightPx' | 'hfov' | 'vfov' | 'zoom' | 'pan' | 'tilt' | 'panMin' | 'panMax' | 'tiltMin' | 'tiltMax'

export const STATUS_COLOR = { candidate: ORANGE, confirmed: GREEN, rejected: RED } as const

export function blankCamera(lat: number | null, lon: number | null, heightM: number | null = null): InvDraft {
  return { lat, lon, heightM, name: '', type: null, widthPx: null, heightPx: null, hfov: null, vfov: null, zoom: null, pan: null, tilt: null,
    adjustable: null, panMin: null, panMax: null, tiltMin: null, tiltMax: null, nightVision: null, power: null, network: null, constraints: '', status: 'confirmed' }
}

export function Inventory({ aid, cams, canManage, onChanged, onPlace, placing, draft, setDraft, sel, onSel, sitePhotos, detecting }: {
  aid: string; cams: InvCamera[]; sitePhotos?: CovState['sitePhotos']; detecting?: string | null; canManage: boolean; onChanged: () => void
  onPlace: () => void; placing: boolean; draft: InvDraft | null; setDraft: (d: InvDraft | null) => void; sel: string | null; onSel: (id: string) => void
}) {
  const { t } = useT()
  const [busy, setBusy] = useState('')
  const [err, setErr] = useState('')
  const [files, setFiles] = useState<File[]>([])
  const [report, setReport] = useState<string>('')
  const save = async (d: InvDraft, status?: InvCamera['status']) => {
    setErr('')
    try { await api.inventorySave(aid, { ...d, status: status ?? d.status ?? 'confirmed' }); setDraft(null); onChanged() } catch (e) { setErr((e as Error).message) }
  }
  const run = async (start: () => Promise<{ jobId: string }>) => {
    setErr(''); setReport('')
    try {
      setBusy(t('Starting…'))
      const { jobId } = await start()
      window.dispatchEvent(new Event('solguard:runs-changed'))   // the top bar shows it with Pause / Discard
      const j = await follow(jobId, (x) => setBusy(searchText(x, t)))
      const r = (j as unknown as { result?: { candidates?: number; photos?: number; notes?: string[] } }).result
      setReport(r ? t('{c} candidate cameras in {p} photos.', { c: r.candidates ?? 0, p: r.photos ?? files.length }) + (r.notes?.length ? ` ${r.notes.join(' ')}` : '') : '')
      setFiles([])
      onChanged()
    } catch (e) { if (!/^Stopped by /.test((e as Error).message)) setErr((e as Error).message) } finally { setBusy('') }   // a stop is shown in the top bar
  }
  const detect = () => files.length ? run(() => api.detectCameras(aid, files)) : undefined
  const detectSite = () => run(() => api.detectSitePhotos(aid))
  // a search started earlier (or in another tab) is followed, not started twice
  useEffect(() => { if (detecting && !busy) run(async () => ({ jobId: detecting })) }, [detecting])  // eslint-disable-line react-hooks/exhaustive-deps
  const groups: [string, InvCamera[]][] = [
    [t('To check: found in the drone photos'), cams.filter((c) => c.status === 'candidate')],
    [t('Existing cameras'), cams.filter((c) => c.status === 'confirmed')],
    [t('Rejected'), cams.filter((c) => c.status === 'rejected')],
  ]
  return (
    <div className="grid gap-3 text-body">
      {err && <p role="alert" className="m-0 rounded-lg border border-solid border-bad/40 bg-bad/10 px-3 py-2 text-bad">{err}</p>}
      {canManage && !draft && (
        <div className="grid gap-2">
          <span className="flex flex-wrap items-center gap-1.5">
            <button className={`small ${placing ? 'primary' : ''}`} onClick={onPlace}><Plus size={13} className="me-1 align-[-2px]" />{t('Add existing camera')}</button>
            {placing && <span className="text-meta text-sky"><Crosshair size={12} className="me-1 align-[-2px]" />{t('Click the camera on the map or the 3D model.')}</span>}
          </span>
          <div className="grid gap-1.5 rounded-lg border border-solid border-line p-2">
            <span className="flex items-center gap-1.5"><ImageUp size={14} /><b className="text-meta">{t('Find cameras in drone photos')}</b>
              <Info>{t('A detector looks for security cameras in the photos and places each one on the 3D model from the photo position and gimbal angles. Every result is a suggestion: confirm or reject it. A camera that is not found may still be there: add it by hand.')}</Info></span>
            {sitePhotos && sitePhotos.count > 0 && (
              <span className="flex flex-wrap items-center gap-1.5">
                <button className="small primary" disabled={!!busy} onClick={detectSite}>{t('Look for cameras in the {n} site photos', { n: sitePhotos.count })}</button>
                <span className="text-cap text-mute">{sitePhotos.lastSearch ? t('Last search: {c} candidates in {p} photos', { c: sitePhotos.lastSearch.candidates, p: sitePhotos.lastSearch.photos }) : t('The photos given on Site & Drone, nothing to upload. About 30 s per photo.')}</span>
              </span>
            )}
            <span className="text-cap text-mute">{sitePhotos?.count ? t('Other photos (e.g. oblique close-ups of the cameras):') : t('The site photos are no longer available: upload drone photos here.')}</span>
            <FileInput accept=".jpg,.jpeg,image/jpeg" multiple disabled={!!busy} onChange={(e) => setFiles(Array.from(e.target.files ?? []))} />
            <button className="small justify-self-start" disabled={!files.length || !!busy} onClick={detect}>{t('Look for cameras')}</button>
            {busy && <span className="busy text-meta">{busy}</span>}
            {report && <span className="text-meta text-mute">{report}</span>}
          </div>
        </div>
      )}
      {draft && <CameraForm draft={draft} setDraft={setDraft} onSave={(d) => save(d)} onCancel={() => setDraft(null)} onPlace={onPlace} placing={placing} />}
      {groups.map(([title, list]) => list.length > 0 && (
        <div key={title} className="grid gap-1.5">
          <b className="text-cap uppercase tracking-[.06em] text-mute">{title} · {list.length}</b>
          {list.map((c) => <InvRow key={c.id} aid={aid} c={c} sel={sel === c.id} onSel={() => onSel(c.id)} canManage={canManage && !draft}
            onEdit={() => setDraft({ ...c })} onStatus={(s) => save({ ...c }, s)} onDelete={async () => { await api.inventoryDelete(aid, c.id); onChanged() }} />)}
        </div>
      ))}
      {!cams.length && !draft && <span className="text-meta text-mute">{t('No existing camera recorded. If the site has cameras, add them: the plan reuses them before buying new ones.')}</span>}
    </div>
  )
}

function InvRow({ aid, c, sel, onSel, canManage, onEdit, onStatus, onDelete }: {
  aid: string; c: InvCamera; sel: boolean; onSel: () => void; canManage: boolean; onEdit: () => void; onStatus: (s: InvCamera['status']) => void; onDelete: () => Promise<void>
}) {
  const { t } = useT()
  const src = c.source === 'detected' ? t('found in photos') : c.source === 'calibrated' ? t('calibrated by the Workload & Activity agent') : t('added by hand')
  return (
    <div className={`grid gap-1 rounded-lg border border-solid p-2 ${sel ? 'border-sky' : 'border-line'}`} onClick={onSel}>
      <span className="flex flex-wrap items-center gap-1.5">
        <b>{c.id}</b>{c.name && <span className="truncate">{c.name}</span>}
        <Pill c={STATUS_COLOR[c.status]}>{c.status === 'candidate' ? t('candidate') : c.status === 'confirmed' ? t('confirmed') : t('rejected')}</Pill>
        {c.status !== 'rejected' && <Pill c={c.verification === 'complete' ? GREEN : ORANGE}>{c.verification === 'complete' ? t('complete') : t('needs verification')}</Pill>}
        <span className="text-cap text-mute">{src}</span>
      </span>
      {c.detection && c.detection.views.length > 0 && (
        <span className="flex flex-wrap items-center gap-1.5">
          {c.detection.views.slice(0, 4).map((v) => <img key={v.crop} src={api.detectionCropUrl(aid, v.crop)} alt={t('Detection in {p}', { p: v.photo })} title={`${v.photo} · ${Math.round(v.confidence * 100)} %`}
            className="h-16 w-16 rounded border border-solid border-line object-cover" />)}
          <span className="text-cap text-mute">{t('Detector confidence {c} %', { c: Math.round(c.detection.confidence * 100) })}
            {c.detection.method ? ` · ${t(c.detection.method.startsWith('one photo') ? 'Approximate position (one photo): drag it to the exact spot' : 'Position from several photos')}${c.detection.errorM != null ? ` (± ${c.detection.errorM} m)` : ''}` : ` · ${t('Not placed: click its position on the map')}`}</span>
        </span>
      )}
      <span className="text-meta text-mute">
        {[c.type ? t(c.type === 'ptz' ? 'PTZ' : c.type === 'panoramic' ? 'panoramic' : 'fixed') : null,
          c.widthPx ? `${c.widthPx}×${c.heightPx ?? '?'} px` : null, c.hfov ? `${c.hfov}°${c.vfov ? ` × ${c.vfov}°` : ''}` : null,
          c.heightM != null ? `${c.heightM} m` : null, c.pan != null ? `${t('pan')} ${c.pan}° / ${t('tilt')} ${c.tilt ?? '?'}°` : null].filter(Boolean).join(' · ') || t('No details yet')}
      </span>
      {c.status !== 'rejected' && c.missing.length > 0 && (
        <span className="flex items-start gap-1 text-meta text-[#f59e0b]"><AlertTriangle size={13} className="mt-0.5 flex-none" />
          {c.blocking.length ? t('Not used in the plan until you enter: {f}', { f: c.blocking.map((x) => t(x)).join(', ') }) : t('Unknown: {f}', { f: c.missing.map((x) => t(x)).join(', ') })}</span>
      )}
      {canManage && (
        <span className="flex flex-wrap gap-1.5" onClick={(e) => e.stopPropagation()}>
          {c.status === 'candidate' && <><button className="small primary" onClick={onEdit}><Check size={12} className="me-1 align-[-2px]" />{t('Confirm and describe')}</button>
            <button className="small" onClick={() => onStatus('rejected')}><X size={12} className="me-1 align-[-2px]" />{t('Not a camera')}</button></>}
          {c.status === 'confirmed' && <button className="small" onClick={onEdit}>{t('Edit')}</button>}
          {c.status === 'rejected' && <button className="small" onClick={() => onStatus('candidate')}>{t('Undo')}</button>}
          {c.source !== 'calibrated' && <ConfirmButton label={t('Delete')} ask={t('Delete {id}?', { id: c.id })} onYes={onDelete} />}
        </span>
      )}
    </div>
  )
}

function CameraForm({ draft, setDraft, onSave, onCancel, onPlace, placing }: { draft: InvDraft; setDraft: (d: InvDraft) => void; onSave: (d: InvDraft) => void; onCancel: () => void; onPlace: () => void; placing: boolean }) {
  const { t } = useT()
  const set = (p: Partial<InvDraft>) => setDraft({ ...draft, ...p })
  const cal = draft.source === 'calibrated'
  const num = (k: Num, label: string, unit = '', step = 1, lock = false) => (
    <label className="grid gap-0.5"><span className="text-cap text-mute">{label}</span>
      <span className="flex items-center gap-1"><input type="number" step={step} className="w-full min-w-0" placeholder={t('unknown')} disabled={lock}
        value={draft[k] ?? ''} onChange={(e) => set({ [k]: e.target.value === '' ? null : +e.target.value } as Partial<InvDraft>)} />{unit && <span className="text-cap text-mute">{unit}</span>}</span></label>
  )
  const pick = <K extends 'type' | 'adjustable' | 'nightVision' | 'power' | 'network'>(k: K, label: string, opts: [string, string][]) => (
    <label className="grid gap-0.5"><span className="text-cap text-mute">{label}</span>
      <select value={(draft[k] as string | null) ?? ''} onChange={(e) => set({ [k]: e.target.value || null } as Partial<InvDraft>)}>
        <option value="">{t('unknown')}</option>{opts.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
      </select></label>
  )
  const yn: [string, string][] = [['yes', t('yes')], ['no', t('no')]]
  const adj = draft.adjustable === 'bracket' || draft.adjustable === 'motorized'
  return (
    <div className="grid gap-2 rounded-lg border border-solid border-sky/50 bg-sky/5 p-2.5">
      <b className="flex items-center gap-1.5">{draft.id ? t('Camera {id}', { id: draft.id }) : t('New existing camera')}
        <Info>{t('Enter what you know from the camera label or datasheet. Leave the rest empty: the camera is flagged “needs verification”, and it is used in the plan once its position, height, resolution, field of view and direction are known.')}</Info></b>
      <span className="flex flex-wrap items-center gap-1.5 text-meta text-mute">{draft.lat != null ? `${draft.lat.toFixed(6)}, ${draft.lon?.toFixed(6)}` : t('No position yet: click it on the map.')}
        <button className={`small ${placing ? 'primary' : ''}`} onClick={onPlace}><Crosshair size={12} className="me-1 align-[-2px]" />{draft.lat != null ? t('Move on the map') : t('Place on the map')}</button></span>
      <input placeholder={t('Name (e.g. gate camera)')} value={draft.name ?? ''} onChange={(e) => set({ name: e.target.value })} />
      <div className="grid grid-cols-3 gap-2 max-[520px]:grid-cols-2">
        {pick('type', t('Camera type'), [['fixed', t('fixed')], ['ptz', t('PTZ')], ['panoramic', t('panoramic')]])}
        {num('heightM', t('Mounting height'), 'm', 0.1)}
        {num('zoom', t('Optical zoom'), '×', 1)}
        {num('widthPx', t('Resolution width'), 'px', 1, cal)}
        {num('heightPx', t('Resolution height'), 'px', 1, cal)}
        {pick('nightVision', t('Night vision'), yn)}
        {num('hfov', t('Horizontal FOV'), '°', 0.5, cal)}
        {num('vfov', t('Vertical FOV'), '°', 0.5, cal)}
        <span />
        {num('pan', t('Pan (compass direction)'), '°', 1, cal)}
        {num('tilt', t('Tilt below horizon'), '°', 1, cal)}
        {pick('adjustable', t('Can it be re-aimed?'), [['no', t('no')], ['bracket', t('by hand (bracket)')], ['motorized', t('motorized (PTZ)')]])}
        {adj && <>{num('panMin', t('Pan from'), '°')}{num('panMax', t('Pan to'), '°')}<span />{num('tiltMin', t('Tilt from'), '°')}{num('tiltMax', t('Tilt to'), '°')}<span /></>}
        {pick('power', t('Power'), yn)}
        {pick('network', t('Network'), yn)}
      </div>
      <label className="grid gap-0.5"><span className="text-cap text-mute">{t('Installation constraints')}</span>
        <input placeholder={t('e.g. on the crane mast, cannot be moved before March')} value={draft.constraints ?? ''} onChange={(e) => set({ constraints: e.target.value })} /></label>
      <span className="flex gap-1.5">
        <button className="small primary" disabled={draft.lat == null} onClick={() => onSave({ ...draft, status: 'confirmed' })}><Check size={12} className="me-1 align-[-2px]" />{t('Save as existing camera')}</button>
        <button className="small" onClick={onCancel}>{t('Cancel')}</button>
      </span>
    </div>
  )
}

/** Plain-language reason for one camera of the plan. */
export function reasonText(t: (s: string, p?: Record<string, string | number>) => string, w: { code: string; uniqueM2?: number; uniqueHighM2?: number; pan?: number; tilt?: number; fromPan?: number; fromTilt?: number; blocking?: string[]; zoom?: number }, typeName?: string) {
  const u = (w.uniqueM2 ?? 0).toLocaleString(), h = (w.uniqueHighM2 ?? 0).toLocaleString()
  switch (w.code) {
    case 'retain': return t('Kept as it is: {u} m² of the work zones is seen by this camera only ({h} m² high priority).', { u, h })
    case 'reorient': return w.fromPan != null
      ? t('Re-aim from {fp}° / {ft}° to {p}° / {tl}° (within its limits): {u} m² of the work zones is then seen by this camera only.', { fp: Math.round(w.fromPan), ft: Math.round(w.fromTilt ?? 0), p: Math.round(w.pan ?? 0), tl: Math.round(w.tilt ?? 0), u })
      : t('Aim it at {p}° / {tl}° (within its limits): {u} m² of the work zones is then seen by this camera only.', { p: Math.round(w.pan ?? 0), tl: Math.round(w.tilt ?? 0), u })
    case 'install': return t('New {type}: needed for {u} m² of the work zones no other camera sees ({h} m² high priority).', { type: typeName ?? t('camera'), u, h })
    case 'not_needed': return t('Not needed to watch the workers: the other cameras already cover what it sees. It can stay for security.')
    case 'excluded': return t('Not simulated: enter {f}.', { f: (w.blocking ?? []).map((x) => t(x)).join(', ') })
    default: return ''
  }
}

export const ACTION_COLOR: Record<string, string> = { retain: GREEN, reorient: SKY, install: '#e879f9', 'not needed': '#94a3b8', 'not simulated': ORANGE }
