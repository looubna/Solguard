import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { AlertTriangle, CheckCircle2, Download, HelpCircle, MapPin, Upload, X } from 'lucide-react'
import { twinApi, twinQuality, type TwinQuality, type TwinQualityItem } from './api'
import { useT } from './lang'
import { card, GREEN, ORANGE, RED } from './kit'
import { useTwinTemplates, useTwinText } from './twinMessages'

/** The digital twin's automatic quality check, as users see it: one status and, when needed, one instruction per
 * problem with where it is. Numbers and the B1-B4 details stay in the developer view. */
const SURVEY_HEAD = 'id,role,x,y,z,crs,units,vertical_datum,geoid_separation_m,accuracy_h_m,accuracy_v_m,method,date'
const SURVEY_EXAMPLE = [SURVEY_HEAD, 'GCP1,check,331010.512,2777020.334,14.402,EPSG:32640,m,EGM96,,0.015,0.02,RTK GNSS,2026-11-18',
  'GCP2,check,331090.200,2777018.900,14.950,EPSG:32640,m,EGM96,,0.015,0.02,RTK GNSS,2026-11-18'].join('\n') + '\n'

/** A ground-control survey sent straight from the status panel (the same check as the developer view's B1). */
function SurveyUpload({ aid, onDone }: { aid: string; onDone: () => void }) {
  const { t } = useT()
  const tw = useTwinText()
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const send = async (f: File | undefined) => {
    if (!f) return
    setBusy(true); setMsg(null)
    const fd = new FormData()
    fd.append('survey', f)
    try { await twinApi.start(aid, 'b1', fd); setMsg({ ok: true, text: t('Survey received: the check is up to date.') }); onDone() }
    catch (e) { setMsg({ ok: false, text: tw((e as Error).message) }) }
    finally { setBusy(false) }
  }
  const blank = URL.createObjectURL(new Blob([SURVEY_EXAMPLE], { type: 'text/csv' }))
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
      <label className={`flex cursor-pointer items-center gap-1 text-meta font-semibold text-sky ${busy ? 'opacity-50' : ''}`}>
        <Upload size={13} />{busy ? t('Uploading…') : t('Upload survey (CSV)')}
        <input type="file" accept=".csv,text/csv" className="hidden" disabled={busy} onChange={(e) => { send(e.target.files?.[0]); e.target.value = '' }} />
      </label>
      <a href={blank} download="ground-control-survey.csv" className="flex items-center gap-1 text-meta text-mute"><Download size={13} />{t('Blank survey sheet')}</a>
      {msg && <span className={`w-full text-meta ${msg.ok ? 'text-good' : 'text-bad'}`}>{msg.text}</span>}
    </div>
  )
}

export function TwinStatus({ aid, onShow, canManage }: { aid: string; onShow: (lat: number, lon: number) => void; canManage: boolean }) {
  const { t } = useT()
  const [q, setQ] = useState<TwinQuality | null>(null)
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null)   // fixed: never clipped by the tile row
  const open = pos !== null
  const setOpen = (o: boolean) => {
    if (!o) return setPos(null)
    const r = (box.current!.querySelector("button") ?? box.current!).getBoundingClientRect(), w = Math.min(380, window.innerWidth * 0.85), rtl = document.documentElement.dir === 'rtl'
    setPos({ top: r.bottom + 6, left: Math.max(8, Math.min(window.innerWidth - w - 8, rtl ? r.left : r.right - w)) })
  }
  const box = useRef<HTMLDivElement>(null)
  const pop = useRef<HTMLDivElement>(null)
  const [ver, setVer] = useState(0)
  useEffect(() => { let live = true; twinQuality(aid).then((x) => { if (live) setQ(x) }, () => { if (live) setQ(null) }); return () => { live = false } }, [aid, ver])
  useEffect(() => setQ(null), [aid])
  useEffect(() => {
    if (!open) return
    const out = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node) && !pop.current?.contains(e.target as Node)) setOpen(false) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    const away = () => setPos(null)
    document.addEventListener('mousedown', out); document.addEventListener('keydown', esc); window.addEventListener('resize', away)
    return () => { document.removeEventListener('mousedown', out); document.removeEventListener('keydown', esc); window.removeEventListener('resize', away) }
  }, [open])
  if (!q) return null
  const look = { READY: { c: GREEN, icon: <CheckCircle2 size={16} />, label: t('Ready') },
    ACTION_REQUIRED: { c: q.blocking ? RED : ORANGE, icon: <AlertTriangle size={16} />, label: t('Action required') },
    UNABLE_TO_VERIFY: { c: '#94a3b8', icon: <HelpCircle size={16} />, label: t('Unable to verify') } }[q.status]
  return (
    <div ref={box} className="relative">
      <button onClick={() => setOpen(!open)} aria-expanded={open} title={t('Automatic check of the digital twin')}
        className="flex h-9 w-full items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-solid px-3 text-body font-semibold"
        style={{ color: look.c, borderColor: `${look.c}66`, background: `${look.c}14` }}>
        {look.icon}{t('Digital Twin')}: {look.label}
      </button>
      {open && createPortal(
        <div ref={pop} role="dialog" style={{ top: pos!.top, left: pos!.left }} className={`${card} sg-pop fixed z-[2000] grid w-[min(380px,85vw)] gap-2 p-3 text-start shadow-[0_12px_32px_rgba(0,0,0,.25)]`}>
          <div className="flex items-center gap-2">
            <b className="text-title" style={{ color: look.c }}>{look.label}</b><span className="flex-1" />
            <button onClick={() => setOpen(false)} aria-label={t('Close')} className="grid h-6 w-6 place-items-center border-0 bg-transparent p-0 text-mute"><X size={14} /></button>
          </div>
          <CheckBody q={q} aid={aid} canManage={canManage} onShow={(lat, lon) => (setOpen(false), onShow(lat, lon))} onChanged={() => setVer((v) => v + 1)} />
        </div>, document.body)}
    </div>
  )
}

/** The automatic check's findings and what to do (the chip's popover and the Digital Twin side panel). */
function CheckBody({ q, aid, canManage, onShow, onChanged }: { q: TwinQuality; aid: string; canManage: boolean; onShow: (lat: number, lon: number) => void; onChanged: () => void }) {
  const { t } = useT()
  const T = useTwinTemplates()
  const dir: Record<string, string> = { n: t('north'), ne: t('north-east'), e: t('east'), se: t('south-east'), s: t('south'), sw: t('south-west'), w: t('west'), nw: t('north-west'), c: t('central') }
  const say = (i: TwinQualityItem) => (i.code && T[i.code] ? T[i.code]({ ...(i.params ?? {}), ...(i.params?.where ? { where: dir[i.params.where] ?? i.params.where } : {}) }) : i.text ?? '')
  const todo = q.items.filter((i) => i.state === 'action').sort((a, b) => Number(b.critical) - Number(a.critical))
  const notes = q.items.filter((i) => i.state === 'unverified')
  const setVer = (f: (v: number) => number) => { f(0); onChanged() }
  const setOpen = (_: boolean) => undefined
  return (
    <>
          {q.status === 'READY' && <p className="m-0 text-body">{t('The digital twin is good to use for the heat map and camera planning.')}</p>}
          {q.blocking && <p className="m-0 text-body font-semibold text-bad">{t('Heat results for this site are not reliable until this is fixed.')}</p>}
          {todo.map((i) => (
            <div key={i.area + (i.params?.cam ?? '')} className="grid gap-1 rounded-lg bg-card2 px-2.5 py-2 text-body">
              <span>{say(i)}</span>
              {i.area === 'position' && canManage && <SurveyUpload aid={aid} onDone={() => setVer((v) => v + 1)} />}
              {i.where && <button onClick={() => (setOpen(false), onShow(i.where!.lat, i.where!.lon))} className="flex w-fit items-center gap-1 border-0 bg-transparent p-0 text-meta font-semibold text-sky"><MapPin size={13} />{t('Show on map')}</button>}
            </div>
          ))}
          {q.status === 'UNABLE_TO_VERIFY' && !todo.length && <p className="m-0 text-body">{t('Some information is missing, so the twin could not be checked:')}</p>}
          {notes.length > 0 && <ul className="m-0 grid gap-1.5 ps-4 text-meta text-mute">{notes.map((i) => <li key={i.area + (i.params?.cam ?? '')}>{say(i)}
            {i.area === 'position' && canManage && <div className="mt-1"><SurveyUpload aid={aid} onDone={() => setVer((v) => v + 1)} /></div>}</li>)}</ul>}
    </>
  )
}

/** The Digital Twin side panel: is the model of the site right, and what to fix (inline, not a popover). */
export function TwinCheckPanel({ aid, onShow, canManage }: { aid: string; onShow: (lat: number, lon: number) => void; canManage: boolean }) {
  const { t } = useT()
  const [q, setQ] = useState<TwinQuality | null>(null)
  const [ver, setVer] = useState(0)
  useEffect(() => { let live = true; setQ(null); twinQuality(aid).then((x) => { if (live) setQ(x) }, () => { if (live) setQ(null) }); return () => { live = false } }, [aid, ver])
  if (!q) return <p className="m-3 text-meta text-mute">{t('Loading…')}</p>
  const look = { READY: { c: GREEN, icon: <CheckCircle2 size={18} />, label: t('Ready') },
    ACTION_REQUIRED: { c: q.blocking ? RED : ORANGE, icon: <AlertTriangle size={18} />, label: t('Action required') },
    UNABLE_TO_VERIFY: { c: '#94a3b8', icon: <HelpCircle size={18} />, label: t('Unable to verify') } }[q.status]
  return (
    <div className="grid content-start gap-2 p-3">
      <div className="flex items-center gap-2 rounded-lg border border-solid px-3 py-2" style={{ color: look.c, borderColor: `${look.c}66`, background: `${look.c}14` }}>
        {look.icon}<b className="text-title">{t('Digital Twin')}: {look.label}</b></div>
      <CheckBody q={q} aid={aid} canManage={canManage} onShow={onShow} onChanged={() => setVer((v) => v + 1)} />
      <p className="m-0 text-cap text-mute">{t('Checked automatically after each drone survey: holes in the surface model, ground above the surface, photo coverage, position, heights, cameras and materials.')}</p>
    </div>
  )
}
