import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { CircleX, Pause, Play, ScrollText, Square, Trash2, X } from 'lucide-react'
import { api, type AnalysisItem } from './api'
import { useT, duration } from './lang'
import { card } from './kit'
import { stageText } from './NewAnalysis'
import { searchText } from './CamInventory'

/** A build running (or failed today) in the top bar: its step, a bar that fills as it goes, and its log.
 * search: the site's camera search instead of its build, with the same Pause / Resume / Discard. */
export function RunPill({ a, name, canStop, onChanged, onHide, search }: { a: AnalysisItem; name: string; canStop: boolean; onChanged: () => void; onHide: (jid: string) => void; search?: boolean }) {
  const { t } = useT()
  const job = (search ? a.search : a.job)!
  const [open, setOpen] = useState(false)
  const [ask, setAsk] = useState(false)   // "Pause or discard?" before stopping: no accidental stops
  const [err, setErr] = useState('')
  const [stopping, setStopping] = useState(false)
  const failed = job.stage === 'error'
  const paused = job.stage === 'paused'
  const pct = job.percent
  const areasJob = job.kind === 'areadetect'
  const text = failed ? (search ? (areasJob ? (job.stopped ? t('Work area search stopped') : t('Work area search failed')) : job.stopped ? t('Camera search stopped') : t('Camera search failed')) : job.stopped ? t('Build stopped') : t('Build failed'))
    : paused ? (search ? t('Camera search paused') : t('Paused')) : (stopping || job.stopping) ? t('Stopping…') : search ? (areasJob ? t('Finding work areas…') : searchText(job, t)) : stageText(job)
  const m = search && !failed && !paused && /photo (\d+) of (\d+)/.exec(job.detail ?? '')
  const short = m && !(stopping || job.stopping) ? t('Cameras: {i}/{n}', { i: m[1], n: m[2] }) : null   // the top bar is narrow: the full sentence is in the tooltip
  const resume = () => search ? api.detectResume(a.id) : api.resumeRun(a.id)
  const discard = () => search ? api.detectDiscard(a.id) : api.discardRun(a.id)
  const stop = async (mode: 'pause' | 'discard') => {
    setAsk(false); setStopping(true); setErr('')
    try { await api.jobStop(job.id, mode) } catch (e) { setStopping(false); setErr((e as Error).message) }
    onChanged()
  }
  const act = async (f: () => Promise<unknown>) => {
    setErr('')
    try { await f(); setStopping(false) } catch (e) { setErr((e as Error).message) }
    onChanged()
  }
  return (
    <>
      <span className={`run-pill flex items-center gap-2 rounded-full border border-solid py-1 pe-1 ps-3 ${failed ? 'run-keep min-w-0 max-w-[280px] flex-none border-bad/50 bg-bad/10' : paused ? 'run-keep run-paused flex-none border-accent/40 bg-accent/8' : ask ? 'run-keep flex-none border-line bg-card' : 'min-w-[240px] max-w-[480px] flex-1 border-line bg-card'}`}
        title={failed ? job.error : text}>
        {failed && <CircleX size={14} className="flex-none text-bad" />}
        {!ask && <span className="grid min-w-0 flex-1 gap-1">
          {paused
            ? <span className="flex items-center gap-1 whitespace-nowrap text-meta font-semibold text-accent" title={`${name}: ${text}${pct != null ? ` (${pct} %)` : ''}`}><Pause size={12} />{text}{pct != null ? ` · ${pct} %` : ''}</span>
            : search ? <span className="truncate text-meta" title={`${name}: ${text}`}>{short ?? text}</span>
            : <span className="truncate text-meta"><b className="font-semibold">{name}</b>{a.date ? ` · ${a.date}` : ''}: {text}</span>}
          {!failed && !paused && (
            <span className="relative block h-1.5 overflow-hidden rounded-full bg-card2" role="progressbar" aria-label={t('Progress')}
              aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct ?? undefined}>
              {pct != null
                ? <span className="absolute inset-y-0 start-0 rounded-full bg-accent transition-[width] duration-700" style={{ width: `${Math.max(2, pct)}%` }} />
                : <span className="bar-indet absolute inset-y-0 w-1/3 rounded-full bg-accent/70" />}
            </span>
          )}
        </span>}
        {!failed && !paused && !search && !ask && pct != null && <span className="flex-none text-meta tabular-nums text-mute">{pct} %{!paused && job.leftS ? ` · ${t('{d} left', { d: duration(job.leftS) })}` : ''}</span>}
        {paused && canStop && <>
          <button className="small flex-none !rounded-full !border-accent !bg-accent !text-white" onClick={() => act(resume)}><Play size={11} className="me-1 inline align-[-1px] fill-white" />{t('Resume')}</button>
          <button className="small flex-none !rounded-full" onClick={() => act(discard)} title={t('Throws this run away for good')}><Trash2 size={12} className="me-1 inline align-[-2px] text-bad" />{t('Discard')}</button>
        </>}
        {!failed && !paused && canStop && !(stopping || job.stopping) && (ask
          ? <span className="flex flex-none items-center gap-1 text-meta">
              {!job.noPause && <button className="small !rounded-full" onClick={() => stop('pause')} title={t('Keeps everything done so far: resume it later')}><Pause size={11} className="me-1 inline align-[-1px]" />{t('Pause')}</button>}
              <button className="small !rounded-full !border-bad !bg-bad !text-white" onClick={() => stop('discard')} title={t('Throws this run away for good')}><Trash2 size={12} className="me-1 inline align-[-2px]" />{t('Discard')}</button>
              <button className="small !rounded-full" onClick={() => setAsk(false)}><Play size={11} className="me-1 inline align-[-1px]" />{t('Resume')}</button></span>
          : <button className="small flex-none !rounded-full" onClick={() => setAsk(true)} title={t('Pause or stop this run')}><Square size={11} className="me-1 inline align-[-1px] fill-bad text-bad" />{t('Stop')}</button>)}
        {err && <span className="flex-none text-meta text-bad" role="alert">{err}</span>}
        <button className="small flex-none !rounded-full" onClick={() => setOpen(true)} aria-label={t('Show the log')} title={t('Show the log')}>
          <ScrollText size={13} className={`${paused ? '' : 'me-1'} inline align-[-2px]`} />{!paused && !ask && t('Logs')}</button>
        {failed && <button className="grid h-6 w-6 flex-none place-items-center rounded-full border-0 bg-transparent p-0 text-mute hover:bg-card2" onClick={() => onHide(job.id)}
          aria-label={t('Hide')} title={t('Hide')}><X size={13} /></button>}
      </span>
      {open && <LogWindow jid={job.id} title={name} error={failed ? job.error : undefined} onClose={() => setOpen(false)} />}
    </>
  )
}

function LogWindow({ jid, title, error, onClose }: { jid: string; title: string; error?: string; onClose: () => void }) {
  const { t } = useT()
  const [lines, setLines] = useState<string[] | null>(null)
  const [err, setErr] = useState('')
  const end = useRef<HTMLDivElement>(null)
  useEffect(() => {
    let live = true
    const load = () => api.jobLog(jid).then((r) => live && (setLines(r.lines), setErr('')), (e: Error) => live && setErr(e.message))
    load()
    const id = window.setInterval(load, 3000)   // follows the build while the window is open
    return () => { live = false; window.clearInterval(id) }
  }, [jid])
  useEffect(() => { end.current?.scrollIntoView({ block: 'end' }) }, [lines?.length])
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  return createPortal(
    <div className="fixed inset-0 z-[3000] grid place-items-center bg-black/40 p-4" onClick={onClose}>
      <section role="dialog" aria-label={t('Build log')} className={`${card} sg-enter grid max-h-[80vh] w-[min(760px,100%)] grid-rows-[auto_minmax(0,1fr)] overflow-hidden`} onClick={(e) => e.stopPropagation()}>
        <header className="flex items-center gap-2 border-0 border-b border-solid border-line px-4 py-3">
          <ScrollText size={17} className="text-accent" />
          <b className="min-w-0 flex-1 truncate text-title">{t('Build log')} · {title}</b>
          <button onClick={onClose} aria-label={t('Close')} className="grid h-8 w-8 place-items-center rounded-md border-0 bg-transparent p-0 text-mute hover:bg-card2"><X size={18} /></button>
        </header>
        <div className="overflow-auto bg-card2 px-4 py-3" dir="ltr">
          {error && <p className="m-0 mb-2 rounded-lg border border-solid border-bad/40 bg-bad/10 px-2.5 py-2 text-body text-bad">{error}</p>}
          {err ? <p className="error m-0">{err}</p> : lines == null ? <p className="busy m-0">{t('Loading…')}</p>
            : lines.length === 0 ? <p className="m-0 text-mute">{t('No log lines yet.')}</p>
            : <pre className="m-0 whitespace-pre-wrap break-words font-mono text-meta leading-relaxed">{lines.join('\n')}</pre>}
          <div ref={end} />
        </div>
      </section>
    </div>,
    document.body,
  )
}
