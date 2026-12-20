import { useRef, useState } from 'react'
import { FolderOpen, Plus, X } from 'lucide-react'
import { api, type AnalysisItem } from './api'
import { useT } from './lang'

type DirHandle = { getFileHandle: (n: string, o: { create: boolean }) => Promise<{ createWritable: () => Promise<WritableStream> }> }
const pickFolder = (window as unknown as { showDirectoryPicker?: (o?: object) => Promise<DirHandle> }).showDirectoryPicker

/** Top bar: "New analysis" (save every project as a ZIP, then delete it: the dashboard starts empty) and
 * "Open a saved project" (load such a ZIP again). */
export function ProjectButtons({ list, onCleared, onOpened, canManage }: {
  list: AnalysisItem[]; onCleared: () => void; onOpened: (id: string) => void; canManage: boolean
}) {
  const { t } = useT()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState<string | null>(null)
  const [err, setErr] = useState('')
  const [sure, setSure] = useState(false)   // "Start new without saving" asks once more
  const file = useRef<HTMLInputElement>(null)
  if (!canManage) return null

  const saveAll = async () => {
    setErr('')
    let dir: DirHandle | null = null
    if (pickFolder) {
      try { dir = await pickFolder({ id: 'solguard-projects', mode: 'readwrite' }) } catch { return }   // cancelled: nothing saved, nothing deleted
    }
    try {
      for (const [i, p] of list.entries()) {
        if (!p.ready && !p.job) { await api.deleteProject(p.id); continue }   // an empty leftover (no model yet): nothing to save
        setBusy(t('Saving {n} ({i} of {k})…', { n: p.name, i: i + 1, k: list.length }))
        const r = await fetch(api.packageUrl(p.id), { credentials: 'include' })
        if (!r.ok) throw new Error(t('Could not save {n}: {e}', { n: p.name, e: await r.text() }))
        const name = /filename="([^"]+)"/.exec(r.headers.get('content-disposition') ?? '')?.[1] ?? `${p.id}.zip`
        if (dir) {
          const w = await (await dir.getFileHandle(name, { create: true })).createWritable()
          await r.body!.pipeTo(w)   // written to disk as it arrives; finishes only when the file is complete
        } else {
          const a = document.createElement('a')
          a.href = URL.createObjectURL(await r.blob()); a.download = name; a.click()
          setTimeout(() => URL.revokeObjectURL(a.href), 60000)
        }
        setBusy(t('Saved. Deleting {n} from the dashboard…', { n: p.name }))
        await api.deleteProject(p.id)
      }
      try { for (const k of ['heat-command-last', 'flight-site-name']) localStorage.removeItem(k) } catch { /* private window */ }   // the next project starts from a blank Site step
      setOpen(false)
      onCleared()
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  const dropAll = async () => {   // start new without saving: the projects are deleted for good
    setErr('')
    try {
      for (const p of list) {
        setBusy(t('Deleting {n}…', { n: p.name }))
        await api.deleteProject(p.id)
      }
      try { for (const k of ['heat-command-last', 'flight-site-name']) localStorage.removeItem(k) } catch { /* private window */ }
      setOpen(false); setSure(false)
      onCleared()
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(null)
    }
  }

  const load = async (f: File | undefined) => {
    if (!f) return
    setErr(''); setBusy(t('Opening {n}…', { n: f.name }))
    try {
      const { analysisId } = await api.importProject(f)
      onOpened(analysisId)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(null)
      if (file.current) file.current.value = ''
    }
  }

  return (
    <>
      <button className="flex h-9 flex-none items-center gap-1.5 whitespace-nowrap rounded-full border border-solid border-line bg-card2 px-3 text-meta font-semibold text-ink hover:border-accent/50"
        onClick={() => file.current?.click()} disabled={!!busy} title={t('Open a saved project (ZIP)')}>
        <FolderOpen size={16} /><span className="max-[1100px]:sr-only">{t('Open project')}</span></button>
      <input ref={file} type="file" accept=".zip,application/zip" hidden onChange={(e) => load(e.target.files?.[0])} />
      <button className="flex h-9 flex-none items-center gap-1.5 whitespace-nowrap rounded-full border border-solid border-accent bg-accent px-3 text-meta font-semibold text-white hover:brightness-110"
        onClick={() => (setErr(''), setSure(false), setOpen(true))} disabled={!!busy}>
        <Plus size={16} />{t('New analysis')}</button>
      {busy && !open && <span className="flex-none text-meta text-mute" role="status">{busy}</span>}
      {err && !open && <span className="flex-none text-meta text-bad" role="alert">{err}</span>}
      {open && (
        <div className="fixed inset-0 z-[3000] grid place-items-center bg-black/40 p-4" onClick={() => !busy && setOpen(false)}>
          <div className="sg-enter grid w-[440px] max-w-full gap-3 rounded-2xl bg-card p-5 shadow-card" role="dialog" aria-modal="true" aria-label={t('New analysis')} onClick={(e) => e.stopPropagation()}>
            <div className="flex items-center justify-between">
              <b className="text-title">{t('New analysis')}</b>
              <button className="grid h-7 w-7 place-items-center rounded-md border-0 bg-transparent p-0 text-mute hover:text-ink" onClick={() => setOpen(false)} disabled={!!busy} aria-label={t('Close')}><X size={16} /></button>
            </div>
            {list.length === 0 ? <p className="m-0 text-body text-mute">{t('The dashboard is already empty.')}</p> : <>
              <p className="m-0 text-body">{t('Save the current project to your computer first. Once it is saved, it is deleted from the dashboard and you start empty.')}</p>
              <ul className="m-0 grid gap-1 rounded-lg border border-solid border-line bg-card2 px-3 py-2 text-meta">
                {list.map((p) => <li key={p.id} className="flex list-none justify-between gap-2"><b className="truncate">{p.name}</b><span className="text-mute">{!p.ready && !p.job ? t('empty, not saved') : p.date}</span></li>)}
              </ul>
              <p className="m-0 text-meta text-mute">{t('Open it again any time with “Open project” and the ZIP file.')}</p>
            </>}
            {busy && <p className="m-0 text-meta text-accent" role="status">{busy}</p>}
            {err && <p className="m-0 text-meta text-bad" role="alert">{err}</p>}
            {sure && <p className="m-0 rounded-lg border border-solid border-bad/40 bg-bad/10 px-3 py-2 text-meta text-bad" role="alert">{t('Delete {n} without saving? This cannot be undone.', { n: list.map((p) => p.name).join(', ') })}</p>}
            <div className="flex flex-wrap justify-end gap-2">
              {list.length > 0 && (sure
                ? <button className="me-auto border-bad bg-bad text-white hover:brightness-110" onClick={dropAll} disabled={!!busy}>{t('Yes, delete without saving')}</button>
                : <button className="me-auto text-bad" onClick={() => setSure(true)} disabled={!!busy}>{t('Start new without saving')}</button>)}
              <button onClick={() => (sure ? setSure(false) : setOpen(false))} disabled={!!busy}>{t('Cancel')}</button>
              {list.length > 0
                ? <button className="primary" onClick={saveAll} disabled={!!busy}>{t('Save and start new')}</button>
                : <button className="primary" onClick={() => (setOpen(false), onCleared())}>{t('Start')}</button>}
            </div>
          </div>
        </div>
      )}
    </>
  )
}
