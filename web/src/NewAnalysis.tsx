import { CircleAlert, MapPin, Plus, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api, follow, type AnalysisItem, type ModelItem, type PhotoUpload, type WebodmTask } from './api'
import { hull } from './geo'
import { drawBoundary, mapRef, showPhotoArea } from './HeatMap'
import { tx, useT } from './lang'
import { FileInput } from './ui'
import { MorningRun } from './MorningRun'

interface Props { onClose: () => void; onDone: (id: string) => void; setDraft: (f: GeoJSON.Feature | null) => void }

const STAGE: Record<string, string> = {
  queued: 'Waiting…', reconnecting: 'Reconnecting to the engine…', webodm: 'WebODM', download: 'Downloading from WebODM', materials: 'Material map from the orthophoto', weather: 'Weather',
  qgis: 'QGIS + UMEP: site model, walls, sky view, SOLWEIG', risk: 'Heat risk, zones and controls', done: 'Done',
}
/** A pipeline step in the dashboard language (the step's technical detail, e.g. WebODM's own stage, is kept as sent). */
export const stageText = (j: { stage: string; detail?: string; position?: number; waitS?: number }) =>
  j.stage === 'queued' && j.position ? queueText(j.position, j.waitS ?? 0)
    : `${STAGE[j.stage] ? tx(STAGE[j.stage]) : j.stage}${j.detail ? `: ${j.detail}` : ''}`
/** Place in the shared job line and the expected wait (heatsim/jobs.py), e.g. "Waiting in line: 3rd, about 6 min". */
export const queueText = (position: number, waitS: number) =>
  position === 1 ? tx('Next in line, starts in about {m} min', { m: Math.max(1, Math.round(waitS / 60)) })
    : tx('Waiting in line: number {n}, about {m} min', { n: position, m: Math.max(1, Math.round(waitS / 60)) })

const fly = (ext: [number, number, number, number] | null | undefined) =>
  ext && mapRef.current?.fitBounds([[ext[1], ext[0]], [ext[3], ext[2]]], { paddingTopLeft: [420, 40], paddingBottomRight: [40, 40], maxZoom: 18 })  // show where to draw, clear of this dialog

/** Upload in small batches, a few at a time, so the progress moves and one slow photo does not hold the rest.
 * The engine first checks that the disk can hold all the photos; the first failed batch stops every sender, so the
 * progress never keeps counting after an error. */
export async function uploadPhotos(files: File[], onCount: (n: number) => void): Promise<PhotoUpload> {
  let up = await api.newUpload(files.reduce((a, f) => a + f.size, 0))
  const batches = Array.from({ length: Math.ceil(files.length / 4) }, (_, i) => files.slice(i * 4, i * 4 + 4))
  let sent = 0
  let failed: unknown = null
  const worker = async () => {
    for (let b = batches.shift(); b && !failed; b = batches.shift()) {
      try {
        const r = await api.addPhotos(up.uploadId, b)
        sent += b.length
        if (r.count >= up.count) up = r
        if (!failed) onCount(sent)
      } catch (e) {
        failed = failed ?? e
      }
    }
  }
  await Promise.all([worker(), worker(), worker()])
  if (failed) throw failed instanceof TypeError ? new Error(tx('The engine stopped answering while the photos were sent ({n} of {m} saved). Check that it is running and has free disk space, then send the photos again.', { n: sent, m: files.length })) : failed
  return up
}

/** Drone photos, a drone-software export or a site set up before + site boundary + day (+ station file) -> one analysis. */
/** One numbered part of the New analysis sheet (outside the component, so typing keeps the focus). */
function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <section className="grid gap-2.5 border-0 border-b border-solid border-line px-4 py-3.5 last:border-b-0">
      <h3 className="m-0 flex items-center gap-2 text-title font-semibold">
        <span className="grid h-6 w-6 flex-none place-items-center rounded-full bg-accent/15 text-meta font-bold text-accent">{n}</span>{title}</h3>
      {children}
    </section>
  )
}

export function NewAnalysis({ onClose, onDone, setDraft }: Props) {
  const { t } = useT()
  const [tasks, setTasks] = useState<WebodmTask[] | null>(null)
  const [models, setModels] = useState<ModelItem[]>([])
  const [sites, setSites] = useState<AnalysisItem[]>([])
  const [modelFile, setModelFile] = useState<{ uploadId: string; hasDtm: boolean } | null>(null)
  const [daily, setDaily] = useState(false)
  const [dailyAt, setDailyAt] = useState('05:00')
  const [taskErr, setTaskErr] = useState('')
  const [source, setSource] = useState('')
  const [name, setName] = useState('')
  const [date, setDate] = useState(new Date().toLocaleDateString('en-CA'))
  const [boundary, setBoundary] = useState<GeoJSON.Feature | null>(null)
  const [station, setStation] = useState<{ name: string; text: string } | null>(null)
  const [photos, setPhotos] = useState<PhotoUpload | null>(null)
  const [status, setStatus] = useState<string | null>(null)
  const [err, setErr] = useState('')

  useEffect(() => {
    api.webodmTasks().then(setTasks, (e: Error) => (setTasks([]), setTaskErr(e.message)))
    api.models().then(setModels, () => setModels([]))
    api.analyses().then((l) => setSites(l.filter((a) => a.ready)), () => setSites([]))
  }, [])

  const areaPoints = source.startsWith('u:') ? photos?.points : tasks?.find((t) => source === `w:${t.project}:${t.task}`)?.points
  const usePhotoArea = () => {
    const ring = hull(areaPoints!.map(([la, lo]) => [la, lo]))
    const f: GeoJSON.Feature = { type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [ring] } }
    setBoundary(f)
    setDraft(f)
  }

  const draw = async () => {
    setStatus(t('Click the corners of the site on the map (inside the yellow photo area); click the first corner to finish.'))
    const f = await drawBoundary()
    setBoundary(f)
    setDraft(f)
    setStatus(null)
  }

  const addPhotos = async (list: FileList | null) => {
    const files = [...(list ?? [])].filter((f) => /\.(jpe?g|tiff?)$/i.test(f.name))
    if (!files.length) return
    setErr('')
    try {
      setStatus(t('Uploading photos: {n} of {m}', { n: 0, m: files.length }))
      const up = await uploadPhotos(files, (n) => setStatus(t('Uploading photos: {n} of {m}', { n, m: files.length })))
      setPhotos(up)
      setSource(`u:${up.uploadId}`)
      showPhotoArea({ points: up.points, photo: (n) => api.photoUrl(up.uploadId, n) })
      fly(up.extent)
      if (!up.withGps) setErr(t('These photos have no GPS position: draw the boundary where the site is.'))
    } catch (e) {
      setErr((e as Error).message)
    }
    setStatus(null)
  }

  const addModel = async (list: FileList | null) => {
    const files = [...(list ?? [])]
    if (!files.length) return
    setErr('')
    showPhotoArea(null)
    try {
      setStatus(t('Uploading the surface model…'))
      const up = await api.uploadModel(files)
      setModelFile(up)
      setSource(`x:${up.uploadId}`)
      fly(up.extent)
    } catch (e) {
      setErr((e as Error).message)
    }
    setStatus(null)
  }

  const pickSite = async (id: string) => {  // another day on a site already set up: its model and boundary
    const a = await api.analysis(id)
    setBoundary(a.boundary)
    setDraft(a.boundary)
    if (!name) setName(a.name)
    const [[s, w], [n, e]] = a.bounds
    fly([w, s, e, n])
  }

  const run = async () => {
    setErr('')
    try {
      const [kind, ...rest] = source.split(':')
      const body = {
        name: name || t('Site'), boundary: boundary!, date, stationCsv: station?.text,
        dailyAt: daily ? dailyAt : 'off',
        ...(kind === 'u' ? { photoUpload: rest[0] } : kind === 'x' ? { modelUpload: rest[0] } : kind === 's' ? { fromSite: rest[0] }
          : kind === 'w' ? { webodmTask: { project: +rest[0], task: rest[1] } } : { modelId: rest[0] }),
      }
      const { jobId, analysisId } = await api.start(body)
      setStatus(t(STAGE.queued))
      await follow(jobId, (j) => setStatus(stageText(j)))
      setDraft(null)
      showPhotoArea(null)
      onDone(analysisId)
    } catch (e) {
      setErr((e as Error).message)
      setStatus(null)
    }
  }

  const missing = [!source && t('add drone photos, a drone-software export or a site'), !boundary && t('draw the site boundary'), !date && t('pick a day')].filter(Boolean)
  const ready = !missing.length && !status
  const close = () => (setDraft(null), showPhotoArea(null), onClose())
  return (
    <aside className="dialog sg-enter" role="dialog" aria-label={t('New analysis')}>
      <header className="sticky top-0 z-[1] flex items-center gap-2 border-0 border-b border-solid border-line bg-card px-4 py-3">
        <span className="grid h-8 w-8 flex-none place-items-center rounded-lg bg-accent/15 text-accent"><Plus size={18} /></span>
        <b className="min-w-0 flex-1 text-h font-bold [font-stretch:85%]">{t('New analysis')}</b>
        <button onClick={close} aria-label={t('Close')} title={t('Close')}
          className="grid h-8 w-8 place-items-center rounded-md border-0 bg-transparent p-0 text-mute hover:bg-card2 hover:text-ink"><X size={18} /></button>
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto">
        <Step n={1} title={t('Site')}>
          <label>{t('Site name')}<input value={name} onChange={(e) => setName(e.target.value)} placeholder={t('e.g. Block C, east yard')} /></label>
          <div className="flex flex-wrap items-center gap-2">
            {(areaPoints?.length ?? 0) >= 3 && <button onClick={usePhotoArea} disabled={!!status}>{t('Use photo area')}</button>}
            <button onClick={draw} disabled={!!status}><MapPin size={14} className="me-1 inline align-[-2px]" />{boundary ? t('Redraw site boundary') : t('Draw site boundary')}</button>
            {boundary && <span className="ok">✓ {t('boundary')}</span>}
          </div>
        </Step>
        <Step n={2} title={t('Drone data')}>
          <label>{t('Drone photos (JPG with GPS, about 70 % overlap)')}
            <FileInput multiple accept=".jpg,.jpeg,.tif,.tiff,image/jpeg,image/tiff" disabled={!!status} onChange={(e) => addPhotos(e.target.files)} />
          </label>
          {photos && source.startsWith('u:') && <span className="ok">✓ {t("{n} photos. The map background is today's imagery: click the yellow dots to see your photos.", { n: photos.count })}</span>}
          <label>{t('or an export from drone software (DSM + orthophoto GeoTIFF, DTM optional)')}
            <FileInput multiple accept=".tif,.tiff,image/tiff" disabled={!!status} onChange={(e) => addModel(e.target.files)} />
          </label>
          {modelFile && source.startsWith('x:') && <span className="ok">✓ {modelFile.hasDtm ? t('surface and terrain model; ready in about 3 min when you run') : t('surface model (ground estimated from it); ready in about 3 min when you run')}</span>}
          {(sites.length || tasks?.length || models.length) ? (
            <label>{t('or a site set up before')}
              <select value={/^[uwx]:/.test(source) && !source.startsWith('w:') ? '' : source} onChange={(e) => {
                const v = e.target.value
                setSource(v)
                const [kind, ...rest] = v.split(':')
                const t = kind === 'w' ? tasks?.find((x) => x.task === rest[1]) : undefined
                showPhotoArea(t?.points ? { points: t.points, photo: (n) => api.taskPhotoUrl(t.project, t.task, n) } : null)
                if (kind === 's') pickSite(rest[0])
                else fly(t ? t.extent : models.find((m) => m.id === rest[0])?.extent)
              }}>
                <option value="">{t('Choose…')}</option>
                {sites.length > 0 && <optgroup label={t('Sites on the dashboard (another day, about 3 min)')}>{sites.map((a) => <option key={a.id} value={`s:${a.id}`}>{a.name}{a.date ? ` · ${t('last run {d}', { d: a.date })}` : ''}</option>)}</optgroup>}
                {tasks && tasks.length > 0 && <optgroup label={t('Processed in WebODM')}>{tasks.map((k) => <option key={k.task} value={`w:${k.project}:${k.task}`}>{k.name}{k.images ? ` · ${t('{n} photos', { n: k.images })}` : ''}{k.done ? '' : ` · ${t('3D model still building ({p} %)', { p: Math.round(100 * k.progress) })}`}</option>)}</optgroup>}
                {models.length > 0 && <optgroup label={t('Earlier flights on this computer')}>{models.map((m) => <option key={m.id} value={`m:${m.id}`}>{m.name}{m.date ? ` · ${m.date}` : ''}</option>)}</optgroup>}
              </select>
            </label>
          ) : null}
          {taskErr && <p className="m-0 flex items-start gap-2 rounded-lg border border-solid border-warn/40 bg-warn/10 px-2.5 py-2 text-meta">
            <CircleAlert size={15} className="mt-px flex-none text-warn" />{t('Photo processing (WebODM) is not running, so drone photos cannot be processed yet. An export from drone software works without it.')}</p>}
        </Step>
        <Step n={3} title={t('Day and weather')}>
          <label>{t('Day')}<input type="date" value={date} onChange={(e) => setDate(e.target.value)} /></label>
          <MorningRun on={daily} at={dailyAt} name={name || t('Site')} site={source.startsWith('s:') ? source.slice(2) : undefined} firstRunLonger={/^[uwx]:/.test(source)}
            onChange={(o, a) => { setDaily(o); setDailyAt(a) }} />
          <label className="file">{t('On-site weather station (optional, CSV: time, ta, rh, ghi, ws)')}
            <FileInput accept=".csv,.txt" onChange={async (e) => {
              const f = e.target.files?.[0]
              if (!f) return
              const text = await f.text()
              setStation({ name: f.name, text })
              const day = text.match(/^\s*(\d{4}-\d{2}-\d{2})[T ]/m)?.[1]  // a station file with dates sets the day
              if (day) setDate(day)
            }} />
          </label>
          <p className="muted m-0">{station ? t('Station file {f}; missing hours from Open-Meteo.', { f: station.name }) : t('Without a station file the weather comes from Open-Meteo for that day.')}</p>
        </Step>
      </div>
      <footer className="grid gap-1.5 border-0 border-t border-solid border-line bg-card px-4 py-3">
        <button className="primary wide" disabled={!ready} onClick={run}>{t('Run heat analysis')}</button>
        {missing.length > 0 && !status && <p className="muted m-0 text-meta">{t('To run: {x}.', { x: missing.join(', ') })}</p>}
        {status && <p className="busy m-0">{status}</p>}
        {err && <p className="error m-0">{err}</p>}
      </footer>
    </aside>
  )
}
