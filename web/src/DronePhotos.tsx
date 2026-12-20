import { useEffect, useState } from 'react'
import { ConnectLogger } from './LiveMonitoring'
import { hull } from './geo'
import { Box, Camera, CircleAlert, CircleCheck, CircleX, CloudSun, Hammer, ImageOff, Images, MapPin, RotateCcw, Upload } from 'lucide-react'
import { api, flight, follow, type LoggerIn, type LoggerTest, type MissionRecord, type QPhoto, type Quality } from './api'
import { useT, duration } from './lang'
import { Card, GREEN, Info, ORANGE, RED, card } from './kit'
import { stageText, uploadPhotos } from './NewAnalysis'
import { FileInput } from './ui'

type T = (s: string, p?: Record<string, string | number>) => string
export type Upload = { id: string; count: number }
const STATUS_C = { pass: GREEN, warn: ORANGE, block: RED }

function flagText(f: QPhoto['flags'][number], t: T) {
  return { blurred: t('Blurred'), overexposed: t('Too bright'), underexposed: t('Too dark'), no_gps: t('No GPS position'), unreadable: t('File cannot be read') }[f]
}

/** After the flight: upload the photos (also ones taken outside SOLGUARD) and see which need a look. */
export function PhotoQuality({ upload, setUpload, quality, setQuality, missionId, setMissionId, records, boundary, locked, onErr, inbox = [] }: {
  upload: Upload | null; setUpload: (u: Upload | null) => void; quality: Quality | null; setQuality: (q: Quality | null) => void
  missionId: string; setMissionId: (id: string) => void; records: MissionRecord[]; boundary: GeoJSON.Feature | null; locked: boolean
  onErr: (e: string) => void; inbox?: { upload: string; drone: string; day: string; count: number; failed: number }[]
}) {
  const { t } = useT()
  const [status, setStatus] = useState<string | null>(null)
  const check = async (uid: string, mid = missionId) => {
    setStatus(t('Checking the photos…'))
    try { setQuality(await flight.quality(uid, mid || null, boundary)) } catch (e) { onErr((e as Error).message) } finally { setStatus(null) }
  }
  const add = async (list: FileList | null) => {
    const files = [...(list ?? [])].filter((f) => /\.(jpe?g|tiff?)$/i.test(f.name))
    if (!files.length) return
    try {
      setStatus(t('Uploading photos: {n} of {m}', { n: 0, m: files.length }))
      let up = upload ? { uploadId: upload.id, count: upload.count } : null
      if (up) {   // more photos into the same set
        for (let i = 0; i < files.length; i += 4) {
          const r = await api.addPhotos(up.uploadId, files.slice(i, i + 4))
          up = { uploadId: r.uploadId, count: r.count }
          setStatus(t('Uploading photos: {n} of {m}', { n: Math.min(i + 4, files.length), m: files.length }))
        }
      } else {
        const r = await uploadPhotos(files, (n) => setStatus(t('Uploading photos: {n} of {m}', { n, m: files.length })))
        up = { uploadId: r.uploadId, count: r.count }
      }
      setUpload({ id: up.uploadId, count: up.count })
      await check(up.uploadId)
    } catch (e) {
      onErr((e as Error).message)
      setStatus(null)
    }
  }
  const move = async (names: string[], back = false) => {
    if (!upload) return
    try { await flight.leaveOut(upload.id, names, back); await check(upload.id) } catch (e) { onErr((e as Error).message) }
  }
  const s = quality?.summary
  const flagged = quality?.photos.filter((p) => p.flags.length) ?? []
  const good = s ? s.photos - flagged.length : 0
  return (
    <>
      <Card title={t('Which mission were these photos taken for?')} icon={<Camera size={17} />} extra={<Info>{t('With the mission, SOLGUARD also finds planned photos that were not taken and the parts of the site left uncovered.')}</Info>}>
        <div className="grid gap-1 text-body">
          <select className="w-full min-w-0" value={missionId} disabled={locked} onChange={(e) => { setMissionId(e.target.value); if (upload) check(upload.id, e.target.value) }}>
            <option value="">{t('None: photos taken outside SOLGUARD')}</option>
            {records.map((r) => <option key={r.id} value={r.id}>{r.name} · {r.status === 'approved' ? t('approved') : t('draft')}{r.date ? ` · ${r.date}` : ''}</option>)}
          </select>

        </div>
      </Card>
      {inbox.length > 0 && (
        <Card title={t('Photos from DJI Pilot 2')} icon={<Images size={17} />}>
          <ul className="m-0 grid list-none gap-1 p-0 text-body">
            {inbox.map((b) => (
              <li key={b.upload} className={`flex flex-wrap items-center gap-2 rounded-md px-1.5 py-1 ${upload?.id === b.upload ? 'bg-accent/10' : ''}`}>
                <span>{b.day}</span><span className="text-mute" dir="ltr">{b.drone}</span>
                <span>{t('{n} photos received', { n: b.count })}</span>
                {b.failed > 0 && <span className="text-bad">{t('{n} did not arrive', { n: b.failed })}</span>}
                <span className="flex-1" />
                <button className="small" disabled={!!status || locked} onClick={() => { setUpload({ id: b.upload, count: b.count }); check(b.upload) }}>{t('Check these photos')}</button>
              </li>
            ))}
          </ul>
        </Card>
      )}
      <Card title={t('Flight photos')} icon={<Upload size={17} />}>
        <div className="grid gap-1.5 text-body">
          <label className="grid gap-0.5">{upload ? t('Add more photos') : t('Drone photos (JPG or TIFF, with GPS)')}
            <FileInput multiple accept=".jpg,.jpeg,.tif,.tiff,image/jpeg,image/tiff" disabled={!!status || locked} onChange={(e) => add(e.target.files)} />
          </label>
          {status && <p className="busy m-0">{status}</p>}
          {upload && !status && <div className="flex items-center gap-2"><span>{t('{n} photos uploaded', { n: upload.count })}</span><button className="small" disabled={locked} onClick={() => check(upload.id)}><RotateCcw size={12} className="me-1 inline" />{t('Check again')}</button></div>}
          {upload && !status && <p className="m-0 text-cap text-mute">{t('Photos not used in an analysis within 7 days are deleted to keep disk space free.')}</p>}
        </div>
      </Card>
      {s && quality && (
        <>
          <div className="grid grid-cols-3 gap-2 max-[600px]:grid-cols-2">
            <Tile label={t('Photos in the set')} v={s.photos} sub={s.leftOut ? t('{n} left out', { n: s.leftOut }) : undefined} />
            <Tile label={t('Sharp and well exposed')} v={good} c={flagged.length ? ORANGE : GREEN} />
            <Tile label={t('With GPS position')} v={`${s.withGps} / ${s.photos}`} c={s.withGps < s.photos ? ORANGE : GREEN} />
            {s.planned != null && <Tile label={t('Planned photos not taken')} v={`${s.missing} / ${s.planned}`} c={s.missing ? ORANGE : GREEN} />}
            {quality.coverage?.coveredPct != null && <Tile label={t('Site covered (3+ photos)')} v={`${quality.coverage.coveredPct} %`} c={quality.coverage.coveredPct < 90 ? ORANGE : GREEN} />}
            {s.nearSite != null && <Tile label={t('Photos near the site')} v={s.nearSite} />}
          </div>
          {flagged.length > 0 && (
            <Card title={t('Photos that need a look ({n})', { n: flagged.length })} icon={<ImageOff size={17} />} tone={ORANGE}
              extra={<><Info>{t('Blurred means far less sharp than the other photos of this flight. Left-out photos stay here and can be put back.')}</Info><button className="small" disabled={locked} onClick={() => move(flagged.map((p) => p.name))}>{t('Leave all out')}</button></>}>
              <ul className="m-0 grid list-none gap-1.5 p-0">
                {flagged.slice(0, 60).map((p) => (
                  <li key={p.name} className="flex items-center gap-2.5 text-body">
                    {upload && <img src={api.photoUrl(upload.id, p.name)} alt="" loading="lazy" className="h-11 w-16 flex-none rounded object-cover" />}
                    <div className="grid min-w-0 flex-1"><b className="truncate font-semibold">{p.name}</b><span className="text-warn">{p.flags.map((f) => flagText(f, t)).join(' · ')}</span></div>
                    <button className="small" disabled={locked} onClick={() => move([p.name])}>{t('Leave out')}</button>
                  </li>
                ))}
              </ul>
              {flagged.length > 60 && <small className="text-mute">{t('and {n} more', { n: flagged.length - 60 })}</small>}
              <p className="m-0 rounded-lg bg-card2 px-2.5 py-2 text-meta"><b>{t('Next:')}</b> {t('leave these photos out. If "Site covered (3+ photos)" stays at 90 % or more, go on: the neighbouring photos cover the spot. If it drops, or red areas appear on the map, fly that part again and add the new photos here.')}</p>

            </Card>
          )}
          {quality.leftOut.length > 0 && (
            <Card title={t('Left out ({n})', { n: quality.leftOut.length })} icon={<Images size={17} />}
              extra={<button className="small" disabled={locked} onClick={() => move(quality.leftOut, true)}>{t('Put all back')}</button>}>
              <p className="m-0 text-meta text-mute">{quality.leftOut.slice(0, 30).join(', ')}{quality.leftOut.length > 30 ? ' …' : ''}</p>
            </Card>
          )}
          {!!s.missing && <p className="m-0 text-body text-warn">{t('{n} planned photos have no photo near them (red rings on the map): fly those lines again, or go on if the gap is outside the work area.', { n: s.missing })}</p>}
        </>
      )}
    </>
  )
}

type Ready = { code: string; status: 'pass' | 'warn' | 'block'; text: string }

export function readiness(q: Quality | null, boundary: GeoJSON.Feature | null, linked: boolean, t: T): Ready[] {
  if (!q) return [{ code: 'photos', status: 'block', text: t('Upload and check the flight photos first.') }]
  const s = q.summary
  const flagged = q.photos.filter((p) => p.flags.length && !(p.flags.length === 1 && p.flags[0] === 'no_gps')).length
  const out: Ready[] = [
    { code: 'photos', status: s.photos >= 5 ? 'pass' : 'block', text: t('{n} photos go to WebODM (at least 5; a site usually needs many more).', { n: s.photos }) },
    { code: 'gps', status: s.withGps === 0 ? 'block' : s.withGps < 0.9 * s.photos ? 'warn' : 'pass',
      text: s.withGps === 0 ? t('No photo has a GPS position: the model could not be placed on the map.') : t('{n} of {m} photos have a GPS position.', { n: s.withGps, m: s.photos }) },
    { code: 'flagged', status: flagged ? 'warn' : 'pass', text: flagged ? t('{n} blurred or badly exposed photos are still in the set.', { n: flagged }) : t('No blurred or badly exposed photo in the set.') },
    { code: 'boundary', status: boundary ? 'pass' : 'block', text: boundary ? t('Site boundary set.') : t('No site boundary: set it in the Survey step.') },
  ]
  if (linked && q.coverage?.coveredPct != null) out.push({ code: 'coverage', status: q.coverage.coveredPct >= 90 ? 'pass' : 'warn',
    text: t('{p} % of the site is seen by at least 3 photos.', { p: q.coverage.coveredPct }) })
  if (linked && s.missing) out.push({ code: 'missing', status: 'warn', text: t('{n} planned photos were not taken.', { n: s.missing }) })
  if (!linked) out.push({ code: 'nomission', status: 'warn', text: t('Not compared with a mission: missing photos and gaps are not checked.') })
  return out
}

type Weather = 'forecast' | 'file' | 'station'

/** Last step: build the Digital Twin from the checked photos (or from a 3D model export) with the site and boundary
 * already set in this flow; only the day and the weather source are asked here. */
export function Handoff({ upload, quality, boundary, missionId, siteName, setSiteName, onStarted, onOpen, onOpenWeather, onDraw, onBoundary, onFit, site }: {
  upload: Upload | null; quality: Quality | null; boundary: GeoJSON.Feature | null; missionId: string; siteName: string; setSiteName: (v: string) => void
  onStarted: () => void; onOpen: (id: string) => void; onOpenWeather: (id: string) => void
  onDraw: () => void; onBoundary: (f: GeoJSON.Feature) => void; onFit: (b: [number, number, number, number]) => void
  site?: { id: string; date: string; weatherChoice?: { mode: Weather; station?: string | null; saved: string } } | null   // the twin is built: only its weather is chosen here
}) {
  const { t } = useT()
  const [from, setFrom] = useState<'photos' | 'model'>('photos')
  const [model, setModel] = useState<{ uploadId: string; extent: [number, number, number, number]; hasDtm: boolean } | null>(null)
  const [modelBusy, setModelBusy] = useState(false)
  const [day, setDay] = useState(site?.date ?? new Date().toLocaleDateString('en-CA'))
  const [weather, setWeather] = useState<Weather>(site?.weatherChoice?.mode ?? 'forecast')
  const [savedWx, setSavedWx] = useState(site?.weatherChoice ?? null)
  const [savingWx, setSavingWx] = useState(false)
  const [est, setEst] = useState<{ seconds: number; measured: number } | null>(null)   // how long the build takes on this computer
  useEffect(() => { if (upload?.count) api.twinEstimate(upload.count).then(setEst, () => setEst(null)); else setEst(null) }, [upload?.count])
  const [csv, setCsv] = useState<{ name: string; text: string } | null>(null)
  const [chosen, setChosen] = useState<{ kind: 'web'; logger: LoggerIn; test: LoggerTest } | { kind: 'loggernet'; name: string } | null>(null)
  const [pushLink, setPushLink] = useState<{ url: string | null; link: string } | null>(null)   // LoggerNet: made after the build
  const [fc, setFc] = useState<{ source: string; utcOffset: number; hours: { time: string; ta: number; rh: number; ghi: number; ws: number }[] } | null>(null)
  const [meas, setMeas] = useState<Record<string, { ta: number | null; rh: number | null; ws: number | null; ghi: number | null }>>({})   // the chosen open station's measured hours
  const [fcErr, setFcErr] = useState('')
  const [near, setNear] = useState<Awaited<ReturnType<typeof api.publicNear>> | null>(null)
  const [pub, setPub] = useState<string>('')   // the open station chosen with the forecast (source:ref), '' = none
  const centre = (() => {   // the site centre for the forecast
    const g = boundary?.geometry as GeoJSON.Polygon | undefined
    const r = g?.type === 'Polygon' ? g.coordinates[0] : null
    if (r?.length) return [r.reduce((a, p) => a + p[1], 0) / r.length, r.reduce((a, p) => a + p[0], 0) / r.length] as [number, number]
    const g2 = quality?.photos.filter((p) => p.gps).map((p) => p.gps!) ?? []   // no boundary yet: where the photos were taken
    return g2.length ? [g2.reduce((a, p) => a + p[0], 0) / g2.length, g2.reduce((a, p) => a + p[1], 0) / g2.length] as [number, number] : null
  })()
  const key = centre ? `${centre[0].toFixed(3)},${centre[1].toFixed(3)},${day}` : ''
  useEffect(() => {
    if (!centre) { setFc(null); return }
    let live = true
    setFc(null); setFcErr('')
    api.weatherForecast(centre[0], centre[1], day).then((x) => live && setFc(x), (e: Error) => live && setFcErr(e.message))
    return () => { live = false }
  }, [key])  // eslint-disable-line react-hooks/exhaustive-deps
  const place = centre ? `${centre[0].toFixed(2)},${centre[1].toFixed(2)}` : ''
  useEffect(() => {   // open stations near the site, to add real measurements to the forecast
    if (!centre) { setNear(null); return }
    let live = true
    setNear(null)
    api.publicNear(centre[0], centre[1]).then((x) => live && setNear(x), () => live && setNear([]))
    return () => { live = false }
  }, [place])  // eslint-disable-line react-hooks/exhaustive-deps
  const pubSt = near?.find((x) => `${x.source}:${x.ref}` === pub)
  useEffect(() => {   // the chosen station's measured hours replace the forecast in the table
    setMeas({})
    if (!pubSt || !fc) return
    let live = true
    api.publicHours(pubSt.source, pubSt.ref, day, fc.utcOffset).then((r) => live && setMeas(Object.fromEntries(r.hours.map((h) => [h.time.slice(0, 13), h]))), () => undefined)
    return () => { live = false }
  }, [pub, day, fc?.utcOffset])  // eslint-disable-line react-hooks/exhaustive-deps
  const [stage, setStage] = useState<string | null>(null)
  const [built, setBuilt] = useState<{ id: string; done: boolean } | null>(null)
  const [err, setErr] = useState('')
  const gps = quality?.photos.filter((p) => p.gps).map((p) => p.gps!) ?? []
  const items: Ready[] = from === 'photos' ? readiness(quality, boundary, !!missionId, t) : [
    { code: 'model', status: model ? 'pass' : 'block', text: model ? (model.hasDtm ? t('Surface and terrain model uploaded.') : t('Surface model uploaded (ground estimated from it).')) : t('Upload the DSM and orthophoto GeoTIFFs below.') },
    { code: 'boundary', status: boundary ? 'pass' : 'block', text: boundary ? t('Site boundary set.') : t('No site boundary yet.') },
  ]
  const weatherOk = (weather !== 'file' || !!csv) && (weather !== 'station' || !!chosen)
  const blocked = items.some((i) => i.status === 'block') || !weatherOk || !siteName.trim()
  const photoArea = () => {
    // about 25 m around each photo (a photo sees its surroundings), so photos along one line still give an area
    const dLat = 25 / 111320, pad = (lat: number) => 25 / (111320 * Math.cos(lat * Math.PI / 180))
    const ring = hull(gps.flatMap(([la, lo]) => [[la - dLat, lo], [la + dLat, lo], [la, lo - pad(la)], [la, lo + pad(la)]] as [number, number][]))
    if (ring.length >= 3) onBoundary({ type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [ring] } })
  }
  const modelArea = () => {
    const [w, s, e, n] = model!.extent
    onBoundary({ type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] } })
  }
  const addModel = async (list: FileList | null) => {
    const files = [...(list ?? [])]
    if (!files.length) return
    setErr(''); setModelBusy(true)
    try {
      const up = await api.uploadModel(files)
      setModel(up)
      onFit(up.extent)
    } catch (e) {
      setErr((e as Error).message)
    }
    setModelBusy(false)
  }
  const start = async () => {
    if (!boundary) return
    setErr('')
    try {
      setStage(t('Starting…'))
      const { jobId, analysisId } = await api.start({ name: siteName.trim(), boundary, date: day, twinOnly: true, stationCsv: weather === 'file' ? csv?.text : undefined,
        logger: weather === 'station' && chosen?.kind === 'web' ? chosen.logger : undefined,
        publicStation: weather === 'forecast' && pubSt ? { source: pubSt.source, ref: pubSt.ref, name: pubSt.name } : undefined,
        ...(from === 'model' ? { modelUpload: model!.uploadId } : { photoUpload: upload!.id }) })
      setBuilt({ id: analysisId, done: false })
      if (weather === 'station' && chosen?.kind === 'loggernet') {   // the upload address needs the site: made now, shown below
        const a = await api.addStation(analysisId, chosen.name).catch(() => null)
        if (a) setPushLink({ url: a.url ?? null, link: a.link })
      }
      if (missionId && from === 'photos') flight.built(missionId, upload!.id, analysisId).catch(() => undefined)
      onStarted()
      await follow(jobId, (j) => setStage(stageText(j)))
      setBuilt({ id: analysisId, done: true })
      setStage(null)
      onStarted()
    } catch (e) {
      setErr((e as Error).message)
      setStage(null)
    }
  }
  const saveWeather = async () => {   // the twin is built: the weather its heat simulation will use
    if (!site) return
    setErr(''); setSavingWx(true)
    try {
      await api.saveWeather(site.id, { date: day, mode: weather, stationCsv: weather === 'file' ? csv?.text : undefined,
        publicStation: weather === 'forecast' && pubSt ? { source: pubSt.source, ref: pubSt.ref, name: pubSt.name } : undefined,
        logger: weather === 'station' && chosen?.kind === 'web' ? chosen.logger : undefined })
      if (weather === 'station' && chosen?.kind === 'loggernet') {
        const a = await api.addStation(site.id, chosen.name).catch(() => null)
        if (a) setPushLink({ url: a.url ?? null, link: a.link })
      }
      setSavedWx({ mode: weather, station: pubSt?.name ?? (chosen?.kind === 'web' ? chosen.logger.name : chosen?.name) ?? null, saved: new Date().toISOString() })
    } catch (e) {
      setErr((e as Error).message)
    }
    setSavingWx(false)
  }
  const choice = (v: Weather, title: string, sub: string) => (
    <label className={`flex cursor-pointer items-start gap-2 rounded-lg border border-solid p-2.5 ${weather === v ? 'border-accent bg-accent/10' : 'border-line bg-card2'}`}>
      <input type="radio" name="handoff-weather" checked={weather === v} onChange={() => setWeather(v)} disabled={!!built} className="mt-1" />
      <span className="grid gap-0.5"><b className="font-semibold">{title}</b><span className="text-meta text-mute">{sub}</span></span>
    </label>
  )
  return (
    <>
      {!site && <>
      <div className="seg !m-0 justify-self-start" role="tablist" aria-label={t('Build from')}>
        <button role="tab" aria-selected={from === 'photos'} className={from === 'photos' ? 'on' : ''} disabled={!!built} onClick={() => setFrom('photos')}><Images size={14} className="me-1 inline align-[-2px]" />{t('Drone photos')}</button>
        <button role="tab" aria-selected={from === 'model'} className={from === 'model' ? 'on' : ''} disabled={!!built} onClick={() => setFrom('model')}><Box size={14} className="me-1 inline align-[-2px]" />{t('3D model export')}</button>
      </div>
      {from === 'model' && (
        <Card title={t('3D model export')} icon={<Box size={17} />} extra={<Info>{t('From drone software such as DJI Terra, Pix4D or WebODM: a surface model (DSM) and an orthophoto as GeoTIFF; a terrain model (DTM) is optional. Ready in about 3 minutes, no photo processing.')}</Info>}>
          <label className="grid gap-1 text-body">{t('DSM + orthophoto GeoTIFF (DTM optional)')}
            <FileInput multiple accept=".tif,.tiff,image/tiff" disabled={modelBusy || !!built} onChange={(e) => addModel(e.target.files)} /></label>
          {modelBusy && <p className="busy m-0">{t('Uploading the surface model…')}</p>}
        </Card>
      )}
      <Card title={t('Ready for the Digital Twin?')} icon={<CircleCheck size={17} />}>
        <ul className="m-0 grid list-none gap-1.5 p-0 text-body">
          {items.map((i) => (
            <li key={i.code} className="grid gap-1.5">
              <span className="flex gap-2">
                {i.status === 'pass' ? <CircleCheck size={16} className="mt-0.5 flex-none" style={{ color: STATUS_C.pass }} /> : i.status === 'warn' ? <CircleAlert size={16} className="mt-0.5 flex-none" style={{ color: STATUS_C.warn }} /> : <CircleX size={16} className="mt-0.5 flex-none" style={{ color: STATUS_C.block }} />}
                <span>{i.text}</span>
              </span>
              {i.code === 'boundary' && !built && (
                <span className="flex flex-wrap gap-1.5 ps-6">
                  {from === 'photos' && gps.length >= 3 && <button className="small" onClick={photoArea}>{t('Use the photo area')}</button>}
                  {from === 'model' && model && <button className="small" onClick={modelArea}>{t('Use the model area')}</button>}
                  <button className="small" onClick={onDraw}><MapPin size={13} className="me-1 inline align-[-2px]" />{boundary ? t('Redraw on the map') : t('Draw it on the map')}</button>
                </span>
              )}
            </li>
          ))}
        </ul>
      </Card>
      </>}
      <Card title={t('Weather for the heat analysis')} icon={<CloudSun size={17} />}>
        <div className="grid gap-2 text-body">
          <label className="grid gap-0.5">{t('Day for the heat analysis')}<input type="date" value={day} onChange={(e) => setDay(e.target.value)} disabled={!!built} /></label>
          {choice('forecast', t('Weather forecast (automatic)'), t('Hourly forecast for the site from Open-Meteo. Nothing to install.'))}
          {weather === 'forecast' && centre && (
          <div className="ms-6 grid gap-1 text-meta">
            <b>{t('Forecast for this day')}</b>
            {fcErr ? <span className="text-bad">{fcErr}</span>
              : !fc ? <span className="text-mute">{t('Loading…')}</span>
              : (
                <div className="overflow-x-auto" dir="ltr">
                  <table className="w-full border-collapse text-cap">
                    <thead><tr className="text-mute"><th className="pe-2 text-start font-normal">{t('Hour')}</th>{fc.hours.filter((h) => +h.time.slice(11, 13) % 3 === 0).map((h) => <th key={h.time} className="px-1 font-semibold">{h.time.slice(11, 16)}</th>)}</tr></thead>
                    <tbody>
                      {([['ta', '°C', t('Air')], ['rh', '%', t('Humidity')], ['ghi', 'W/m²', t('Sun')], ['ws', 'm/s', t('Wind')]] as const).map(([k, u, l]) => (
                        <tr key={k}><td className="pe-2 text-mute">{l} <small>{u}</small></td>{fc.hours.filter((h) => +h.time.slice(11, 13) % 3 === 0).map((h) => {
                          const m = meas[h.time.slice(0, 13)]?.[k]
                          const v = m ?? h[k]
                          return <td key={h.time} className={`px-1 text-center ${m != null ? 'font-bold text-accent' : pubSt ? 'opacity-50' : ''}`} title={m != null ? t('measured') : t('forecast')}>
                            {k === 'ghi' ? Math.round(v) : (v as number).toFixed(k === 'ws' ? 1 : 0)}</td>
                        })}</tr>
                      ))}
                    </tbody>
                  </table>
                  <small className="text-mute">{pubSt ? t('Blue: measured by {s}; grey: forecast (hours not measured yet, or values it does not measure).', { s: pubSt.name }) : t('Open-Meteo; measured hours from a station replace it.')}</small>
                </div>
              )}
          </div>
          )}
          {weather === 'forecast' && centre && !built && (
            <div className="ms-6 grid gap-1 text-meta">
              <b>{t('Add measurements from an open station near the site (optional)')}</b>
              {near == null ? <span className="text-mute">{t('Looking for open stations…')}</span>
                : near.length === 0 ? <span className="text-mute">{t('No open station within 60 km: the forecast alone is used.')}</span>
                : <>
                    <label className="flex cursor-pointer items-center gap-1.5"><input type="radio" name="handoff-pub" checked={!pub} onChange={() => setPub('')} className="m-0" />{t('None: forecast only')}</label>
                    {near.map((x) => (
                      <label key={x.source + x.ref} className="flex cursor-pointer items-start gap-1.5">
                        <input type="radio" name="handoff-pub" className="m-0 mt-0.5" checked={pub === `${x.source}:${x.ref}`} onChange={() => setPub(`${x.source}:${x.ref}`)} />
                        <span><b className="font-semibold">{x.name}</b> · {x.km} km <span className="text-mute">({x.source === 'metar' ? t('airport report, hourly') : 'MeteoSwiss, 10 min'}: {x.measures.map((m) => ({ ta: t('air'), rh: t('humidity'), ghi: t('sun'), ws: t('wind') }[m] ?? m)).join(', ')})</span></span>
                      </label>
                    ))}
                    <small className="text-mute">{t('Its measurements replace the forecast; the closer the station, the better it matches your site.')}</small>
                  </>}
            </div>
          )}
          {choice('file', t('Weather file'), t('A CSV exported from a weather station or logger: time, ta, rh, ghi, ws (tg for a black globe). Missing hours come from the forecast.'))}
          {weather === 'file' && (
            <div className="ps-6">
              <FileInput accept=".csv,.txt" disabled={!!built} onChange={async (e) => {
                const f = e.target.files?.[0]
                if (!f) return
                const text = await f.text()
                setCsv({ name: f.name, text })
                const d = text.match(/^\s*(\d{4}-\d{2}-\d{2})[T ]/m)?.[1]   // a file with dates sets the day
                if (d) setDay(d)
              }} />
            </div>
          )}
          {choice('station', t('On-site weather station (live)'), t('A station on the site sends readings as they are measured; they replace the forecast hour by hour.'))}
          {weather === 'station' && !built && (
            chosen ? (
              <div className="grid gap-1 rounded-lg border border-solid border-good/40 bg-good/10 px-2.5 py-2 text-meta">
                {chosen.kind === 'web'
                  ? <b className="text-good">✓ {t('Connected: {m}, OS {o}, program {p}', { m: chosen.test.model ?? 'logger', o: chosen.test.os ?? '?', p: chosen.test.program ?? '?' })} · {chosen.logger.table}</b>
                  : <b className="text-good">✓ {t('Through LoggerNet: the upload address appears here after the build.')}</b>}
                <span className="text-mute">{t('It is attached to the new site when the build starts.')}</span>
                <button className="link small justify-self-start" onClick={() => setChosen(null)}>{t('Change')}</button>
              </div>
            ) : <ConnectLogger onChosen={setChosen} onDone={() => undefined} onCancel={() => setWeather('forecast')} />
          )}
        </div>
      </Card>
      {site && (
        <div className="grid gap-1.5">
          <button className="primary justify-self-start" disabled={!weatherOk || savingWx} onClick={saveWeather}>{t('Save the weather')}</button>
          {!weatherOk && <small className="text-bad">{weather === 'station' ? t('Test and choose the weather station first.') : t('Choose the weather file first.')}</small>}
          {savedWx && !savingWx && <small className="text-good">✓ {t('Saved: the heat simulation of this site uses it ({d}).', { d: day })}</small>}
          {pushLink && <code className="block overflow-x-auto whitespace-pre rounded bg-card2 px-2 py-1.5 text-meta" dir="ltr">{`python toa5_push.py "C:\\Campbellsci\\LoggerNet\\<station>_<table>.dat" ${pushLink.url ?? '<public address>' + pushLink.link}`}</code>}
          {err && <p className="error m-0">{err}</p>}
        </div>
      )}
      {!site && <Card title={t('Build the Digital Twin')} icon={<Hammer size={17} />}>
        <div className="grid gap-2 text-body">
          <p className="m-0 flex items-center gap-1 text-mute">{from === 'photos' ? (est && upload?.count ? t('About {d} for {n} photos.', { d: duration(est.seconds), n: upload.count }) : t('About 2–3 hours for a few hundred photos (high quality).')) : t('About 3 minutes.')}<Info>{t('WebODM turns the photos into the 3D model, the orthophoto and the surface model (often an hour or more for a few hundred photos). Then QGIS + UMEP make the heat maps, and the camera placement uses the same model. You can leave this page: the progress shows at the top of the dashboard.')}</Info></p>
          <label className="grid gap-0.5">{t('Site or project name')}
            <input value={siteName} onChange={(e) => setSiteName(e.target.value)} maxLength={80} disabled={!!built} placeholder={t('e.g. Block C, east yard')} dir="auto" /></label>
          {!built && <button className="primary justify-self-start" disabled={blocked || !!stage} onClick={start}>{t('Build the Digital Twin')}</button>}
          {blocked && !built && <small className="text-bad">{!siteName.trim() ? t('Write the site or project name.') : !weatherOk ? (weather === 'station' ? t('Test and choose the weather station first.') : t('Choose the weather file first.')) : t('Fix the red items first.')}</small>}
          {stage && <p className="busy m-0">{stage}</p>}
          {pushLink && (
            <div className="grid gap-1 text-meta">
              <span>{t('On the LoggerNet computer (Python 3), run:')}</span>
              <code className="block overflow-x-auto whitespace-pre rounded bg-card2 px-2 py-1.5" dir="ltr">{`python toa5_push.py "C:\\Campbellsci\\LoggerNet\\<station>_<table>.dat" ${pushLink.url ?? '<public address>' + pushLink.link}`}</code>
              <span className="text-mute">{t('The address is shown once. The program is in tools/stations/toa5_push.py.')}</span>
            </div>
          )}
          {built?.done && <div className="flex flex-wrap gap-1.5">
            <button className="primary" onClick={() => onOpen(built.id)}>{t('Open the Digital Twin')}</button>
            {weather === 'station' && <button onClick={() => onOpenWeather(built.id)}>{t('Open the station in Weather')}</button>}
          </div>}
          {err && <p className="error m-0">{err}</p>}
        </div>
      </Card>}
    </>
  )
}

const Tile = ({ label, v, sub, c }: { label: string; v: string | number; sub?: string; c?: string }) => (
  <div className={`${card} grid gap-0.5 px-3 py-2`}>
    <span className="text-meta text-mute">{label}</span>
    <b className="text-h" dir="ltr" style={c ? { color: c } : undefined}>{v}</b>
    {sub && <small className="text-cap text-mute">{sub}</small>}
  </div>
)
