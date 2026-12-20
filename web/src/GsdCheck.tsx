import { useEffect, useState } from 'react'
import { CircleAlert, CircleHelp, Ruler, Upload } from 'lucide-react'
import { flight, type GsdResult, type GsdSummary, type MissionRecord } from './api'
import { useT } from './lang'
import { Card, GREEN, Info, ORANGE, Pill, RED } from './kit'

const STATUS_C = { PASS: GREEN, FAIL: RED, INCONCLUSIVE: ORANGE } as const

/** Ground-target check (Test A2): a 1 x 1 m checkerboard on the ground, one straight-down photo of it, and the ground
 * pixel size measured in the photo against the mission's planned one (engine/flight/gsdcheck.py). */
export function GsdCheck({ missionId, records }: { missionId: string | null; records: MissionRecord[] }) {
  const { t } = useT()
  const [mid, setMid] = useState<string | null>(missionId)
  const [file, setFile] = useState<File | null>(null)
  const [w, setW] = useState('1.0')
  const [n, setN] = useState('4')
  const [elev, setElev] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [list, setList] = useState<GsdSummary[]>([])
  const [res, setRes] = useState<GsdResult | null>(null)
  useEffect(() => { if (missionId) setMid(missionId) }, [missionId])
  useEffect(() => {
    if (!mid) { setList([]); setRes(null); return }
    let gone = false
    flight.gsdChecks(mid).then((l) => {
      if (gone) return
      setList(l)
      if (l[0]) flight.gsdResult(mid, l[0].id).then((r) => { if (!gone) setRes(r) }).catch(() => undefined)
      else setRes(null)
    }).catch(() => undefined)
    return () => { gone = true }
  }, [mid])

  const run = async () => {
    if (!mid || !file) return
    setBusy(true); setErr('')
    const f = new FormData()
    f.append('file', file)
    f.append('widthM', w); f.append('heightM', w); f.append('squaresX', n); f.append('squaresY', n)
    if (elev.trim()) f.append('targetElevationM', elev)
    try {
      const r = await flight.gsdCheck(mid, f)
      setRes(r)
      setList((l) => [{ id: r.id, status: r.status, plannedGsdCm: r.plannedGsdCm, achievedGsdCm: r.achievedGsdCm ?? null, errorPct: r.errorPct ?? null, reasons: r.reasons, photo: r.photoName ?? null, at: r.at ?? 0 }, ...l])
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }

  const reason = (c: string) => ({
    'target.not_found': t('The checkerboard was not found: check the number of squares and that the whole board is in the photo.'),
    'target.too_small': t('The board is too small in the photo (needs at least 32 px, squares at least 8 px): fly lower for this check or use a bigger board.'),
    'target.unclear': t('The board edges are not clear enough to measure.'),
    'target.edges_not_straight': t('The board edges are not straight in the photo (lens distortion or a bent board).'),
    'target.near_image_edge': t('The board is too close to the edge of the photo, where the lens distorts: take a photo with the board near the centre.'),
    'camera.not_straight_down': t('The photo says the camera was not pointing straight down.'),
    'view.tilted': t('The board looks tilted: the camera or the ground is not level.'),
    'view.perspective': t('The board is stretched more one way than the other (tilt or distortion).'),
  } as Record<string, string>)[c] ?? c
  const warning = (c: string) => ({
    'camera.nominal_fov': t("The camera is described by the maker's published field of view: a nominal value, a few per cent uncertain."),
    'photo.resolution_differs': t('The photo has a different resolution from the planned camera (for example a 48 MP mode): the GSD changes with it.'),
    'target.elevation_assumed_takeoff': t('The board is assumed to be at the height of the take-off point.'),
    'target.off_centre': t('The board is off-centre: lens distortion may affect the result slightly.'),
    'view.slightly_tilted': t('The board looks slightly tilted (under 10 degrees).'),
    'result.near_limit': t('The result is within the measurement uncertainty of the 10 % limit: repeat with another photo.'),
  } as Record<string, string>)[c] ?? c

  const m = res?.measured
  const approved = records.filter((r) => r.status === 'approved')
  return (
    <Card title={t('Ground target check (GSD)')} icon={<Ruler size={17} />}
      extra={<Info>{t('Lay a 1 x 1 m checkerboard flat on the ground, take one straight-down photo of it from the mission height, and upload it. The ground size of one pixel measured on the board is compared with the planned one: within 10 % passes. Image measurement and geometry only, no AI.')}</Info>}>
      <div className="grid gap-2 text-body">
        <div className="flex flex-wrap items-end gap-2">
          <label className="grid gap-0.5">{t('Mission')}
            <select value={mid ?? ''} onChange={(e) => setMid(e.target.value || null)}>
              <option value="">{t('Choose…')}</option>
              {approved.map((r) => <option key={r.id} value={r.id}>{r.name} · {r.stats.gsdCm} cm</option>)}
            </select>
          </label>
          <label className="grid gap-0.5">{t('Board size (m)')}<input className="w-20" inputMode="decimal" value={w} onChange={(e) => setW(e.target.value)} /></label>
          <label className="grid gap-0.5">{t('Squares per side')}<input className="w-16" inputMode="numeric" value={n} onChange={(e) => setN(e.target.value)} /></label>
          <label className="grid gap-0.5">{t('Board height vs take-off (m)')}<input className="w-24" inputMode="decimal" placeholder="0" value={elev} onChange={(e) => setElev(e.target.value)} /></label>
          <label className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-solid border-line px-2 py-1"><Upload size={13} />{file ? file.name : t('Choose photo')}
            <input type="file" accept="image/jpeg,image/png,image/tiff" className="hidden" onChange={(e) => setFile(e.target.files?.[0] ?? null)} /></label>
          <button className="primary" disabled={!mid || !file || busy} onClick={run}>{busy ? t('Measuring…') : t('Check GSD')}</button>
        </div>
        {err && <p className="m-0 text-bad">{err}</p>}
        {res && (
          <div className="grid gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <Pill c={STATUS_C[res.status]}>{res.status === 'PASS' ? t('Pass') : res.status === 'FAIL' ? t('Fail') : t('Inconclusive')}</Pill>
              <span className="text-meta text-warn">{t('Software check of a photo: field validation needs a real flight over a real board.')}</span>
            </div>
            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">
              <Tile label={t('Planned GSD')} v={`${res.plannedGsdCm} cm`} />
              <Tile label={t('Achieved GSD')} v={res.achievedGsdCm != null ? `${res.achievedGsdCm.toFixed(3)} cm` : '–'} />
              {/* an INCONCLUSIVE photo gets no verdict: its error is shown neutral and marked "not judged", never green */}
              <Tile label={t('Error')} v={res.errorPct == null ? '–' : `${res.errorPct.toFixed(2)} %${res.status === 'INCONCLUSIVE' ? ` (${t('not judged')})` : ''}`}
                c={res.status === 'PASS' ? GREEN : res.status === 'FAIL' ? RED : undefined} />
              <Tile label={t('Limit')} v={`≤ ${res.limitPct} %${res.uncertaintyPct ? ` (± ${res.uncertaintyPct} %)` : ''}`} />
            </div>
            {(res.reasons.length > 0 || res.warnings.length > 0) && (
              <ul className="m-0 grid list-none gap-1 p-0">
                {res.reasons.map((c) => <li key={c} className="flex items-start gap-1.5 text-bad"><CircleAlert size={14} className="mt-0.5 shrink-0" />{reason(c)}</li>)}
                {res.warnings.map((c) => <li key={c} className="flex items-start gap-1.5 text-warn"><CircleHelp size={14} className="mt-0.5 shrink-0" />{warning(c)}</li>)}
              </ul>
            )}
            <div className="grid gap-2 sm:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
              <img src={flight.gsdImage(mid!, res.id, 'overview')} alt={t('Photo used, board boxed')} className="w-full rounded-md border border-solid border-line" />
              {m && <img src={flight.gsdImage(mid!, res.id, 'zoom')} alt={t('The board with its measured outline')} className="w-full rounded-md border border-solid border-line" />}
            </div>
            <table className="w-full border-collapse text-meta">
              <tbody>
                <Row k={t('Board')} v={`${res.inputs.target.widthM} × ${res.inputs.target.heightM} m, ${res.inputs.target.squares[0]} × ${res.inputs.target.squares[1]} ${t('squares')}`} />
                {m && <Row k={t('Board in the photo')} v={`${m.widthPx.toFixed(2)} × ${m.heightPx.toFixed(2)} px (${t('edges')} ${m.edgesPx.top.toFixed(2)} / ${m.edgesPx.bottom.toFixed(2)} / ${m.edgesPx.left.toFixed(2)} / ${m.edgesPx.right.toFixed(2)} px)`} />}
                {m && <Row k={t('GSD along each board side')} v={`${m.gsdAxis1Cm.toFixed(3)} / ${m.gsdAxis2Cm.toFixed(3)} cm (${t('difference')} ${m.anisotropyPct} %)`} />}
                {m && <Row k={t('Measured tilt')} v={`${m.tiltDeg}° (${t('limit')} 10°)`} />}
                {res.approxWidthPx != null && <Row k={t('Board in the photo')} v={`~${res.approxWidthPx} px`} />}
                <Row k={t('Camera')} v={`${res.inputs.camera.widthPx} × ${res.inputs.camera.heightPx} px, ${res.inputs.camera.sensorWidthMm ? `${t('sensor')} ${res.inputs.camera.sensorWidthMm} mm, ${t('focal length')} ${res.inputs.camera.focalMm} mm` : `${t('field of view')} ${res.inputs.camera.diagFovDeg}°`}`} />
                <Row k={t('Photo')} v={`${res.inputs.image.widthPx} × ${res.inputs.image.heightPx} px${res.photoName ? ` · ${res.photoName}` : ''}`} />
                <Row k={t('Planned height')} v={`${res.inputs.planned.heightM} m ${t('above the ground')}`} />
                {res.inputs.photoMeta.relAlt != null && <Row k={t('Height in the photo')} v={`${res.inputs.photoMeta.relAlt} m ${t('above take-off')}${res.expectedAtPhotoHeight ? ` → ${t('expected GSD')} ${res.expectedAtPhotoHeight.gsdCm} cm` : ''}`} />}
                {res.inputs.photoMeta.pitch != null && <Row k={t('Camera angle in the photo')} v={`${res.inputs.photoMeta.pitch}°`} />}
              </tbody>
            </table>
          </div>
        )}
        {list.length > 1 && (
          <details className="text-meta"><summary className="cursor-pointer text-sky">{t('Earlier checks of this mission')}</summary>
            <ul className="m-0 mt-1 grid list-none gap-0.5 p-0">
              {list.map((x) => (
                <li key={x.id}><button className="link small" onClick={() => mid && flight.gsdResult(mid, x.id).then(setRes)}>
                  {new Date(x.at * 1000).toLocaleString()} · <span style={{ color: STATUS_C[x.status] }}>{x.status}</span>{x.errorPct != null && x.status !== 'INCONCLUSIVE' ? ` · ${x.errorPct.toFixed(2)} %` : ''}{x.photo ? ` · ${x.photo}` : ''}</button></li>
              ))}
            </ul>
          </details>
        )}
      </div>
    </Card>
  )
}

const Tile = ({ label, v, c }: { label: string; v: string; c?: string }) => (
  <div className="grid gap-0.5 rounded-lg bg-card2 px-2 py-1.5"><span className="text-cap text-mute">{label}</span><b className="text-body" dir="ltr" style={c ? { color: c } : undefined}>{v}</b></div>
)
const Row = ({ k, v }: { k: string; v: string }) => (
  <tr className="border-0 border-t border-solid border-line"><td className="py-0.5 pe-2 text-mute">{k}</td><td className="py-0.5" dir="auto">{v}</td></tr>
)
