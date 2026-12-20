import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { Box, Camera, Crosshair, FileText, FlaskConical, Layers, Mountain, Play, ShieldCheck, Upload } from 'lucide-react'
import { twinApi, type Analysis, type TvDetail, type TvOverview, type TvRule, type TvRun, type TvTest, type TvVerdict } from './api'
import { useT } from './lang'
import { useTwinText } from './twinMessages'
import { Card, Empty, GREEN, Info, Kpi, ORANGE, PageBar, Pill, RED, SKY, Skeleton, VIOLET } from './kit'

/** Digital Twin validation (Section B, engine/twinval): is the twin geometrically, spatially and semantically right?
 * Four tests, each with its evidence (synthetic software checks or this site's field data), the measurements, the
 * numbered rules behind the verdict and the files. Verdicts come from the engine's rules, never from this page. */

const TESTS: TvTest[] = ['b1', 'b2', 'b3', 'b4']
const ICON: Record<TvTest, ReactNode> = { b1: <Crosshair size={19} />, b2: <Mountain size={19} />, b3: <Camera size={19} />, b4: <Layers size={19} /> }
const VCOL: Record<TvVerdict, string> = { PASS: GREEN, FAIL: RED, INCONCLUSIVE: ORANGE }
const f2 = (v: unknown, d = 2) => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : '–')
const pct = (v: unknown) => (typeof v === 'number' ? `${Math.round(v * 100)}` : '–')
type Src = { kind: 'real' | 'syn'; id: string; test: TvTest }

function useNames() {
  const { t } = useT()
  return {
    name: (x: TvTest) => ({ b1: t('Ground control points'), b2: t('Object heights'), b3: t('Camera calibration'), b4: t('Material classification') })[x],
    goal: (x: TvTest) => ({
      b1: t('Are the orthophoto and the DSM where the surveyed ground targets say they are?'),
      b2: t('Are object heights in the twin (DSM − DTM) the heights measured on site?'),
      b3: t('Does a pixel of a site camera land on the right spot on the ground?'),
      b4: t('Does the material map say what two people independently see on the orthophoto?'),
    })[x],
    method: (x: TvTest) => ({
      b1: t('Surveyed RTK check points (never given to WebODM) are found in the orthophoto (target centre to a fraction of a pixel) and the DSM height is read there. Horizontal and vertical errors are judged separately. Geometry only, no AI.'),
      b2: t('For each measured object: the 95th percentile of DSM − DTM inside its outline, against the tape or laser height. The DSM must also sit on the surveyed outlines and on the bare ground around them. Geometry only, no AI.'),
      b3: t('Each clicked mark is sent from the image to the ground with the calibration that places workers, and compared with its surveyed position. The camera position and orientation are checked too, and each mark is projected back into the image (pixels). Geometry only, no AI.'),
      b4: t('100 random points per site, labelled blind by two people; a third person resolves disagreements. The map is scored before and after the user\'s corrections. Statistics only, no AI.'),
    })[x],
    verdict: (v: TvVerdict) => ({ PASS: t('Pass'), FAIL: t('Fail'), INCONCLUSIVE: t('Inconclusive') })[v],
  }
}

function SourcePill({ kind }: { kind: 'synthetic' | 'real-world' }) {
  const { t } = useT()
  return kind === 'synthetic'
    ? <Pill c={VIOLET} solid={false}><FlaskConical size={12} className="me-1 inline" />{t('Synthetic · software check')}</Pill>
    : <Pill c={SKY} solid={false}><ShieldCheck size={12} className="me-1 inline" />{t('Real-world · field data')}</Pill>
}

/** One rule's explanation in the page language, from the engine's numbers (the engine's English text as a fallback). */
function useRuleText() {
  const { t } = useT()
  const tw = useTwinText()
  return (r: TvRule, cfg: TvRun['config'], simulated: boolean): string => {
    const n = r.numbers ?? {}
    const has = (...k: string[]) => k.every((x) => typeof n[x] === 'number')
    switch (r.rule) {
      case 'B1-H1': return has('n') ? t('{n} check points found ({need} needed)', { n: n.n!, need: String(cfg.min_check_points) }) : tw(r.why)
      case 'B1-H2': return has('rmse_m', 'limit_m') ? t('Horizontal RMSE {v} m (limit {lim} m = 3 × GSD)', { v: f2(n.rmse_m, 3), lim: f2(n.limit_m, 3) }) : tw(r.why)
      case 'B1-V0': return r.status === 'PASS' ? t('Vertical datums of the survey and the DSM match') : t('Vertical datum missing or different, with no geoid separation: heights cannot be compared')
      case 'B1-V1': return r.status === 'PASS' ? t('Vertical threshold set') : t('No vertical threshold approved yet: waits for a field-based requirement')
      case 'B1-V2': return has('rmse_m', 'limit_m') ? t('Vertical RMSE {v} m (limit {lim} m)', { v: f2(n.rmse_m, 3), lim: f2(n.limit_m, 3) }) : tw(r.why)
      case 'B2-N': return has('n') ? t('{n} objects with valid data ({need} needed)', { n: n.n!, need: String(cfg.min_objects) }) : tw(r.why)
      case 'B2-A': return has('median_m') ? t('DSM − DTM on bare ground: median {v} m (limit ±{lim} m)', { v: f2(n.median_m, 3), lim: String(cfg.alignment_bias_m) }) : t('No bare ground around the objects to compare DSM and DTM')
      case 'B2-H': return has('shift_m') ? t('The DSM fits the surveyed outlines {v} m from where it is (limit {lim} m)', { v: f2(n.shift_m), lim: String(cfg.max_shift_m) }) : tw(r.why)
      case 'B2-T': return has('share') ? t('{p} % of objects within ±{tol} m ({need} % needed)', { p: pct(n.share), tol: String(cfg.tolerance_m), need: pct(cfg.min_share_within) }) : tw(r.why)
      case 'B3-N': return has('n') ? t('{n} marks seen and clicked ({need} needed)', { n: n.n!, need: String(cfg.min_marks) }) : tw(r.why)
      case 'B3-C': return has('coverage', 'spread') ? t('Marks cover {p} % of the image ({need} % needed); spread {s} ({sn} needed, 0 = on one line)', { p: pct(n.coverage), need: pct(cfg.min_image_coverage), s: f2(n.spread), sn: String(cfg.min_spread) }) : tw(r.why)
      case 'B3-G': return has('median_m', 'max_m') ? t('Ground-mark error: median {m} m (limit {ml} m), largest {x} m (limit {xl} m)', { m: f2(n.median_m), ml: String(cfg.median_m), x: f2(n.max_m), xl: String(cfg.max_m) }) : tw(r.why)
      case 'B3-P':
        if (has('position_m', 'angle_deg')) return t('Camera position {p} m off (limit {pl} m); orientation {a}° from the marks (limit {al}°)', { p: f2(n.position_m), pl: String(cfg.pose_position_m), a: f2(n.angle_deg), al: String(cfg.pose_angle_deg) })
          + (r.status === 'FAIL' && (n.angle_deg ?? 0) > Number(cfg.pose_angle_deg) ? ` ${t('(a wrong lens also shows here)')}` : '')
        if (has('angle_deg')) return t('Orientation {a}° from the marks; no surveyed camera position, so the position is not checked', { a: f2(n.angle_deg) })
        return t('Too few or bunched marks to check the camera pose')
      case 'B3-R': return has('median_px', 'limit_px', 'ground_max_m') ? t('Reprojection: median {px} px (limit {pl} px); on the ground up to {g} m (limit {gl} m)', { px: f2(n.median_px, 1), pl: f2(n.limit_px, 1), g: f2(n.ground_max_m), gl: String(cfg.max_m) }) : tw(r.why)
      case 'B4-N': if (has('annotators')) return t('{n} annotator(s): two independent annotators are needed', { n: n.annotators! })
        return has('both', 'unresolved') ? t('{b} of {n} points labelled by both; {u} disagreements unresolved', { b: n.both!, n: String(cfg.n_points), u: n.unresolved! }) : tw(r.why)
      case 'B4-K': {
        if (/copy/.test(r.why)) return t('One annotation file is a copy of the other: there is no independent second annotator')
        const s = has('kappa') ? t("Cohen's kappa {k} ({need} needed)", { k: f2(n.kappa), need: String(cfg.min_kappa) }) : tw(r.why)
        return simulated ? `${t('Simulated annotators')}: ${s}` : s
      }
      case 'B4-A': return has('after', 'before') ? t('Accuracy after corrections {a} % ({need} % needed); before corrections {b} % (reported, not judged)', { a: pct(n.after), need: pct(cfg.min_accuracy), b: pct(n.before) }) : tw(r.why)
      default: return tw(r.why)
    }
  }
}

/** Error vectors: each point at its surveyed place, an arrow to where the twin puts it (lengthened to be seen). */
function Vectors({ pts, unit }: { pts: { id: string; x: number; y: number; dx: number; dy: number; bad: boolean; faint?: boolean }[]; unit: string }) {
  const { t } = useT()
  if (pts.length < 2) return <Empty>{t('Not enough points to draw.')}</Empty>
  const W = 520, H = 300, P = 28
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y)
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys)
  const s = Math.min((W - 2 * P) / Math.max(x1 - x0, 1e-6), (H - 2 * P) / Math.max(y1 - y0, 1e-6))
  const big = Math.max(...pts.map((p) => Math.hypot(p.dx, p.dy)), 1e-9)
  const k = Math.max(1, (0.12 * Math.min(W, H)) / (big * s))
  const X = (x: number) => P + (x - x0) * s + ((W - 2 * P) - (x1 - x0) * s) / 2
  const Y = (y: number) => H - P - (y - y0) * s - ((H - 2 * P) - (y1 - y0) * s) / 2
  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-lg bg-card2" role="img" aria-label={t('Error vectors')}>
        <defs><marker id="tvArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" style={{ fill: 'context-stroke' }} /></marker></defs>
        {pts.map((p) => {
          const c = p.bad ? RED : p.faint ? 'var(--muted)' : GREEN
          return (
            <g key={p.id} style={{ color: c }}>
              <circle cx={X(p.x)} cy={Y(p.y)} r={4} style={{ fill: 'none', stroke: c, strokeWidth: 1.5 }} />
              <line x1={X(p.x)} y1={Y(p.y)} x2={X(p.x) + p.dx * s * k} y2={Y(p.y) - p.dy * s * k} style={{ stroke: c, strokeWidth: 1.8 }} markerEnd="url(#tvArrow)" />
              <text x={X(p.x) + 6} y={Y(p.y) - 6} fontSize={10} style={{ fill: 'var(--muted)' }}>{p.id}</text>
            </g>
          )
        })}
      </svg>
      <figcaption className="mt-1 text-cap text-mute">{t('Circles: surveyed position. Arrows: where the twin puts it, lengthened × {k}. Largest error {e} {u}.', { k: Math.round(k), e: f2(big), u: unit })}</figcaption>
    </figure>
  )
}

/** Height error per object with the tolerance band. */
function ErrorBars({ rows, tol }: { rows: { id: string; err: number | null; why?: string }[]; tol: number }) {
  const { t } = useT()
  const m = Math.max(tol * 2, ...rows.map((r) => Math.abs(r.err ?? 0)))
  return (
    <div className="grid gap-1" role="img" aria-label={t('Height error per object')}>
      {rows.map((r) => {
        const bad = r.err == null || Math.abs(r.err) > tol
        return (
          <div key={r.id} className="grid grid-cols-[64px_1fr_64px] items-center gap-2 text-cap">
            <span className="truncate text-mute">{r.id}</span>
            <div className="relative h-3 rounded bg-card2">
              <span className="absolute inset-y-0 bg-good/15" style={{ left: `${50 - (50 * tol) / m}%`, width: `${(100 * tol) / m}%` }} />
              <span className="absolute inset-y-0 w-px bg-line" style={{ left: '50%' }} />
              {r.err != null && <span className="absolute inset-y-0.5 rounded" style={{ background: bad ? RED : GREEN, left: `${50 + Math.min(0, (50 * r.err) / m)}%`, width: `${Math.abs((50 * r.err) / m)}%` }} />}
            </div>
            <span className={bad ? 'font-semibold text-bad' : ''} dir="ltr">{r.err == null ? t('no data') : `${r.err > 0 ? '+' : ''}${r.err.toFixed(3)} m`}</span>
          </div>
        )
      })}
      <span className="text-cap text-mute">{t('Green band: ±{tol} m tolerance. Bars: twin height − measured height.', { tol: String(tol) })}</span>
    </div>
  )
}

function Confusion({ s, title }: { s: { confusion: Record<string, Record<string, number>>; accuracy: number | null; per_class: Record<string, { support: number; precision: number | null; recall: number | null; f1: number | null }> }; title: string }) {
  const { t } = useT()
  const cls = Object.keys(s.confusion)
  const mx = Math.max(1, ...cls.flatMap((a) => cls.map((b) => s.confusion[a][b])))
  const lab = (c: string) => ({ concrete: t('Concrete'), asphalt: t('Asphalt'), soil: t('Soil'), vegetation: t('Vegetation'), metal: t('Metal'), other: t('Other / unknown') })[c] ?? c
  return (
    <div className="grid min-w-0 gap-1.5">
      <b className="text-body">{title} · {t('accuracy')} {pct(s.accuracy)} %</b>
      <div className="overflow-x-auto">
        <table className="tv-table text-cap">
          <thead><tr><th>{t('Reference ↓ / map →')}</th>{cls.map((c) => <th key={c}>{lab(c)}</th>)}<th>{t('Recall')}</th></tr></thead>
          <tbody>{cls.map((a) => (
            <tr key={a}><th>{lab(a)}</th>{cls.map((b) => {
              const v = s.confusion[a][b]
              return <td key={b} style={{ background: v ? `${a === b ? GREEN : RED}${Math.round(20 + (60 * v) / mx).toString(16).padStart(2, '0')}` : undefined }}>{v || ''}</td>
            })}<td>{pct(s.per_class[a]?.recall)}</td></tr>))}
            <tr><th>{t('Precision')}</th>{cls.map((c) => <td key={c}>{pct(s.per_class[c]?.precision)}</td>)}<td /></tr>
            <tr><th>F1</th>{cls.map((c) => <td key={c}>{pct(s.per_class[c]?.f1)}</td>)}<td /></tr>
          </tbody>
        </table>
      </div>
    </div>
  )
}

function Table({ cols, rows }: { cols: { k: string; label: string; f?: (r: Record<string, any>) => ReactNode }[]; rows: Record<string, any>[] }) {  // eslint-disable-line @typescript-eslint/no-explicit-any
  return (
    <div className="max-h-[360px] overflow-auto rounded-lg border border-solid border-line">
      <table className="tv-table w-full text-cap">
        <thead className="sticky top-0 bg-card"><tr>{cols.map((c) => <th key={c.k}>{c.label}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={String(r.id ?? i)}>{cols.map((c) => <td key={c.k}>{c.f ? c.f(r) : String(r[c.k] ?? '–')}</td>)}</tr>)}</tbody>
      </table>
    </div>
  )
}

/** The measurements, chart and numbers of one run, per test. */
function Measurements({ test, run }: { test: TvTest; run: TvRun }) {
  const { t } = useT()
  const tw = useTwinText()
  const m = run.measurements, k = run.metrics
  const bad = (v: boolean) => (v ? 'font-semibold text-bad' : '')
  if (test === 'b1') {
    const lim = Number(k.gsd_m ?? 0) * Number(run.config.h_rmse_gsd_factor ?? 3)
    const pts = m.filter((p) => p.found).map((p) => ({ id: p.id, x: p.survey_E, y: p.survey_N, dx: p.dE, dy: p.dN, bad: p.role === 'check' && p.dH > lim, faint: p.role === 'control' }))
    return (
      <div className="grid gap-3">
        <div className="grid grid-cols-4 gap-2 max-[1100px]:grid-cols-2">
          <Kpi icon={<Crosshair size={17} />} color={SKY} label={t('Horizontal RMSE')} value={f2(k.horizontal?.rmse, 3)} unit=" m" sub={t('{n} check points', { n: k.check_found ?? 0 })} />
          <Kpi icon={<Crosshair size={17} />} color={SKY} label={t('Mean error E / N')} value={`${f2(k.horizontal?.meanE, 3)} / ${f2(k.horizontal?.meanN, 3)}`} unit=" m" />
          <Kpi icon={<Mountain size={17} />} color={SKY} label={t('Vertical RMSE')} value={f2(k.vertical?.rmse, 3)} unit=" m" sub={`${t('bias')} ${f2(k.vertical?.bias, 3)} m`} />
          <Kpi icon={<Mountain size={17} />} color={SKY} label={t('Largest error')} value={f2(k.horizontal?.maxAbs, 3)} unit=" m" sub={`GSD ${f2(k.gsd_m, 3)} m`} />
        </div>
        <Vectors pts={pts} unit="m" />
        <Table rows={m} cols={[
          { k: 'id', label: t('Point') }, { k: 'role', label: t('Role'), f: (r) => (r.role === 'check' ? t('check') : t('control')) },
          { k: 'survey_E', label: t('Surveyed E / N / z'), f: (r) => <span dir="ltr">{f2(r.survey_E, 3)} / {f2(r.survey_N, 3)} / {f2(r.survey_z, 3)}</span> },
          { k: 'product_E', label: t('Twin E / N / z'), f: (r) => (r.found ? <span dir="ltr">{f2(r.product_E, 3)} / {f2(r.product_N, 3)} / {f2(r.product_z, 3)}</span> : <span className="text-bad">{t('not found')}{r.why ? `: ${tw(r.why)}` : ''}</span>) },
          { k: 'dH', label: t('Horizontal error'), f: (r) => <span className={bad(r.role === 'check' && r.dH > lim)} dir="ltr">{f2(r.dH, 3)} m</span> },
          { k: 'dZ', label: t('Vertical error'), f: (r) => <span dir="ltr">{r.dZ == null ? '–' : `${f2(r.dZ, 3)} m`}</span> },
        ]} />
      </div>
    )
  }
  if (test === 'b2') {
    const tol = Number(run.config.tolerance_m ?? 0.5)
    return (
      <div className="grid gap-3">
        <div className="grid grid-cols-4 gap-2 max-[1100px]:grid-cols-2">
          <Kpi icon={<Box size={17} />} color={SKY} label={t('Within ±{tol} m', { tol: String(tol) })} value={`${k.within_tolerance ?? 0}/${k.usable ?? 0}`} sub={`${pct(k.share_within)} %`} />
          <Kpi icon={<Box size={17} />} color={SKY} label={t('Height RMSE')} value={f2(k.rmse_m, 3)} unit=" m" />
          <Kpi icon={<Box size={17} />} color={SKY} label={t('Mean bias')} value={f2(k.bias_m, 3)} unit=" m" />
          <Kpi icon={<Box size={17} />} color={SKY} label={t('DSM shift vs outlines')} value={f2(Math.hypot(...((k.alignment?.best_dsm_shift_m as number[]) ?? [0, 0])))} unit=" m" />
        </div>
        <ErrorBars tol={tol} rows={m.map((o) => ({ id: o.id, err: o.usable ? o.error : null }))} />
        <Table rows={m} cols={[
          { k: 'id', label: t('Object') }, { k: 'category', label: t('Category'), f: (r) => ({ building: t('building'), container: t('container'), tree: t('tree'), temporary: t('temporary structure') } as Record<string, string>)[r.category] ?? r.category },
          { k: 'measured', label: t('Measured height'), f: (r) => <span dir="ltr">{f2(r.measured)} m</span> },
          { k: 'twin_height', label: t('Twin height'), f: (r) => <span dir="ltr">{r.usable ? `${f2(r.twin_height)} m` : t('no data')}</span> },
          { k: 'error', label: t('Error'), f: (r) => <span className={bad(!r.usable || Math.abs(r.error) > tol)} dir="ltr">{r.usable ? `${r.error > 0 ? '+' : ''}${f2(r.error, 3)} m` : '–'}</span> },
          { k: 'why', label: t('Why'), f: (r) => (r.why?.length ? r.why.map((w: string) => tw(w)).join('; ') : '') },
        ]} />
      </div>
    )
  }
  if (test === 'b3') {
    const mx = Number(run.config.max_m ?? 1)
    const seen = m.filter((p) => p.ground_error_m != null)
    return (
      <div className="grid gap-3">
        <div className="grid grid-cols-4 gap-2 max-[1100px]:grid-cols-2">
          <Kpi icon={<Crosshair size={17} />} color={SKY} label={t('Ground error (median / max)')} value={`${f2(k.ground_error_m?.median)} / ${f2(k.ground_error_m?.max)}`} unit=" m" />
          <Kpi icon={<Camera size={17} />} color={SKY} label={t('Reprojection (pixels)')} value={f2(k.reprojection_px?.median, 1)} unit=" px" sub={t('limit {l} px', { l: f2(k.reprojection_limit_px, 1) })} />
          <Kpi icon={<Camera size={17} />} color={SKY} label={t('Reprojection on the ground')} value={f2(k.reprojection_ground_max_m)} unit=" m" sub={t('largest')} />
          <Kpi icon={<Camera size={17} />} color={SKY} label={t('Camera pose')} value={`${f2(k.pose?.position_error_m)} m · ${f2(k.pose?.angle_vs_marks_deg)}°`} sub={`${t('coverage')} ${pct(k.coverage)} % · ${t('spread')} ${f2(k.spread)}`} />
        </div>
        <Vectors unit="m" pts={seen.map((p) => ({ id: p.id, x: p.survey_E, y: p.survey_N, dx: p.dE, dy: p.dN, bad: p.ground_error_m > mx }))} />
        <Table rows={m} cols={[
          { k: 'id', label: t('Mark') }, { k: 'u', label: t('Pixel (u, v)'), f: (r) => (r.visible === false ? t('not visible') : <span dir="ltr">{f2(r.u, 1)}, {f2(r.v, 1)}</span>) },
          { k: 'ground_error_m', label: t('Ground error'), f: (r) => <span className={bad(r.ground_error_m > mx)} dir="ltr">{r.ground_error_m == null ? '–' : `${f2(r.ground_error_m)} m`}</span> },
          { k: 'reprojection_px', label: t('Reprojection (pixels)'), f: (r) => <span dir="ltr">{r.reprojection_px == null ? '–' : `${f2(r.reprojection_px, 1)} px`}</span> },
          { k: 'reprojection_ground_m', label: t('Reprojection on the ground'), f: (r) => <span className={bad(r.reprojection_ground_m > mx)} dir="ltr">{r.reprojection_ground_m == null ? '–' : `${f2(r.reprojection_ground_m)} m`}</span> },
          { k: 'metres_per_px', label: t('Metres per pixel there'), f: (r) => <span dir="ltr">{f2(r.metres_per_px, 3)}</span> },
          { k: 'distance_from_camera_m', label: t('Distance from camera'), f: (r) => <span dir="ltr">{r.distance_from_camera_m == null ? '–' : `${f2(r.distance_from_camera_m, 0)} m`}</span> },
        ]} />
      </div>
    )
  }
  const lab = (c: string | null) => (c == null ? '–' : ({ concrete: t('Concrete'), asphalt: t('Asphalt'), soil: t('Soil'), vegetation: t('Vegetation'), metal: t('Metal'), other: t('Other / unknown') } as Record<string, string>)[c] ?? c)
  return (
    <div className="grid gap-3">
      <div className="grid grid-cols-4 gap-2 max-[1100px]:grid-cols-2">
        <Kpi icon={<Layers size={17} />} color={SKY} label={t('Before corrections')} value={k.before_corrections ? pct(k.before_corrections.accuracy) : '–'} unit=" %" sub={t('the model alone')} />
        <Kpi icon={<Layers size={17} />} color={SKY} label={t('After corrections')} value={k.after_corrections ? pct(k.after_corrections.accuracy) : '–'} unit=" %" sub={t('with the user\'s corrections')} />
        <Kpi icon={<Layers size={17} />} color={k.simulated_annotators ? VIOLET : SKY} label={k.simulated_annotators ? t('Kappa (simulated annotators)') : t("Cohen's kappa")} value={f2(k.kappa)} sub={k.simulated_annotators ? t('not human agreement') : t('two annotators')} />
        <Kpi icon={<Layers size={17} />} color={SKY} label={t('Disputed labels')} value={k.disputed == null ? '–' : String(k.disputed)} sub={k.disputed_pct != null ? `${k.disputed_pct} %` : undefined} />
      </div>
      <p className="m-0 rounded-lg bg-card2 px-3 py-2 text-body"><b>{t('Production classifier')}:</b> {k.production_classifier_status?.startsWith('NOT') ? t('NOT YET VALIDATED: no real two-annotator reference yet') : t('validated on this site only')}</p>
      {k.before_corrections && k.after_corrections && (
        <div className="grid grid-cols-2 gap-3 max-[1300px]:grid-cols-1">
          <Confusion s={k.before_corrections} title={t('Before corrections (independent model performance)')} />
          <Confusion s={k.after_corrections} title={t('After corrections (not independent)')} />
        </div>
      )}
      <Table rows={m} cols={[
        { k: 'id', label: t('Point') }, { k: 'annotator_1', label: t('Annotator 1'), f: (r) => lab(r.annotator_1) }, { k: 'annotator_2', label: t('Annotator 2'), f: (r) => lab(r.annotator_2) },
        { k: 'reference', label: t('Reference'), f: (r) => <>{lab(r.reference)}{r.disputed ? <span className="text-mute"> · {t('resolved')}</span> : ''}</> },
        { k: 'map_before', label: t('Map before'), f: (r) => <span className={bad(r.map_before !== r.reference)}>{lab(r.map_before)}</span> },
        { k: 'map_after', label: t('Map after'), f: (r) => <span className={bad(r.map_after !== r.reference)}>{lab(r.map_after)}</span> },
      ]} />
    </div>
  )
}

/** Field data for this site: the upload form of each test (supervisors). */
function RunForm({ a, test, ov, onDone }: { a: Analysis; test: TvTest; ov: TvOverview; onDone: (id: string) => void }) {
  const { t } = useT()
  const tw = useTwinText()
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [cam, setCam] = useState(ov.cameras.find((c) => c.validatable)?.id ?? '')
  const submit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    setBusy(true); setErr('')
    try {
      const fd = test === 'b4' ? undefined : new FormData(e.currentTarget)
      if (fd && test === 'b3') fd.set('camera', cam)
      const r = await twinApi.start(a.id, test, fd)
      onDone(r.id)
    } catch (x) { setErr((x as Error).message) } finally { setBusy(false) }
  }
  const file = (name: string, accept: string, label: string) => (
    <label className="grid gap-1 text-body"><span className="text-mute">{label}</span><input required type="file" name={name} accept={accept} className="text-cap" /></label>
  )
  const missing = test === 'b1' ? !ov.siteFiles['ortho.tif'] || !ov.siteFiles['dsm.tif'] : test === 'b2' ? !ov.siteFiles['dsm.tif'] || !ov.siteFiles['dtm.tif'] : false
  return (
    <form onSubmit={submit} className="grid gap-2.5">
      {missing && <p className="m-0 text-body text-bad">{t('This site has no drone model files for this test.')}</p>}
      {test === 'b1' && <>
        {file('survey', '.csv,text/csv', t('RTK survey (CSV: id, role, x, y, z, crs, units, vertical_datum)'))}
        <label className="grid gap-1 text-body"><span className="text-mute">{t('Vertical datum of the DSM')}</span>
          <select name="vertical_datum" defaultValue=""><option value="">{t('Unknown (vertical stays inconclusive)')}</option><option value="EGM96">EGM96</option><option value="WGS84-ellipsoid">{t('WGS84 ellipsoid')}</option></select></label>
        <label className="grid gap-1 text-body"><span className="text-mute">{t('Control points given to WebODM (ids, comma separated)')}</span><input name="gcp_used" placeholder="GCP1, GCP2, GCP3, GCP4, GCP5" /></label>
      </>}
      {test === 'b2' && file('objects', '.geojson,.json,application/geo+json', t('Measured objects (GeoJSON outlines with id, category, measured_height, units, method)'))}
      {test === 'b3' && (ov.cameras.some((c) => c.validatable) ? <>
        <label className="grid gap-1 text-body"><span className="text-mute">{t('Camera (automatic calibration)')}</span>
          <select value={cam} onChange={(e) => setCam(e.target.value)}>{ov.cameras.filter((c) => c.validatable).map((c) => <option key={c.id} value={c.id}>{c.id}</option>)}</select></label>
        {file('marks', '.csv,text/csv', t('Surveyed marks (CSV: id, E, N, z, crs, u, v)'))}
        <span className="text-body text-mute">{t('Surveyed lens position (optional, site CRS)')}</span>
        <div className="grid grid-cols-3 gap-1.5"><input name="cam_e" placeholder="E" inputMode="decimal" /><input name="cam_n" placeholder="N" inputMode="decimal" /><input name="cam_z" placeholder="z" inputMode="decimal" /></div>
      </> : <Empty>{t('No camera with an automatic calibration on this site. 4-point calibrations cannot be checked yet.')}</Empty>)}
      {test === 'b4' && (ov.b4.prepared ? <div className="grid gap-1 text-body">
        <span>{t('{n} points prepared.', { n: ov.b4.points ?? 0 })}</span>
        {(ov.b4.annotators ?? []).map((x) => <span key={x.name} className="text-mute">{x.simulated ? `${t('Simulated')} · ` : ''}{x.name}: {x.labelled}/{ov.b4.points}{x.submitted ? ` · ${t('submitted')}` : ''}</span>)}
        {!ov.b4.annotators?.length && <span className="text-mute">{t('No labels yet.')}</span>}
        <span className="text-mute">{t('{n} disagreements resolved.', { n: ov.b4.resolved ?? 0 })}</span>
      </div> : <Empty>{t('No annotation session yet. Start the annotation tool on the engine computer:')}</Empty>)}
      {test === 'b4' && <code className="break-all rounded bg-card2 px-2 py-1 text-cap" dir="ltr">{ov.b4.tool ?? `cd engine && .venv/bin/python ../tools/twinval/b4_annotate.py ${a.id}`}</code>}
      {err && <p role="alert" className="m-0 text-body text-bad">{tw(err)}</p>}
      <button className="primary flex items-center justify-center gap-1.5" disabled={busy || missing || (test === 'b3' && !cam) || (test === 'b4' && !ov.b4.prepared)}>
        {test === 'b4' ? <Play size={15} /> : <Upload size={15} />}{busy ? t('Checking…') : test === 'b4' ? t('Score the annotations') : t('Upload and check')}</button>
    </form>
  )
}

/** The approved thresholds of a test, in the page language (from the engine's configuration). */
function useLimits() {
  const { t } = useT()
  return (x: TvTest, c: Record<string, number | boolean | null>): [string, string][] => {
    const v = (k: string) => String(c[k])
    if (x === 'b1') return [['B1-H1', t('At least {n} independent check points (recommended: 5 control + 5 check)', { n: v('min_check_points') })],
      ['B1-H2', t('Horizontal RMSE ≤ {f} × GSD', { f: v('h_rmse_gsd_factor') })],
      ['B1-V', c.v_rmse_m == null ? t('Vertical: no threshold approved yet, so always inconclusive') : t('Vertical RMSE ≤ {v} m', { v: v('v_rmse_m') })]]
    if (x === 'b2') return [['B2-T', t('At least {p} % of objects within ±{tol} m', { p: pct(c.min_share_within), tol: v('tolerance_m') })],
      ['B2-H', t('DSM within {s} m of the surveyed outlines', { s: v('max_shift_m') })], ['B2-A', t('DSM − DTM on bare ground within ±{a} m', { a: v('alignment_bias_m') })],
      ['B2-N', t('At least {n} measured objects', { n: v('min_objects') })]]
    if (x === 'b3') return [['B3-G', t('Ground marks: median ≤ {m} m, largest ≤ {x} m', { m: v('median_m'), x: v('max_m') })],
      ['B3-P', t('Camera position ≤ {p} m, orientation ≤ {a}°', { p: v('pose_position_m'), a: v('pose_angle_deg') })],
      ['B3-R', t('Reprojection ≤ f × tan {a}° pixels and ≤ {x} m on the ground', { a: v('pose_angle_deg'), x: v('max_m') })],
      ['B3-N/C', t('At least {n} marks covering {c} % of the image, spread ≥ {s}', { n: v('min_marks'), c: pct(c.min_image_coverage), s: v('min_spread') })]]
    return [['B4-N', t('{n} random points labelled by two people', { n: v('n_points') })],
      ['B4-K', t("Cohen's kappa ≥ {k}, else inconclusive", { k: v('min_kappa') })], ['B4-A', t('Accuracy after corrections ≥ {a} %', { a: pct(c.min_accuracy) })]]
  }
}

export function TwinValidation({ a, canManage, view }: { a: Analysis; canManage: boolean; view: ReactNode }) {
  const { t } = useT()
  const N = useNames()
  const ruleText = useRuleText()
  const tw = useTwinText()
  const limits = useLimits()
  const [ov, setOv] = useState<TvOverview | null>(null)
  const [err, setErr] = useState('')
  const [test, setTest] = useState<TvTest>('b1')
  const [src, setSrc] = useState<Src | null>(null)
  const [d, setD] = useState<TvDetail | null>(null)
  const [loading, setLoading] = useState(false)

  const load = useCallback(() => twinApi.overview(a.id).then(setOv, (e) => setErr((e as Error).message)), [a.id])
  useEffect(() => { load() }, [load])
  const T = ov?.tests.find((x) => x.id === test)
  const cases = useMemo(() => ov?.synthetic?.cases.filter((c) => c.test.toLowerCase() === test) ?? [], [ov, test])
  // default evidence: this site's latest field run, else the first positive synthetic case
  useEffect(() => {
    if (!ov) return
    const real = ov.tests.find((x) => x.id === test)?.runs.find((r) => r.validationType === 'real-world')
    const syn = cases.find((c) => c.kind.startsWith('positive')) ?? cases[0]
    setSrc((prev) => {   // keep the evidence being looked at (e.g. a run just uploaded) while it still exists for this test
      const ok = prev && prev.test === test && (prev.kind === 'real' ? ov.tests.find((x) => x.id === test)?.runs.some((r) => r.id === prev.id) : cases.some((c) => c.case === prev.id))
      return ok ? prev : real ? { kind: 'real', id: real.id, test } : syn ? { kind: 'syn', id: syn.case, test } : null
    })
  }, [ov, test, cases])
  useEffect(() => {
    if (!src) { setD(null); return }
    let live = true
    setLoading(true)
    ;(src.kind === 'real' ? twinApi.run(a.id, test, src.id) : twinApi.synthetic(a.id, test, src.id))
      .then((x) => { if (live) setD(x) }, (e) => { if (live) setErr((e as Error).message) }).finally(() => { if (live) setLoading(false) })
    return () => { live = false }
  }, [a.id, test, src])

  const run = d?.run
  const rules = run ? [...run.rules].sort((x, y) => ({ FAIL: 0, INCONCLUSIVE: 1, PASS: 2 })[x.status] - ({ FAIL: 0, INCONCLUSIVE: 1, PASS: 2 })[y.status]) : []
  const sim = !!run?.metrics?.simulated_annotators
  const kindLabel = (k: string) => ({ positive: t('positive'), negative: t('negative'), boundary: t('boundary'), 'error injection': t('error injection'),
    'insufficient data': t('insufficient data'), 'layout warning': t('layout warning'), 'positive (approved layout)': t('positive (approved layout)'),
    'documented limit (not detectable)': t('documented limit'), 'insufficient data (vertical)': t('insufficient data') } as Record<string, string>)[k] ?? k

  return (
    <div className="sg-enter flex min-h-0 flex-1 flex-col gap-2.5 overflow-auto bg-bg p-2.5">
      <PageBar icon={<ShieldCheck size={18} />} color={SKY} title={t('Digital twin validation')}
        info={<><p className="m-0">{t('Four checks of the drone twin: positions (B1), heights (B2), site cameras (B3) and materials (B4).')}</p>
          <p className="m-0">{t('Each result says where its evidence comes from: synthetic test data (a software check with a known answer) or this site\'s field measurements (real-world). Only real-world results say how accurate this twin is.')}</p>
          <p className="m-0">{t('Verdicts follow numbered rules with approved thresholds ({d}); no AI decides.', { d: ov?.approved.date ?? '' })}</p></>}
        actions={view} />
      {err && <p role="alert" className="m-0 rounded-lg bg-bad/10 px-3 py-2 text-body text-bad">{tw(err)}</p>}
      {ov?.testSite && <p className="m-0 rounded-lg bg-[#a855f71a] px-3 py-2 text-body"><FlaskConical size={14} className="me-1 inline" />{t('Test site: everything uploaded here is labelled synthetic and never counts as field validation.')}</p>}
      {!ov ? <div className="grid grid-cols-4 gap-2.5">{TESTS.map((x) => <Skeleton key={x} />)}</div> : (
        <section className="grid grid-cols-4 gap-2.5 max-[1200px]:grid-cols-2" aria-label={t('Tests')}>
          {ov.tests.map((x) => {
            const real = x.runs.find((r) => r.validationType === 'real-world')
            const tot = ov.synthetic?.totals[x.id.toUpperCase()]
            return (
              <button key={x.id} onClick={() => setTest(x.id)} aria-pressed={test === x.id}
                className={`sg-lift rounded-xl border-0 bg-transparent p-0 text-start ${test === x.id ? 'ring-2 ring-accent' : ''}`}>
                <Kpi icon={ICON[x.id]} color={SKY} label={`${x.id.toUpperCase()} · ${N.name(x.id)}`}
                  value={real ? N.verdict(real.verdict) : t('No field data')} tone={real ? VCOL[real.verdict] : undefined}
                  sub={tot ? t('Software check: {m}/{n} synthetic', { m: tot.matching, n: tot.cases }) : t('No synthetic evidence on this engine')} />
              </button>
            )
          })}
        </section>
      )}
      {ov && T && (
        <div className="grid min-h-0 grid-cols-[340px_minmax(0,1fr)] gap-2.5 max-[1100px]:grid-cols-1">
          <div className="grid content-start gap-2.5">
            <Card icon={ICON[test]} title={`${test.toUpperCase()} · ${N.name(test)}`} extra={<Info>{N.method(test)}</Info>}>
              <p className="m-0 text-body">{N.goal(test)}</p>
              <ul className="m-0 mt-2 grid list-none gap-1 p-0 text-cap text-mute">
                {limits(test, T.config).map(([r, x]) => <li key={r}><b className="text-ink">{r}</b> {x}</li>)}
              </ul>
            </Card>
            <Card icon={<FileText size={18} />} title={t('Evidence')}>
              <div className="grid gap-2">
                <span className="text-cap font-semibold text-mute">{ov.testSite ? t('Runs on this test site') : t('Field data (this site)')}</span>
                {T.runs.length ? T.runs.map((r) => (
                  <button key={r.id} onClick={() => setSrc({ kind: 'real', id: r.id, test })} aria-pressed={src?.kind === 'real' && src.id === r.id}
                    className={`flex items-center gap-2 rounded-lg border border-solid px-2 py-1.5 text-start ${src?.kind === 'real' && src.id === r.id ? 'border-accent bg-card2' : 'border-line bg-transparent'}`}>
                    <Pill c={VCOL[r.verdict]}>{N.verdict(r.verdict)}</Pill><span className="truncate text-cap" dir="ltr">{r.at.slice(0, 16).replace('T', ' ')}</span>
                    {r.validationType === 'synthetic' && <span className="ms-auto"><SourcePill kind="synthetic" /></span>}
                  </button>)) : <Empty>{t('No field measurements yet: B{n} is not field-validated for this site.', { n: test.slice(1) })}</Empty>}
                <span className="mt-1 text-cap font-semibold text-mute">{t('Synthetic test cases (software check)')}</span>
                <select value={src?.kind === 'syn' ? src.id : ''} onChange={(e) => e.target.value && setSrc({ kind: 'syn', id: e.target.value, test })} aria-label={t('Synthetic test cases (software check)')}>
                  <option value="">{t('Choose a case…')}</option>
                  {cases.map((c) => <option key={c.case} value={c.case}>{c.case} · {kindLabel(c.kind)} · {c.got === 'REFUSED' ? t('Refused') : N.verdict(c.got as TvVerdict)}{c.match ? '' : ' ✗'}</option>)}
                </select>
              </div>
            </Card>
            {canManage && (
              <Card icon={<Upload size={18} />} title={test === 'b4' ? t('Human annotation') : t('Check with field data')}
                extra={<Info>{test === 'b4' ? t('Two people label the same points without seeing each other\'s labels; a third person resolves disagreements. Simulated annotators never count for a real site.') : t('Upload this site\'s field measurements. The result is stored with its input files and marked real-world.')}</Info>}>
                <RunForm a={a} test={test} ov={ov} onDone={async (id) => { await load(); setSrc({ kind: 'real', id, test }) }} />
              </Card>
            )}
          </div>
          <div className="grid min-w-0 content-start gap-2.5">
            {loading && !run ? <Skeleton h={320} /> : !run ? <Card icon={<ShieldCheck size={18} />} title={t('Result')}><Empty>{t('Choose evidence on the left.')}</Empty></Card> : (
              <>
                <Card icon={<ShieldCheck size={18} />} tone={VCOL[run.verdict]} title={`${N.verdict(run.verdict)}`}
                  extra={<span className="flex flex-wrap items-center gap-1.5"><SourcePill kind={run.validationType} /><span className="text-cap text-mute" dir="ltr">{src?.kind === 'syn' ? src.id : ''} {run.at.slice(0, 16).replace('T', ' ')}</span></span>}>
                  <div className="grid gap-2">
                    {run.validationType === 'synthetic' && <p className="m-0 rounded-lg bg-[#a855f71a] px-3 py-2 text-body">{t('Synthetic data with a known answer: this shows the check works. It says nothing about the accuracy of this site\'s twin.')}
                      {d?.truth && <> {t('Expected outcome from the generator\'s truth: {e}.', { e: String(d.truth.expect ?? d.truth.expect_h ?? '–') })}</>}
                      {test === 'b1' && run.config.v_rmse_m != null && <> <b>{t('This software test sets a vertical limit of {v} m only to exercise the vertical rule; the real vertical limit is not set.', { v: String(run.config.v_rmse_m) })}</b></>}</p>}
                    {sim && <p className="m-0 rounded-lg bg-[#a855f71a] px-3 py-2 text-body">{t('Simulated annotators: their agreement is a software check, never human agreement.')}</p>}
                    {run.errors.length > 0 && <div role="alert" className="rounded-lg bg-bad/10 px-3 py-2 text-body text-bad"><b>{t('Input refused')}:</b> {run.errors.map((x) => tw(x)).join(' · ')}</div>}
                    <ul className="m-0 grid list-none gap-1.5 p-0">
                      {rules.map((r) => (
                        <li key={r.rule} className="flex items-start gap-2 text-body">
                          <Pill c={VCOL[r.status]}>{N.verdict(r.status)}</Pill><b className="flex-none">{r.rule}</b><span className="min-w-0">{ruleText(r, run.config, sim)}</span>
                        </li>))}
                    </ul>
                    {run.warnings.length > 0 && <details className="text-body"><summary className="cursor-pointer text-mute">{t('{n} warnings', { n: run.warnings.length })}</summary>
                      <ul className="m-0 mt-1 grid gap-0.5 ps-5 text-cap text-mute">{run.warnings.map((w) => <li key={w}>{tw(w)}</li>)}</ul></details>}
                  </div>
                </Card>
                {run.measurements.length > 0 && <Card icon={ICON[test]} title={t('Measurements: field truth vs twin')}><Measurements test={test} run={run} /></Card>}
                <Card icon={<FileText size={18} />} title={t('Evidence files')}
                  extra={<span className="text-cap text-mute" dir="ltr">{t('software')} {run.software.twinvalSha256}</span>}>
                  <ul className="m-0 grid list-none gap-1 p-0 text-body">
                    {d!.files.map((f) => <li key={f.name}><a href={twinApi.fileUrl(a.id, test, src!, f.name)} target="_blank" rel="noreferrer" className="text-sky">{f.name}</a> <span className="text-cap text-mute">{Math.max(1, Math.round(f.bytes / 1024))} kB</span></li>)}
                  </ul>
                  <p className="m-0 mt-2 text-cap text-mute">{t('Thresholds used')}: <span dir="ltr">{Object.entries(run.config).map(([k, v]) => `${k}=${v ?? '—'}`).join(' · ')}</span></p>
                </Card>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
