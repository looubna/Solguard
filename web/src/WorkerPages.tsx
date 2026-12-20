import { useCallback, useEffect, useMemo, useState } from 'react'
import { Line, LineChart, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, type CrewMember, type WorkerRow } from './api'
import { LANGS, WORKER_LANGS, dir, isWorkerLang, t as tr, type Lang, type WorkerLang } from './i18n'
import { LEVEL_COLOR, LEVEL_INK } from './colors'
import { ConfirmButton, FileInput } from './ui'
import { WristbandConnect } from './WristbandConnect'
import { PhotoCrop } from './PhotoCrop'
import { BreakTimeline } from './BreakTimeline'
import { InstructionCard, instructionShort } from './Assessment'
import { tx, useT } from './lang'
import { MedicalSignIn } from './account'
import { BlurCell, LockedChart } from './MedicalLock'

/** Initials for a worker: "Ana Ruiz" -> "AR", no name -> the end of the worker code. */
export const initials = (w: { id: string; name?: string | null }) =>
  w.name ? w.name.split(/\s+/).filter(Boolean).slice(0, 2).map((p) => p[0].toUpperCase()).join('') : w.id.slice(-3)
export const hhmm = (iso: string) => iso.slice(11, 16)
export const TIP = { fontSize: 12, background: 'var(--panel)', border: '1px solid var(--line)', color: 'var(--text)' }
const mins = (iso: string) => +iso.slice(11, 13) * 60 + +iso.slice(14, 16)
const clock = (m: number) => `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(Math.round(m % 60)).padStart(2, '0')}`
export const LevelChip = ({ l, label }: { l: number; label: string }) => <span className="chip" style={{ background: LEVEL_COLOR[l], color: LEVEL_INK[l] }}>{l >= 3 ? '⚠ ' : ''}{label}</span>

/** The worker's photo when registered with one, else initials on the level colour. */
export function Avatar({ aid, m, level, cls = '', v = 0, children }: {
  aid: string; m: { id: string; name?: string | null; photo?: boolean }; level: number | null; cls?: string; v?: number; children?: React.ReactNode
}) {
  const style = level == null ? undefined : { background: LEVEL_COLOR[level], color: LEVEL_INK[level], borderColor: LEVEL_COLOR[level] }
  return (
    <span className={`avatar ${cls}${m.photo ? ' has-photo' : ''}`} style={style}>
      {m.photo ? <img src={api.crewPhotoUrl(aid, m.id, v)} alt="" /> : initials(m)}{children}
    </span>
  )
}

const INTENSITY: Record<string, string> = { light: 'Light', moderate: 'Moderate', heavy: 'Heavy', 'very heavy': 'Very heavy' }
export const CLOTHING: Record<string, string> = {
  work_clothes: 'Work clothes (long sleeves, trousers)', cloth_coveralls: 'Cloth coveralls', double_layer_cloth: 'Double-layer cloth clothing (+3 °C)',
  sms_coveralls: 'SMS polypropylene coveralls (+0.5 °C)', polyolefin_coveralls: 'Polyolefin coveralls (+1 °C)',
  vapour_barrier: 'Vapour-barrier coveralls, e.g. chemical suit (+11 °C)',
}
const SEX: Record<string, string> = { F: 'Female', M: 'Male', X: 'Other / not given' }
const DEVICE_TYPES = ['SOLGUARD wristband']   // the one device: heart rate, skin temperature, motion (IMU)
export const BLOOD_TYPES = ['A+', 'A-', 'B+', 'B-', 'AB+', 'AB-', 'O+', 'O-']
export const WRISTBAND_IMG = '/brand/solguard-wristband.png'

/** Heart-rate bands for the chart: personal upper limit if set, else 80 % / 90 % of the age-predicted maximum
 * (Tanaka et al. 2001: 208 - 0.7 x age; age 40 when unknown). */
function hrBands(m: CrewMember | undefined) {
  const age = m?.birthYear ? new Date().getFullYear() - m.birthYear : 40
  const max = 208 - 0.7 * age
  const danger = Math.round(0.9 * max)
  const caution = Math.min(m?.hrHigh ?? Math.round(0.8 * max), danger - 1)
  return { caution, danger, from: m?.hrHigh ? tx('personal limit') : m?.birthYear ? tx('age {a}', { a: age }) : tx('age unknown, 40 assumed') }
}

const limit = (what: string, lo: number | null | undefined, hi: number | null | undefined, unit: string) =>
  lo || hi ? `${what} ${[lo ? tx('below {v}', { v: lo }) : null, hi ? tx('above {v}', { v: hi }) : null].filter(Boolean).join(` ${tx('or')} `)} ${unit}` : null

/** One worker's page: who they are, the current level (or heart rate in the health & safety view), the readings of
 * the day as a table, and charts with Normal / Caution / Danger bands. */
export function WorkerPage({ aid, w, member, lang, health, onBack, onEdit, onEvent, say, tools, backLabel }: {
  backLabel?: string; aid: string; w?: WorkerRow; member: CrewMember; lang: Lang; health: boolean; onBack: () => void; onEdit?: () => void; tools?: React.ReactNode
  onEvent: (kind: string, minutes?: number) => Promise<void>; say: (w: WorkerRow, l?: Lang) => string
}) {
  const { t } = useT()
  const [reg, setReg] = useState<CrewMember | undefined>(undefined)
  useEffect(() => { if (health) api.crew(aid).then((c) => setReg(c.find((x) => x.id === member.id)), () => setReg(undefined)) }, [aid, member.id, health])
  const m = { ...member, ...(health ? reg : {}) }
  const lvl = w && w.signal !== 'off' ? w.level : null
  const trend = w?.measurements?.trend ?? []
  const series = useMemo(() => (health && trend.length ? trend.map((p) => ({ time: hhmm(p.t), x: mins(p.t), level: p.level ?? 0, hr: p.hr, core: p.core, skin: p.skin }))
    : (w?.series ?? []).map((p) => ({ time: hhmm(p.t), x: mins(p.t), level: p.level, hr: undefined, core: undefined, skin: undefined }))), [w, health, trend])
  const bands = hrBands(m)
  // the band charts use the wristband log (body values: medical staff only): one point per minute, the mean of its readings
  const [logRows, setLogRows] = useState<Record<string, string | number | null>[]>([])
  const chart = useMemo(() => {
    const by = new Map<string, { hr: number[]; core: number[] }>()
    for (const r of logRows) {
      const k = String(r.time ?? '').slice(0, 16)
      if (!k) continue
      const b = by.get(k) ?? { hr: [], core: [] }
      if (typeof r.hr === 'number') b.hr.push(r.hr)
      if (typeof r.core === 'number') b.core.push(r.core)
      by.set(k, b)
    }
    const avg = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : undefined)
    return [...by.entries()].sort(([a], [b]) => a.localeCompare(b))
      .map(([k, b]) => ({ time: k.slice(11, 16), x: mins(k), hr: b.hr.length ? Math.round(avg(b.hr)!) : undefined, core: avg(b.core) }))
      .filter((p) => p.hr != null)
      // no readings for more than 5 min (off shift, no signal): break the line instead of drawing across the gap
      .flatMap((p, i, all) => (i && p.x - all[i - 1].x > 5 ? [{ time: '', x: p.x - 1, hr: undefined, core: undefined }, p] : [p]))
  }, [logRows])
  const age = m.birthYear ? new Date().getFullYear() - m.birthYear : null
  const wl: WorkerLang = isWorkerLang(w?.lang ?? m.lang) ? (w?.lang ?? m.lang) as WorkerLang : lang
  const [done, setDone] = useState('')
  const info: [string, string | null | undefined][] = [
    [t('Worker code'), m.id], [t('Occupation / job type'), m.trade], [t('Crew'), m.crew], [t('Work intensity'), m.intensity ? t(INTENSITY[m.intensity]) : null],
    [t('Clothing'), m.clothing ? t(CLOTHING[m.clothing]) : null],
    [t('Device language'), isWorkerLang(w?.lang ?? m.lang) ? WORKER_LANGS.find((l) => l.id === wl)?.name : t('not sent by the device (messages in {l})', { l: LANGS.find((l) => l.id === lang)?.name ?? '' })],
    [t('Device'), [m.deviceType && t(m.deviceType), m.device].filter(Boolean).join(' · ') || null],
    ...(health ? [
      [t('Age'), age != null ? t('{a} (born {y})', { a: age, y: m.birthYear ?? '' }) : null], [t('Sex'), m.sex ? t(SEX[m.sex]) : null],
      [t('Height'), m.heightCm ? `${m.heightCm} cm` : null], [t('Weight'), m.weightKg ? `${m.weightKg} kg` : null],
      [t('Resting heart rate'), m.hrRest ? `${m.hrRest} bpm` : t('estimated from the readings')],
      [t('Blood type'), m.bloodType], [t('Blood pressure'), m.bloodPressure ? `${m.bloodPressure} mmHg` : null],
      [t('Personal alert limits'), [limit(t('heart rate'), m.hrLow, m.hrHigh, 'bpm'), limit(t('skin'), m.tempLow, m.tempHigh, '°C')].filter(Boolean).join('; ') || t('none')],
      [t('Notes'), m.notes],
    ] as [string, string | null | undefined][] : []),
  ]
  const ev = async (k: string) => { await onEvent(k); setDone(`${tr(lang, 'recorded')}: ${tr(lang, `ev.${k}`)}`) }
  return (
    <div className="wp">
      <div className="board-bar">
        <button onClick={onBack}>{backLabel ?? t('← Crew')}</button>
        <h1>{m.name} <span className="muted">· {t('worker page')}</span></h1>
        <span className="grow" />
        {tools}
        {onEdit && <button onClick={onEdit}>{t('Edit registration')}</button>}
      </div>

      <div className="wp-top wp-top-one">
        <section className="b-card wp-info">
          <h2>{t('Worker information')}</h2>
          <div className="wp-id">
            <div className="wp-photo">
              <Avatar aid={aid} m={m} level={lvl} cls="huge" />
              {health && w?.measurements
                ? <span className="wp-big" style={{ color: lvl != null && lvl >= 2 ? LEVEL_COLOR[lvl] : undefined }}>{w.measurements.hr}<small>bpm</small></span>
                : lvl != null ? <LevelChip l={lvl} label={(w && instructionShort(w, lang)) ?? tr(lang, `level.${lvl}`)} /> : <span className="chip nosignal">{w ? (w.offTime === 'ban_break' ? tr(lang, 'banBreak', { until: w.offUntil ?? '' }) : tr(lang, 'offShift')) : tr(lang, 'notConnected')}</span>}
            </div>
            <dl className="wp-fields">{info.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v || '–'}</dd></div>)}</dl>
          </div>
          {w && <div className="wp-now" dir={dir(lang)}>
            <div className="wd-level">{w.signal === 'lost' && <span className="chip nosignal">{tr(lang, 'noSignal')}</span>}
              <span className="muted small">{tr(lang, 'lastReading')} {hhmm(w.last)}{w.battery != null ? ` · 🔋 ${w.battery} %` : ''}</span></div>
            {w.plan?.instruction && w.signal !== 'off' ? <InstructionCard w={w} lang={lang} /> : <p className="wd-action">{say(w)}</p>}
            <p className="muted small">{(w.reasonKeys ?? []).map((k) => tr(lang, `r.${k}`, w.params ?? {})).join('; ')}</p>
            {Math.max(w.level, w.peakLevel) > 0 && <div className="events"><span className="muted small">{tr(lang, 'whatHappened')}:</span>
              {['done', 'fine', 'symptoms', 'firstaid'].map((k) => <button key={k} className="small" onClick={() => ev(k)}>{tr(lang, `ev.${k}`)}</button>)}
              {done && <span className="ok small">{done}</span>}</div>}
          </div>}
        </section>

      </div>

      {w && <section className="b-card"><BreakTimeline aid={aid} w={w} /></section>}
      <section className="b-card"><WristbandLog aid={aid} wid={member.id} lang={lang} onRows={setLogRows} /></section>

      {!health && <>
        <section className="b-card"><div className="wp-charthead"><h2>{t('Heart rate')}</h2></div><LockedChart height={240} note={t('Heart rate is health data.')} /></section>
        <section className="b-card"><div className="wp-charthead"><h2>{t('Estimated core temperature')}</h2></div><LockedChart height={240} note={t('Core temperature is health data.')} /></section>
      </>}
      {health && chart.length > 1 && <>
        <section className="b-card">
          <div className="wp-charthead"><h2>{t('Heart rate')}</h2>
            <div className="seg small" role="tablist"><button className="on">{t('Day')}</button>{['Week', 'Month', 'Year'].map((k) => <button key={k} disabled title={t('Readings are deleted after 24 h (data minimisation)')}>{t(k)}</button>)}</div>
            <p className="legend"><span><i style={{ background: '#d7301f' }} />{t('Danger')} ≥ {bands.danger}</span><span><i style={{ background: '#e879f9' }} />{t('Caution')} {bands.caution}–{bands.danger - 1}</span><span><i style={{ background: '#86c97a' }} />{t('Normal')} &lt; {bands.caution} bpm</span><span className="muted">({bands.from})</span></p>
          </div>
          <Banded name={t('Heart rate')} rows={chart} k="hr" unit="bpm" domain={[40, Math.max(200, bands.danger + 20)]} bands={[[40, bands.caution, '#86c97a'], [bands.caution, bands.danger, '#e879f9'], [bands.danger, Math.max(200, bands.danger + 20), '#d7301f']]} />
        </section>
        <section className="b-card">
          <div className="wp-charthead"><h2>{t('Estimated core temperature')}</h2>
            <p className="legend"><span><i style={{ background: '#d7301f' }} />{t('Danger')} ≥ 38.5</span><span><i style={{ background: '#f2d33a' }} />{t('Caution')} 38.0–38.5</span><span><i style={{ background: '#86c97a' }} />{t('Normal')} &lt; 38.0 °C</span></p>
          </div>
          <Banded name={t('Est. core')} rows={chart} k="core" unit="°C" domain={[36, 40]} bands={[[36, 38, '#86c97a'], [38, 38.5, '#f2d33a'], [38.5, 40, '#d7301f']]} />
        </section>
      </>}

      <section className="b-card">
        <h2>{t('Level through the day')}</h2>
        {series.length ? <div className="lvl-strip" dir="ltr">{series.map((p, i) => <i key={i} title={`${p.time}: ${tr(lang, `level.${p.level}`)}`} style={{ background: LEVEL_COLOR[p.level], flex: `${Math.max(1, (series[i + 1]?.x ?? p.x + 1) - p.x)} 1 0` }} />)}</div> : <p className="muted">{t('No readings today.')}</p>}
        {series.length > 0 && <div className="lvl-axis" dir="ltr"><span>{series[0].time}</span><span>{series[series.length - 1].time}</span></div>}
      </section>
    </div>
  )
}

/** A line over coloured bands (Normal / Caution / Danger), one scale. */
function Banded({ name, rows, k, unit, domain, bands }: { name: string; rows: object[]; k: string; unit: string; domain: [number, number]; bands: [number, number, string][] }) {
  return (
    <ResponsiveContainer width="100%" height={240}>
      <LineChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
        {bands.map(([y1, y2, c]) => <ReferenceArea key={y1} y1={y1} y2={y2} fill={c} fillOpacity={0.18} stroke="none" ifOverflow="hidden" />)}
        <XAxis dataKey="x" type="number" domain={['dataMin', 'dataMax']} tickFormatter={clock} tick={{ fontSize: 11 }} minTickGap={36} stroke="var(--muted)" />
        <YAxis domain={domain} allowDataOverflow tick={{ fontSize: 11 }} stroke="var(--muted)" width={40} />
        <Tooltip labelFormatter={(x) => clock(Number(x))} formatter={(v) => [`${v} ${unit}`, name]} contentStyle={TIP} />
        <Line dataKey={k} stroke="var(--text)" strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  )
}

/** Supervisors see the medical fields, empty and locked: a click says who fills them in (the values never reach them). */
function MedicalLocked() {
  const { t } = useT()
  const [said, setSaid] = useState(false)
  const stop = (e: React.SyntheticEvent) => { e.preventDefault(); setSaid(true) }
  const lock = { readOnly: true, 'aria-disabled': true, tabIndex: 0, onMouseDown: stop, onKeyDown: stop, onClick: stop, className: 'cursor-not-allowed opacity-60' }
  return (
    <section className="rp-medical">
      <h3>{t('Medical details')} <span className="muted small">{t('medical staff only; supervisors never see them')}</span></h3>
      <div className="rp-fields">
        <label>{t('Blood type')}<select {...lock} value=""><option value="">–</option></select></label>
        <label>{t('Blood pressure')}<span className="unit"><input {...lock} value="" placeholder="120/80" /><span>mmHg</span></span></label>
        <label>{t('Resting heart rate')}<span className="unit"><input {...lock} value="" /><span>bpm</span></span></label>
      </div>
      {said && <p className="notice small" role="alert">{t('Only medical staff can enter or see this. Sign in with a medical account to fill it in.')}</p>}
    </section>
  )
}

type Form = Record<Exclude<keyof CrewMember, 'workload' | 'exposure' | 'acclim'>, string>  // workload comes from Agent 1, not the form
const blank = (): Form => ({ id: '', name: '', trade: '', crew: '', device: '', deviceType: DEVICE_TYPES[0], lang: '', sex: '', birthYear: '', heightCm: '', weightKg: '',
  intensity: '', clothing: '', hrRest: '', bloodType: '', bloodPressure: '', hrLow: '', hrHigh: '', tempLow: '', tempHigh: '', notes: '', startDate: '', heatExperienced: '', heatHoldBack: '', hrUnreliable: '', returnDate: '', photo: '', consent: '', consentAt: '' })
const NUM: (keyof Form)[] = ['birthYear', 'heightCm', 'weightKg', 'hrRest', 'hrLow', 'hrHigh', 'tempLow', 'tempHigh']

/** Worker registration: photo, personal information, device, notes and personal alert limits (with consent), and the
 * list of registered workers. */
export function RegisterPage({ aid, editId, canManage, canHealth, onBack, onChange, embedded, prefill }: {
  prefill?: { id: string; device: string }   // registering a wristband that already sends readings
  aid: string; editId?: string; canManage: boolean; canHealth: boolean; onBack: () => void; onChange: () => void
  embedded?: boolean   // inside Worker Records: the list is its own tab
}) {
  const { t } = useT()
  const [crew, setCrew] = useState<CrewMember[] | null>(null)
  const [f, setF] = useState<Form>(blank())
  const [photo, setPhoto] = useState<File | null>(null)
  const [raw, setRaw] = useState<{ url: string; file: Blob } | null>(null)   // the photo being framed (crop, zoom, move)
  const [orig, setOrig] = useState<Blob | null>(null)                          // the full photo, to frame it again
  const frameIt = (b: Blob) => setRaw((r) => { if (r) URL.revokeObjectURL(r.url); return { url: URL.createObjectURL(b), file: b } })
  const [consent, setConsent] = useState(false)
  const [msg, setMsg] = useState('')
  const [err, setErr] = useState('')
  const [v, setV] = useState(0)
  const [form, setForm] = useState(0)  // a new form (another worker, or saved): the photo picker starts empty
  const [editing, setEditing] = useState('')   // the registered worker this form changes ('' = a new worker)
  const edit = useCallback((c: CrewMember) => {
    setEditing(c.id)
    setF({ ...blank(), ...Object.fromEntries(Object.entries(c).map(([k, x]) => [k, x == null ? '' : String(x)])) } as Form)
    setPhoto(null); setOrig(null); setRaw(null); setConsent(!!c.consentAt); setMsg(''); setErr(''); setForm((n) => n + 1)
    document.querySelector('.board')?.scrollTo({ top: 0, behavior: 'smooth' })
  }, [])
  useEffect(() => {
    api.crew(aid).then((c) => { setCrew(c); const e = c.find((x) => x.id === editId); if (e) edit(e); else if (prefill) setF((x) => ({ ...x, id: prefill.id, device: prefill.device })) }, () => setCrew([]))
  }, [aid, editId, edit, prefill])
  const preview = useMemo(() => (photo ? URL.createObjectURL(photo) : null), [photo])
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])
  const existing = editing ? crew?.find((c) => c.id === editing) : undefined
  // a worker code and a wristband ID name one worker only: checked as they are typed (capitals and spaces ignored)
  const norm = (x?: string | null) => (x ?? '').trim().toLowerCase()
  const others = (crew ?? []).filter((c) => c.id !== editing)
  const codeTaken = norm(f.id) ? others.find((c) => norm(c.id) === norm(f.id) || norm(c.device) === norm(f.id)) : undefined
  const devTaken = norm(f.device) ? others.find((c) => norm(c.device) === norm(f.device) || norm(c.id) === norm(f.device)) : undefined
  const set = (k: keyof CrewMember) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement>) => setF({ ...f, [k]: e.target.value })
  const save = async () => {
    setErr(''); setMsg('')
    const body = Object.fromEntries(Object.entries(f).filter(([k]) => !['photo', 'consentAt'].includes(k))
      .map(([k, x]) => [k, x === '' ? null : NUM.includes(k as keyof Form) ? Number(x) : ['heatExperienced', 'heatHoldBack', 'hrUnreliable'].includes(k) ? x === 'true' : x])) as unknown as CrewMember
    try {
      let c = await api.putCrew(aid, { ...body, consent: true }, !editing)
      if (photo) { await api.putCrewPhoto(aid, f.id, photo); c = await api.crew(aid); setV(Date.now()) }
      setCrew(c); setF(blank()); setEditing(''); setPhoto(null); setOrig(null); setConsent(false); setForm((n) => n + 1); setMsg(t('Saved: {n}', { n: f.name })); onChange()
    } catch (e) { setErr((e as Error).message) }
  }
  const num = (k: keyof Form, label: string, unit: string, min: number, max: number, step = 1) => (
    <label>{label}<span className="unit"><input type="number" min={min} max={max} step={step} value={f[k]} onChange={set(k)} /><span>{unit}</span></span></label>
  )
  if (!crew) return <p className="muted">{t('Loading…')}</p>
  return (
    <div className="rp">
      {!embedded && (
        <div className="board-bar">
          <button onClick={onBack}>{t('← Crew')}</button>
        </div>
      )}
      {!canManage && <p className="notice">{t('Medical staff: choose a registered worker below to set their medical details. Supervisors register workers.')}</p>}
      <div className="rp-grid">
        <fieldset className="rp-left plain" disabled={!canManage}>
          <section className="b-card rp-photo">
            <h2>{t('Photo')}</h2>
            {raw ? <PhotoCrop src={raw.url} onCancel={() => { URL.revokeObjectURL(raw.url); setRaw(null) }}
                onDone={(file) => { URL.revokeObjectURL(raw.url); setOrig(raw.file); setRaw(null); setPhoto(file) }} />
              : preview ? <span className="avatar huge has-photo"><img src={preview} alt="" /></span>
              : existing ? <Avatar aid={aid} m={existing} level={null} cls="huge" v={v} /> : <span className="avatar huge rp-empty" aria-hidden>👤</span>}
            {!raw && <>
              <label className="filepick"><span className="sr-only">{t('Choose photo')}</span><FileInput key={form} accept="image/jpeg,image/png" onChange={(e) => { const x = e.target.files?.[0]; if (x) frameIt(x) }} /></label>
              {photo && orig && <button type="button" className="small" onClick={() => frameIt(orig)}>{t('Adjust photo')}</button>}
              {!photo && existing?.photo && <button type="button" className="small" onClick={async () => {
                try { frameIt(await (await fetch(api.crewPhotoUrl(aid, existing.id, v), { credentials: 'include' })).blob()) } catch (e) { setErr((e as Error).message) }
              }}>{t('Adjust photo')}</button>}
            </>}
            {existing?.photo && !photo && <ConfirmButton className="link small" label={t('Remove photo')} ask={t('Delete this photo?')} onYes={async () => { await api.deleteCrewPhoto(aid, existing.id); setCrew(await api.crew(aid)); onChange() }} />}
          </section>
          <section className="b-card rp-device">
            <h2>{t('Device')}</h2>
            <img className="mx-auto block h-44 w-auto" src={WRISTBAND_IMG} alt={t('SOLGUARD wristband')} />
            <p className="m-0 text-center text-meta"><b>{t('SOLGUARD wristband')}</b><br /><span className="muted">{t('heart rate, skin temperature, motion')}</span></p>
            <label>{t('Wristband ID')}<input value={f.device} onChange={set('device')} placeholder={t('e.g. SG-1001')} aria-invalid={!!devTaken} className={devTaken ? '!border-bad' : ''} />
              {devTaken && <span className="text-cap text-bad" role="alert">{t('Already used by {n} ({c}): each wristband belongs to one worker.', { n: devTaken.name, c: devTaken.id })}</span>}</label>
            <label>{t('Device language')}<select value={f.lang} onChange={set('lang')}><option value="">{t('Sent by the device')}</option>{WORKER_LANGS.map((l) => <option key={l.id} value={l.id}>{l.name}</option>)}</select></label>
            {existing && <WristbandConnect aid={aid} wid={existing.id} device={f.device} canManage={canManage} />}
            <p className="muted small">{t('The ID the readings carry, if they name the device rather than the worker. The worker gets alerts in the language the device sends; set one here only if the device does not send it.')}</p>
          </section>
        </fieldset>
        <section className="b-card rp-form">
          <fieldset className="plain" disabled={!canManage}>
          <h2 className="flex flex-wrap items-center gap-2">{existing ? t('Edit: {n}', { n: existing.name }) : t('Personal information')} <span className="muted small">{t('* required')}</span>
            <span className="flex-1" />
            {canManage && <button type="button" className="small" onClick={() => edit({ id: '', name: '' })}>{t('New worker')}</button>}</h2>
          <div className="rp-fields">
            <label>{t('Worker code')} *<input value={f.id} onChange={set('id')} placeholder={t('as in the readings, e.g. W01')} readOnly={!!editing}
                aria-invalid={!!codeTaken} className={codeTaken ? '!border-bad' : editing ? 'opacity-70' : ''} title={editing ? t('The code of a registered worker cannot change.') : undefined} />
              {codeTaken && <span className="text-cap text-bad" role="alert">{t('Already used by {n}: choose another code.', { n: codeTaken.name })}</span>}</label>
            <label>{t('Name')} *<input value={f.name} onChange={set('name')} /></label>
            <label>{t('Gender')}<select value={f.sex} onChange={set('sex')}><option value="">–</option>{Object.entries(SEX).map(([k, x]) => <option key={k} value={k}>{t(x)}</option>)}</select></label>
            {num('birthYear', t('Year of birth'), '', 1940, 2012)}
            {num('heightCm', t('Height'), 'cm', 120, 230)}
            {num('weightKg', t('Weight'), 'kg', 30, 250)}
            <label>{t('Occupation / job type')}<input value={f.trade} onChange={set('trade')} placeholder={t('e.g. Steel fixer')} /></label>
            <label>{t('Work intensity')}<select value={f.intensity} onChange={set('intensity')}><option value="">–</option>{Object.entries(INTENSITY).map(([k, x]) => <option key={k} value={k}>{t(x)}</option>)}</select></label>
            <label>{t('Clothing')}<select value={f.clothing} onChange={set('clothing')}><option value="">–</option>{Object.entries(CLOTHING).map(([k, x]) => <option key={k} value={k}>{t(x)}</option>)}</select></label>
            <label>{t('Crew')}<input value={f.crew} onChange={set('crew')} /></label>
          </div>
          <h3>{t('Heat adaptation')} <span className="muted small">{t('new workers and returns get a gradual build-up (NIOSH)')}</span></h3>
          <div className="rp-fields">
            <label>{t('First day on this site')}<input type="date" value={f.startDate} onChange={set('startDate')} /></label>
            <label>{t('Back from an absence on')}<input type="date" value={f.returnDate} onChange={set('returnDate')} /></label>
            <label>{t('Worked in similar heat in the last weeks')}<select value={f.heatExperienced} onChange={set('heatExperienced')}><option value="">–</option><option value="true">{t('Yes')}</option><option value="false">{t('No')}</option></select></label>
            <label>{t('Treat as not used to the heat (stricter limit)')}<select value={f.heatHoldBack} onChange={set('heatHoldBack')}><option value="">{t('No')}</option><option value="true">{t('Yes')}</option></select></label>
          </div>
          <label className="rp-notes">{t('Special notes / additional information')}<textarea value={f.notes} onChange={set('notes')} maxLength={300} rows={3} placeholder={t('e.g. new on site this week (not yet used to the heat)')} /></label>
          <p className="muted small">{t('No health information in the notes: medical details go in the medical part, seen by medical staff only.')}</p>
          {!canHealth && <MedicalLocked />}
          </fieldset>
          {canHealth && <section className="rp-medical">
          <h3>{t('Medical details')} <span className="muted small">{t('medical staff only; supervisors never see them')}</span></h3>
          <div className="rp-fields">
            <label>{t('Blood type')}<select value={f.bloodType} onChange={set('bloodType')}><option value="">–</option>{BLOOD_TYPES.map((b) => <option key={b} value={b}>{b}</option>)}</select></label>
            <label>{t('Blood pressure')}<span className="unit"><input value={f.bloodPressure} onChange={set('bloodPressure')} placeholder="120/80" pattern="\d{2,3}/\d{2,3}" /><span>mmHg</span></span></label>
            {num('hrRest', t('Resting heart rate'), 'bpm', 35, 110)}
          </div>
          <h3>{t('Personal alert limits')} <span className="muted small">{t('optional')}</span></h3>
          <div className="rp-limits">
            <span>{t('Heart rate')}</span>{num('hrLow', t('below'), 'bpm', 30, 120)}{num('hrHigh', t('above'), 'bpm', 80, 220)}
            <span>{t('Skin temperature')}</span>{num('tempLow', t('below'), '°C', 25, 40, 0.1)}{num('tempHigh', t('above'), '°C', 30, 42, 0.1)}
          </div>
          <p className="muted small">{t('A reading outside these limits makes the worker at least Slow down. The resting heart rate replaces the estimate in the heat-strain index.')}</p>
          <label className="check"><input type="checkbox" checked={f.hrUnreliable === 'true'} onChange={(e) => setF({ ...f, hrUnreliable: e.target.checked ? 'true' : '' })} /> {t('Heart rate not reliable for this worker (e.g. a medicine that changes it)')}</label>
          {f.hrUnreliable === 'true' && <p className="muted small">{t("No heart-rate alerts for this worker: the site's heat rules (work/rest, water, bans) protect them. Supervisors see the instructions only, never why.")}</p>}
          </section>}
          <label className="check"><input type="checkbox" disabled={!canManage} checked={consent} onChange={(e) => setConsent(e.target.checked)} /> {t('The worker agreed to be registered and to wear the device for heat safety. This information is used only to protect them, never for discipline or other employment decisions.')}</label>
          <div className="row">
            <button className="primary" disabled={!f.id.trim() || !f.name.trim() || !consent || (!canManage && !existing) || !!codeTaken || !!devTaken} onClick={save}>{existing ? t('Save changes') : t('Register worker')}</button>
            {msg && <span className="ok small">{msg}</span>}
          </div>
          {err && <p className="error">{err}</p>}
        </section>
      </div>

      {!embedded && <section className="b-card">
        <div className="wp-charthead"><h2>{t('Registered workers')} <span className="muted small">{crew.length}</span></h2>
          {canManage && <label className="filepick">{t('Import CSV')}<FileInput accept=".csv,text/csv" disabled={!consent} onChange={async (e) => {
            const file = e.target.files?.[0]
            if (file) try { setCrew(await api.importCrew(aid, file)); setMsg(t('Register imported')); onChange() } catch (x) { setErr((x as Error).message) }
            e.target.value = ''
          }} /></label>}{canManage && !consent && <span className="muted small">{t('Tick the consent box in the form above to import.')}</span>}</div>
        {crew.length ? (
          <div className="b-scroll tall"><table className="tbl reg"><thead><tr><th /><th>{t('Worker')}</th><th>{t('Trade · crew')}</th><th>{t('Device')}</th><th>{t('Intensity')}</th><th /></tr></thead>
            <tbody>{crew.map((c) => (
              <tr key={c.id} className={c.id === f.id ? 'on' : ''}><td><Avatar aid={aid} m={c} level={null} cls="sm" v={v} /></td><td><b>{c.name}</b><br /><span className="muted">{c.id}</span></td>
                <td>{[c.trade, c.crew && t('Crew {c}', { c: c.crew })].filter(Boolean).join(' · ')}</td><td className="nowrap">{c.device}</td><td>{c.intensity ? t(INTENSITY[c.intensity]) : ''}</td>
                <td className="nowrap"><button className="link small" onClick={() => edit(c)}>{t('Edit')}</button>{' '}
                  {canManage && <ConfirmButton className="link small" label={t('Remove')} ask={t('Remove {n}?', { n: c.name })} onYes={async () => { setCrew(await api.deleteCrew(aid, c.id)); if (f.id === c.id) edit({ id: '', name: '' }); onChange() }} />}</td></tr>
            ))}</tbody></table></div>
        ) : <p className="muted">{t('No one registered yet.')}</p>}
        <p className="muted small">{t('CSV columns: {c}. Importing replaces the register (tick the consent box first). Supervisors see name, trade, crew, device, intensity and photo; the rest only health & safety staff.', { c: 'id, name, trade, crew, device, deviceType, lang, sex, birthYear, heightCm, weightKg, intensity, clothing, hrRest, hrLow, hrHigh, tempLow, tempHigh, notes, startDate, returnDate, heatExperienced, heatHoldBack, hrUnreliable' })}</p>
      </section>}
    </div>
  )
}


/** The wristband log, like a spreadsheet: every reading of today, newest first, and the final level of all agents and
 * the risk engine at that minute. Body values (heart rate, temperatures, symptom) for medical staff only: the engine
 * leaves them out for anyone else and their columns are shown blurred. Download (medical staff only): a CSV file. */
function WristbandLog({ aid, wid, lang, onRows }: { aid: string; wid: string; lang: Lang; onRows?: (r: Record<string, string | number | null>[]) => void }) {
  const { t } = useT()
  const [d, setD] = useState<{ health: boolean; rows: Record<string, string | number | null>[]; total: number } | null>(null)
  useEffect(() => {
    let on = true
    const load = () => api.workerLog(aid, wid).then((x) => { if (on) { setD(x); onRows?.(x.rows) } }, () => { if (on) setD({ health: false, rows: [], total: 0 }) })
    load()
    const id = window.setInterval(load, 30000)
    return () => { on = false; window.clearInterval(id) }
  }, [aid, wid])
  const num = (v: unknown, k = 1) => (v == null || v === '' ? '–' : typeof v === 'number' ? (Number.isInteger(v) ? String(v) : v.toFixed(k)) : String(v))
  const cols: [string, string, (r: Record<string, string | number | null>) => React.ReactNode, boolean][] = [
    ['time', t('Time'), (r) => String(r.time ?? '').slice(11, 19), false],
    ['hr', t('Heart rate (bpm)'), (r) => num(r.hr, 0), true],
    ['temp', t('Skin temperature (°C)'), (r) => num(r.temp, 1), true],
    ['core', t('Est. core (°C)'), (r) => num(r.core, 1), true],
    ['steps', t('Steps'), (r) => num(r.steps, 0), false],
    ['motion', t('Motion (counts/min)'), (r) => num(r.motion, 0), false],
    ['battery', t('Battery (%)'), (r) => num(r.battery, 0), false],
    ['lat', t('Latitude'), (r) => num(r.lat, 6), false],
    ['lon', t('Longitude'), (r) => num(r.lon, 6), false],
    ['hrq', t('Signal quality'), (r) => num(r.hrq, 2), false],
    ['symptom', t('Symptom button'), (r) => (r.symptom ? String(r.symptom) : '–'), true],
    ['level', t('Final decision'), (r) => (r.level == null ? '–' : <LevelChip l={Number(r.level)} label={tr(lang, `level.${r.level}`)} />), false],
  ]
  return (
    <>
      <div className="wp-charthead"><h2>{t('Wristband log')} <span className="muted small">{t('today')}{d ? `, ${t('{n} readings', { n: d.total })}` : ''}</span></h2>
        {d && d.rows.length > 0 && (d.health ? <a className="small" href={api.workerLogCsvUrl(aid, wid)} download>{t('Download (CSV for Excel)')}</a>
          : <span className="muted small">{t('Download: medical staff only')}</span>)}</div>
      {d && !d.health && d.rows.length > 0 && <div className="mb-2 flex flex-wrap items-center gap-3 rounded-lg border border-solid border-line p-2.5">
        <span className="flex-1 text-cap text-mute">{t('Heart rate, temperatures and symptoms are blurred: medical staff only.')}</span><MedicalSignIn /></div>}
      {!d ? <p className="muted">{t('Loading…')}</p> : !d.rows.length ? <p className="muted">{t('No readings today.')}</p> : (
        <div className="b-scroll tall"><table className="tbl log whitespace-nowrap">
          <thead><tr>{cols.map(([k, label]) => <th key={k}>{label}</th>)}</tr></thead>
          <tbody>{d.rows.map((r, i) => <tr key={i}>{cols.map(([k, , cell, med]) => <td key={k} dir={k === 'level' ? undefined : 'ltr'}>{med && !d.health ? <BlurCell w={k === 'symptom' ? 1 : 3} /> : cell(r)}</td>)}</tr>)}</tbody>
        </table></div>
      )}
      <p className="muted small">{t('Final decision: the level from all the agents and the risk engine at that minute.')}</p>
    </>
  )
}
