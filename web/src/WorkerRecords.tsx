import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { EllipsisVertical, FlaskConical, Heart, MapPin, Pencil, Search, Thermometer, UserPlus, Users } from 'lucide-react'
import { useAccount } from './account'
import { api, type Analysis, type CrewMember, type WorkerRow } from './api'
import { t as tr, type Lang } from './i18n'
import { LEVEL_COLOR } from './colors'
import { useCrew } from './hooks'
import { useT } from './lang'
import { instructionShort, instructionText, BreakStatus } from './Assessment'
import { Avatar, LevelChip, RegisterPage, WorkerPage, WRISTBAND_IMG, hhmm } from './WorkerPages'
import { WorkerMap } from './WorkerBoard'
import { ConfirmButton } from './ui'
import { scheduleText } from './BreakTimeline'

/** Worker Records: two pages, "Worker registration" (the personal-information form) and "Workers list" (a card per
 * registered worker, as in the reference design, with a location map). A card opens the worker's page: wristband
 * log and the heart-rate chart with Normal / Caution / Danger bands. Health values (heart rate, temperature, blood
 * type, blood pressure) are shown to medical staff only; supervisors see the worker's instruction instead. */
export function WorkerRecords({ a }: { a: Analysis }) {
  const { t, lang } = useT()
  const { can } = useAccount()
  const medical = can('health', a.id), manage = can('manage', a.id)
  const { data, reload } = useCrew(a.id, medical)
  const [crew, setCrew] = useState<CrewMember[] | null>(null)
  const [tab, setTab] = useState<'list' | 'register'>('list')
  const [view, setView] = useState<'cards' | 'map'>('cards')
  const [q, setQ] = useState('')
  const [open, setOpen] = useState<string | null>(null)       // the worker whose page is shown
  const [editId, setEditId] = useState<string | undefined>(undefined)
  const [prefill, setPrefill] = useState<{ id: string; device: string } | undefined>(undefined)
  const loadCrew = useCallback(() => api.crew(a.id).then(setCrew, () => setCrew([])), [a.id])
  useEffect(() => { loadCrew() }, [loadCrew])
  const [sims, setSims] = useState<Record<string, { scenario: string }>>({})   // simulated wristbands (testing)
  const loadSims = useCallback(() => api.wristsim(a.id).then((s) => setSims(s.workers), () => setSims({})), [a.id])
  const simCount = Object.keys(sims).length
  useEffect(() => {
    loadSims()
    const id = window.setInterval(() => { loadSims(); if (simCount) reload() }, 10000)
    return () => window.clearInterval(id)
  }, [loadSims, reload, simCount])
  useEffect(() => { setOpen(null); setTab('list'); setEditId(undefined) }, [a.id])

  const rows = useMemo(() => data?.workers ?? [], [data])
  const rowOf = useMemo(() => new Map(rows.map((w) => [w.id, w])), [rows])
  // registered workers first (the register is the list), then readings from wristbands nobody registered
  const people = useMemo(() => {
    const reg = (crew ?? []).map((m) => ({ m, w: rowOf.get(m.id) }))
    const extra = rows.filter((w) => !crew?.some((m) => m.id === w.id)).map((w) => ({ m: { id: w.id, name: w.name ?? w.id, device: w.device, trade: w.trade } as CrewMember, w }))
    const s = q.trim().toLowerCase()
    return [...reg, ...extra].filter(({ m }) => !s || [m.name, m.id, m.trade, m.device, m.crew].some((x) => x?.toLowerCase().includes(s)))
  }, [crew, rows, rowOf, q])
  const say = useCallback((w: WorkerRow, l: Lang = lang) => instructionText(w, l) ?? (w.plan?.supervisor[0] ? tr(l, `pl.${w.plan.supervisor[0].key}`, w.plan.supervisor[0].params)
    : w.actionKey ? tr(l, w.actionKey, w.params ?? {}) : w.action), [lang])
  const pinLabel = useCallback((w: WorkerRow) => ({ level: instructionShort(w, lang) ?? tr(lang, `level.${w.level}`), action: say(w),
    note: `${tr(lang, 'lastReading')} ${hhmm(w.last)}${w.signal === 'lost' ? ` · ${tr(lang, 'noSignal')}` : ''}` }), [lang, say])
  const changed = () => { loadCrew(); reload() }

  const person = open ? people.find((p) => p.m.id === open) ?? (crew ?? []).map((m) => ({ m, w: rowOf.get(m.id) })).find((p) => p.m.id === open) : null
  if (person) return (
    <div className="board sg-enter" key={`worker-${person.m.id}`}>
      <WorkerPage aid={a.id} w={person.w} member={person.m} lang={lang} health={medical} say={say} onBack={() => setOpen(null)} backLabel={`← ${t('Workers list')}`}
        onEdit={manage || medical ? () => { setEditId(person.m.id); setTab('register'); setOpen(null) } : undefined}
        onEvent={async (kind, minutes) => { await api.addEvent(a.id, { worker: person.m.id, kind, minutes }); reload() }}
        tools={sims[person.m.id] ? <span className="chip" style={{ background: '#38bdf8', color: '#0b1220' }}>{t('Simulated wristband')}</span> : undefined} />
    </div>
  )

  return (
    <div className="board sg-enter">
      <div className="flex flex-wrap items-center gap-2">
        <nav className="seg !m-0" role="tablist" aria-label={t('Worker Records')}>
          <button role="tab" aria-selected={tab === 'register'} className={tab === 'register' ? 'on' : ''} onClick={() => setTab('register')}><UserPlus size={14} className="me-1 inline align-[-2px]" />{t('Worker registration')}</button>
          <button role="tab" aria-selected={tab === 'list'} className={tab === 'list' ? 'on' : ''} onClick={() => { setTab('list'); setEditId(undefined); setPrefill(undefined) }}><Users size={14} className="me-1 inline align-[-2px]" />{t('Workers list')} <span className="muted">{crew?.length ?? ''}</span></button>
        </nav>
      </div>

      {tab === 'register' && <RegisterPage key={editId ?? prefill?.id ?? 'new'} aid={a.id} editId={editId} prefill={prefill} canManage={manage} canHealth={medical} embedded onBack={() => setTab('list')} onChange={changed} />}

      {tab === 'list' && <>
        <div className="flex flex-wrap items-center gap-2">
          <div className="seg !m-0" role="tablist" aria-label={t('View')}>
            <button role="tab" aria-selected={view === 'cards'} className={view === 'cards' ? 'on' : ''} onClick={() => setView('cards')}>{t('Data list')}</button>
            <button role="tab" aria-selected={view === 'map'} className={view === 'map' ? 'on' : ''} onClick={() => setView('map')}><MapPin size={13} className="me-1 inline align-[-2px]" />{t('Location map')}</button>
          </div>
          <label className="flex min-w-[220px] flex-1 items-center gap-1.5 rounded-lg border border-solid border-line bg-card px-2.5">
            <Search size={15} className="text-mute" />
            <input className="min-w-0 flex-1 !border-0 !bg-transparent !shadow-none" value={q} onChange={(e) => setQ(e.target.value)} placeholder={t('Search by name, job, wristband')} aria-label={t('Search')} />
          </label>
          {manage && simCount > 0 && <span className="flex items-center gap-1.5 text-meta">
            <FlaskConical size={14} className="text-sky" />{t('{n} simulated', { n: simCount })}
            <button className="small" onClick={async () => { await api.wristsimStop(a.id, false); loadSims() }}>{t('Stop all simulations')}</button>
            <ConfirmButton className="small" label={t('Stop and delete simulated readings')} ask={t('Delete all simulated readings? Real wristband readings stay.')}
              onYes={async () => { await api.wristsimStop(a.id, true); loadSims(); reload() }} /></span>}
        </div>

        {crew === null ? <p className="muted">{t('Loading…')}</p>
          : view === 'map' ? (
            <section className="b-card b-mapcard">
              <WorkerMap a={a} rows={rows} sel={null} onPick={(id) => setOpen(id)} label={pinLabel} />
              <p className="legend">{[0, 1, 2, 3].map((k) => <span key={k}><i style={{ background: LEVEL_COLOR[k] }} />{tr(lang, `level.${k}`)}</span>)}<span><i className="dashed" />{tr(lang, 'noSignal')}</span></p>
              {!rows.some((w) => w.position) && <p className="muted small">{t('No positions yet: the map fills in when the wristbands send GPS.')}</p>}
            </section>
          ) : people.length ? (
            <div className="grid grid-cols-3 gap-2.5 max-[1250px]:grid-cols-2 max-[760px]:grid-cols-1">
              {people.map(({ m, w }) => (
                <div key={m.id} className="relative">
                  <WorkerCard aid={a.id} m={m} w={w} medical={medical} lang={lang} simulated={!!sims[m.id]} onOpen={() => setOpen(m.id)} />
                  {manage && (crew.some((c) => c.id === m.id)
                    ? <WorkerMenu name={m.name} onEdit={() => { setPrefill(undefined); setEditId(m.id); setTab('register') }}
                        onDelete={async () => { setCrew(await api.deleteCrew(a.id, m.id)); loadSims(); reload() }} />
                    : <WorkerMenu name={m.name} unregistered onEdit={() => { setEditId(undefined); setPrefill({ id: m.id, device: m.id }); setTab('register') }}
                        onDelete={async () => { await api.deleteReadings(a.id, m.id); reload() }} />)}
                </div>))}
            </div>
          ) : (
            <section className="b-card">
              <p className="muted">{q ? t('No worker matches the search.') : t('No one registered yet.')}</p>
              {!q && manage && <button className="primary" onClick={() => setTab('register')}>{t('Register a worker')}</button>}
            </section>
          )}
      </>}
    </div>
  )
}

/** The ⋮ menu of a worker card: edit, or delete (asked once: it cannot be undone). */
function WorkerMenu({ name, onEdit, onDelete, unregistered }: { name: string; onEdit: () => void; onDelete: () => Promise<void>; unregistered?: boolean }) {
  const { t } = useT()
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const out = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', out); document.addEventListener('keydown', esc)
    return () => { document.removeEventListener('mousedown', out); document.removeEventListener('keydown', esc) }
  }, [open])
  return (
    <div ref={box} className="absolute end-1.5 top-1.5">
      <button className="grid h-6 w-6 place-items-center rounded-full border-0 bg-transparent p-0 text-mute hover:bg-card2 hover:text-ink"
        aria-label={t('More actions for {n}', { n: name })} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}><EllipsisVertical size={15} /></button>
      {open && (
        <div role="menu" className="absolute end-0 top-7 z-20 grid w-max min-w-[180px] gap-1 rounded-lg border border-solid border-line bg-card p-1.5 shadow-card">
          <button role="menuitem" className="small justify-start border-0" onClick={() => { setOpen(false); onEdit() }}><Pencil size={13} className="me-1.5 align-[-2px]" />{unregistered ? t('Register this wristband') : t('Edit registration')}</button>
          <ConfirmButton className="small justify-start border-0 text-bad" label={unregistered ? t('Delete readings') : t('Delete worker')}
            ask={unregistered ? t('Delete all readings of {n}? This cannot be undone.', { n: name }) : t('Delete {n}? The registration, photo and wristband readings are removed; this cannot be undone.', { n: name })}
            yes={t('Delete')} onYes={onDelete} />
        </div>
      )}
    </div>
  )
}

/** One worker in the list: photo, live heart rate and temperature (medical) or the instruction (supervisor), and the
 * registration details, as in the reference design. */
function WorkerCard({ aid, m, w, medical, lang, simulated, onOpen }: { aid: string; m: CrewMember; w?: WorkerRow; medical: boolean; lang: Lang; simulated: boolean; onOpen: () => void }) {
  const { t } = useT()
  const live = w && w.signal !== 'off' ? w : undefined
  const age = m.birthYear ? new Date().getFullYear() - m.birthYear : null
  const hr = medical ? live?.measurements?.hr : undefined
  const temp = medical ? live?.measurements?.coreC : undefined
  return (
    <button className="sg-lift grid h-full w-full grid-cols-[auto_minmax(0,1fr)] items-center gap-3 rounded-xl border border-solid border-line bg-card p-3 pe-8 text-start shadow-card" onClick={onOpen}
      aria-label={t('Open {n}', { n: m.name })}>
      <span className="grid grid-cols-[auto_auto] items-center gap-2">
        <Avatar aid={aid} m={m} level={null} cls="lg" />
        {medical ? (
          <span className="grid gap-1 text-meta tabular-nums">
            <span className="flex items-center gap-1" title={t('Heart rate')}><Heart size={15} className="text-bad" /><b className={hr ? 'text-title text-sky' : 'text-mute'}>{hr ?? '–'}</b></span>
            <span className="flex items-center gap-1" title={t('Estimated core temperature')}><Thermometer size={15} className="text-mute" /><b className={temp ? '' : 'text-mute'}>{temp ? temp.toFixed(1) : '–'}</b></span>
          </span>
        ) : live ? <span className="grid justify-items-start gap-1"><LevelChip l={live.level} label={instructionShort(live, lang) ?? tr(lang, `level.${live.level}`)} /><BreakStatus w={live} short /></span> : null}
      </span>
      <span className="grid min-w-0 gap-0.5 text-meta">
        <b className="flex items-center gap-1.5 truncate text-title">{m.name}{simulated && <span className="rounded-full bg-sky/15 px-1.5 text-cap font-semibold text-sky" title={t('Simulated wristband')}>{t('Simulated')}</span>}</b>
        <span className="text-mute">{t('Age')}: <span className="text-ink">{age ?? '–'}</span></span>
        <span className="truncate text-mute">{t('Job')}: <span className="text-ink">{m.trade || '–'}</span></span>
        {live?.schedule && <span className="truncate font-semibold text-sky">{scheduleText(t, live.schedule)}</span>}
        {medical && <span className="text-mute">{t('Blood type')}: <span className="text-ink">{m.bloodType || '–'}</span></span>}
        <span className="flex items-center gap-1 truncate text-mute"><img src={WRISTBAND_IMG} alt="" className="h-4 w-auto" />{t('Wristband')}: <span className="text-ink">{m.device || m.id}</span>
          {w?.battery != null && <span className="text-cap">· {w.battery} %</span>}</span>
      </span>
    </button>
  )
}
