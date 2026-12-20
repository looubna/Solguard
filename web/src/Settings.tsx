import { useCallback, useEffect, useState, type ReactNode } from 'react'
import { BadgeCheck, Bell, Building2, Camera, CloudSun, Database, Plane, Plus, ShieldCheck, Trash2, Users, Watch } from 'lucide-react'
import { api, flight, settingsApi, type Analysis, type AnalysisItem, type CompanySettings, type Contact, type PrivacyView } from './api'
import { Card, Empty, Info } from './kit'
import { useT } from './lang'
import type { Page } from './Sidebar'
import { UsersPage } from './Users'

type Tab = 'team' | 'company' | 'alerts' | 'devices' | 'privacy' | 'licence'
const TABS: [Tab, string, ReactNode][] = [
  ['team', 'Team and access', <Users key="t" size={14} />], ['company', 'Company and display', <Building2 key="c" size={14} />],
  ['alerts', 'Notifications', <Bell key="a" size={14} />], ['devices', 'Devices and connections', <Watch key="d" size={14} />],
  ['privacy', 'Privacy and data', <ShieldCheck key="p" size={14} />], ['licence', 'Licence', <BadgeCheck key="l" size={14} />],
]
const COUNTRIES = ['', 'Peru', 'United Arab Emirates', 'Qatar', 'Saudi Arabia', 'Kuwait', 'Oman', 'Bahrain', 'Morocco', 'Spain', 'France', 'Other']

/** Settings: what is set once for the whole company (not the daily site work, which lives on its own pages). */
export function SettingsPage({ sites, site, onGo }: { sites: AnalysisItem[]; site: Analysis | null; onGo: (p: Page) => void }) {
  const { t } = useT()
  const [tab, setTab] = useState<Tab>('team')
  const [s, setS] = useState<CompanySettings | null>(null)
  const [err, setErr] = useState('')
  const load = useCallback(() => settingsApi.get().then(setS, (e) => setErr((e as Error).message)), [])
  useEffect(() => { load() }, [load])
  return (
    <div className="board sg-enter">
      <nav className="seg !m-0 flex-wrap" role="tablist" aria-label={t('Settings')}>
        {TABS.map(([k, label, icon]) => (
          <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>
            <span className="me-1 inline-block align-[-2px]">{icon}</span>{t(label)}</button>))}
      </nav>
      {err && <p className="error m-0">{err}</p>}
      {tab === 'team' && <Card title={t('Team and access')} icon={<Users size={18} />}
        extra={<Info>{t('Supervisors add supervisors, medical staff add medical staff. Medical staff sign in with a 6-digit code. The access log shows sign-ins and account changes.')}</Info>}>
        <UsersPage sites={sites} onBack={() => undefined} embedded /></Card>}
      {tab !== 'team' && !s && !err && <Empty>{t('Loading…')}</Empty>}
      {s && tab === 'company' && <CompanyTab s={s} onSaved={setS} />}
      {s && tab === 'alerts' && <AlertsTab s={s} onSaved={setS} />}
      {tab === 'devices' && <DevicesTab site={site} onGo={onGo} />}
      {s && tab === 'privacy' && <PrivacyTab s={s} onSaved={setS} />}
      {s && tab === 'licence' && <LicenceTab s={s} />}
    </div>
  )
}

function useSave(s: CompanySettings, onSaved: (v: CompanySettings) => void) {
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const { t } = useT()
  const save = async (patch: Partial<Pick<CompanySettings, 'company' | 'display' | 'notifications'>>) => {
    setBusy(true); setMsg(null)
    try {
      const v = await settingsApi.save({ company: s.company, display: s.display, notifications: s.notifications, ...patch })
      onSaved(v); setMsg({ ok: true, text: t('Saved') })
    } catch (e) { setMsg({ ok: false, text: (e as Error).message }) } finally { setBusy(false) }
  }
  return { busy, msg, save }
}

const Row = ({ label, info, children }: { label: string; info?: string; children: ReactNode }) => (
  <div className="grid grid-cols-[200px_minmax(0,1fr)] items-center gap-3 border-0 border-b border-solid border-line py-2 last:border-b-0 max-[700px]:grid-cols-1 max-[700px]:gap-1">
    <span className="flex items-center gap-1.5 text-meta font-semibold">{label}{info && <Info>{info}</Info>}</span><div className="min-w-0">{children}</div>
  </div>)

const SaveBar = ({ busy, msg, can, onSave }: { busy: boolean; msg: { ok: boolean; text: string } | null; can: boolean; onSave: () => void }) => {
  const { t } = useT()
  return (
    <div className="mt-2 flex items-center gap-2">
      {can ? <button className="primary" disabled={busy} onClick={onSave}>{t('Save')}</button> : <span className="text-meta text-mute">{t('Only supervisors change these.')}</span>}
      {msg && <span className={msg.ok ? 'text-ok' : 'error'} role="status">{msg.ok ? '✓ ' : ''}{msg.text}</span>}
    </div>)
}

function CompanyTab({ s, onSaved }: { s: CompanySettings; onSaved: (v: CompanySettings) => void }) {
  const { t, setLang } = useT()
  const [c, setC] = useState(s.company)
  const [d, setD] = useState(s.display)
  const { busy, msg, save } = useSave(s, onSaved)
  const ro = !s.canEdit
  return (
    <Card title={t('Company and display')} icon={<Building2 size={18} />}>
      <Row label={t('Company name')} info={t('Shown on reports.')}>
        <input className="w-full max-w-[360px]" value={c.name} maxLength={80} disabled={ro} onChange={(e) => setC({ ...c, name: e.target.value })} /></Row>
      <Row label={t('Country')}>
        <select value={c.country} disabled={ro} onChange={(e) => setC({ ...c, country: e.target.value })}>
          {COUNTRIES.map((x) => <option key={x} value={x}>{x ? t(x) : '–'}</option>)}</select></Row>
      <Row label={t('Default language')} info={t('For new users and the sign-in page. Each person can still change their own language at the bottom of the menu.')}>
        <select value={d.language} disabled={ro} onChange={(e) => setD({ ...d, language: e.target.value as typeof d.language })}>
          <option value="en">English</option><option value="ar">العربية</option><option value="fr">Français</option><option value="es">Español</option></select></Row>
      <Row label={t('Default theme')}>
        <span className="seg !m-0 inline-flex">
          {(['dark', 'light'] as const).map((x) => <button key={x} disabled={ro} className={d.theme === x ? 'on' : ''} onClick={() => setD({ ...d, theme: x })}>{t(x === 'dark' ? 'Dark' : 'Light')}</button>)}</span></Row>
      <SaveBar busy={busy} msg={msg} can={!ro} onSave={async () => {
        await save({ company: c, display: d })
        setLang(d.language)
        window.dispatchEvent(new CustomEvent('solguard:theme', { detail: d.theme }))
      }} />
    </Card>
  )
}

function AlertsTab({ s, onSaved }: { s: CompanySettings; onSaved: (v: CompanySettings) => void }) {
  const { t } = useT()
  const [list, setList] = useState<Contact[]>(s.notifications.contacts)
  const { busy, msg, save } = useSave(s, onSaved)
  const ro = !s.canEdit
  const set = (i: number, p: Partial<Contact>) => setList(list.map((x, j) => (j === i ? { ...x, ...p } : x)))
  return (
    <Card title={t('Notifications')} icon={<Bell size={18} />}
      extra={<Info>{t('Alerts always appear in the dashboard and on the worker\'s wristband. Text messages and emails to these contacts need an SMS and email service, which is not connected yet: until then they are kept as the call list for emergencies.')}</Info>}>
      <p className="m-0 mb-2 flex items-center gap-1.5 text-meta"><i className="h-2 w-2 rounded-full bg-[#22c55e]" />{t('Dashboard and wristband alerts: on')}
        <span className="text-mute">· {t('Text message and email: not connected')}</span></p>
      <table className="tbl w-full">
        <thead><tr><th>{t('Name')}</th><th>{t('Role')}</th><th>{t('Phone')}</th><th>{t('Email')}</th><th>{t('Receives')}</th><th /></tr></thead>
        <tbody>
          {list.map((x, i) => (
            <tr key={i}>
              <td><input className="w-full" value={x.name} maxLength={60} disabled={ro} onChange={(e) => set(i, { name: e.target.value })} /></td>
              <td><input className="w-full" value={x.role} maxLength={40} disabled={ro} placeholder={t('e.g. site manager')} onChange={(e) => set(i, { role: e.target.value })} /></td>
              <td><input className="w-full" type="tel" dir="ltr" value={x.phone} maxLength={30} disabled={ro} onChange={(e) => set(i, { phone: e.target.value })} /></td>
              <td><input className="w-full" type="email" dir="ltr" value={x.email} maxLength={120} disabled={ro} onChange={(e) => set(i, { email: e.target.value })} /></td>
              <td><select value={x.what} disabled={ro} onChange={(e) => set(i, { what: e.target.value as Contact['what'] })}>
                <option value="emergency">{t('Emergencies only')}</option><option value="all">{t('Every stop-work alert')}</option></select></td>
              <td>{!ro && <button className="small" aria-label={t('Remove')} title={t('Remove')} onClick={() => setList(list.filter((_, j) => j !== i))}><Trash2 size={13} /></button>}</td>
            </tr>))}
          {!list.length && <tr><td colSpan={6} className="text-mute">{t('No contact yet.')}</td></tr>}
        </tbody>
      </table>
      {!ro && <button className="small mt-2" onClick={() => setList([...list, { name: '', role: '', phone: '', email: '', what: 'emergency' }])}><Plus size={13} className="me-1 inline align-[-2px]" />{t('Add contact')}</button>}
      <SaveBar busy={busy} msg={msg} can={!ro} onSave={() => {
        if (list.some((x) => !x.name.trim())) return
        save({ notifications: { contacts: list } })
      }} />
      {list.some((x) => !x.name.trim()) && <p className="m-0 text-meta text-bad">{t('Each contact needs a name.')}</p>}
    </Card>
  )
}

type Dev = { icon: ReactNode; name: string; state: 'ok' | 'warn' | 'off'; text: string; page: Page }
function DevicesTab({ site, onGo }: { site: Analysis | null; onGo: (p: Page) => void }) {
  const { t } = useT()
  const [rows, setRows] = useState<Dev[] | null>(null)
  useEffect(() => {
    if (!site) { setRows([]); return }
    let gone = false
    const id = site.id
    Promise.all([api.liveStatus(id).catch(() => null), api.stations(id).catch(() => null), api.workload(id).catch(() => null),
      flight.link().catch(() => null), flight.dji().catch(() => null)]).then(([live, st, wl, link, dji]) => {
      if (gone) return
      const cams = wl?.cameras ?? []
      const stations = st?.stations.filter((x) => x.use) ?? []
      setRows([
        { icon: <Watch size={16} />, name: t('Wristbands'), page: 'records',
          state: live?.active ? (live.simulatedOnly ? 'warn' : 'ok') : 'off',
          text: live?.active ? (live.simulatedOnly ? t('Simulated wristbands only') : t('Live: {n} readings, last {t}', { n: live.live?.readings ?? 0, t: (live.live?.last ?? '').slice(11, 16) })) : t('No site key yet') },
        { icon: <CloudSun size={16} />, name: t('Weather station'), page: 'heat',
          state: stations.length ? 'ok' : 'off', text: stations.length ? stations.map((x) => x.name).join(', ') : t('Forecast only (no station connected)') },
        { icon: <Camera size={16} />, name: t('Site cameras'), page: 'workload',
          state: cams.length ? 'ok' : 'off', text: cams.length ? t('{n} connected', { n: cams.length }) : t('None connected') },
        { icon: <Plane size={16} />, name: t('Drone link'), page: 'site',
          state: link?.connected ? 'ok' : 'off', text: link?.connected ? `${link.kind === 'sitl' ? t('Simulator') : 'MAVLink'}${link.address ? ` · ${link.address}` : ''}` : t('Not connected') },
        { icon: <Plane size={16} />, name: 'DJI Pilot 2', page: 'site',
          state: dji?.messageServer.connected ? 'ok' : dji && !dji.setup.missing.length ? 'warn' : 'off',
          text: dji?.messageServer.connected ? t('{n} devices', { n: dji.devices.length }) : dji?.setup.missing.length ? t('Not set up') : t('Not connected') },
      ])
    })
    return () => { gone = true }
  }, [site, t])
  const C = { ok: '#22c55e', warn: '#f59e0b', off: 'var(--muted)' }
  return (
    <Card title={t('Devices and connections')} icon={<Watch size={18} />} extra={site ? <span className="text-meta text-mute">{site.name}</span> : undefined}>
      {!site ? <Empty>{t('Open a site to see its devices.')}</Empty> : !rows ? <Empty>{t('Loading…')}</Empty> : (
        <div className="grid gap-1.5">
          {rows.map((r) => (
            <div key={r.name} className="flex items-center gap-3 rounded-lg border border-solid border-line px-3 py-2">
              <span className="text-mute">{r.icon}</span><b className="w-[150px] flex-none text-meta">{r.name}</b>
              <i className="h-2 w-2 flex-none rounded-full" style={{ background: C[r.state] }} aria-hidden />
              <span className="min-w-0 flex-1 truncate text-meta">{r.text}</span>
              <button className="small" onClick={() => onGo(r.page)}>{t('Open')}</button>
            </div>))}
        </div>)}
    </Card>
  )
}

function PrivacyTab({ s, onSaved }: { s: CompanySettings; onSaved: (v: CompanySettings) => void }) {
  const { t } = useT()
  const r = s.retention
  const [days, setDays] = useState({ readings: r.readingsDays ?? 90, health: r.healthDays ?? 30 })
  const [p, setP] = useState<PrivacyView | null>(null)
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const [busy, setBusy] = useState(false)
  useEffect(() => { settingsApi.privacy().then(setP, () => setP({ sites: [] })) }, [])
  const apply = async () => {
    setBusy(true); setMsg(null)
    try { onSaved(await settingsApi.retention(days.readings, days.health)); setMsg({ ok: true, text: t('Saved') }) }
    catch (e) { setMsg({ ok: false, text: (e as Error).message }) } finally { setBusy(false) }
  }
  const opts = [7, 14, 30, 60, 90, 180, 365, 730]
  return (
    <div className="grid gap-2.5">
      <Card title={t('How long data is kept')} icon={<Database size={18} />}
        extra={<Info>{t('Checked every day: older wristband readings are deleted, and heart rate and skin temperature are removed sooner. Until a medical staff member sets this, nothing is deleted.')}</Info>}>
        <Row label={t('Wristband readings')}>
          <select value={days.readings} disabled={!s.canRetention} onChange={(e) => setDays({ ...days, readings: +e.target.value })}>
            {opts.filter((x) => x >= 7).map((x) => <option key={x} value={x}>{t('{n} days', { n: x })}</option>)}</select></Row>
        <Row label={t('Health values')} info={t('Heart rate and skin temperature. Never longer than the readings.')}>
          <select value={days.health} disabled={!s.canRetention} onChange={(e) => setDays({ ...days, health: +e.target.value })}>
            {opts.filter((x) => x <= days.readings).map((x) => <option key={x} value={x}>{t('{n} days', { n: x })}</option>)}</select></Row>
        <p className="m-0 mt-1 text-meta text-mute">
          {r.readingsDays ? t('Set by {by} on {at}.', { by: r.by ?? '–', at: (r.at ?? '').slice(0, 10) }) : t('Not set: everything is kept.')}
          {r.removed && ` ${t('Last check {at}: {a} readings and {b} health values deleted.', { at: (r.lastRun ?? '').slice(0, 16).replace('T', ' '), a: r.removed.readings, b: r.removed.healthValues })}`}</p>
        <div className="mt-2 flex items-center gap-2">
          {s.canRetention ? <button className="primary" disabled={busy} onClick={apply}>{t('Save and apply now')}</button>
            : <span className="text-meta text-mute">{t('Decided by medical staff.')}</span>}
          {msg && <span className={msg.ok ? 'text-ok' : 'error'} role="status">{msg.ok ? '✓ ' : ''}{msg.text}</span>}
        </div>
      </Card>
      <Card title={t('Consent and access to health data')} icon={<ShieldCheck size={18} />}
        extra={<Info>{t('Each worker\'s consent is given at registration in Worker Records. Every time someone opens a worker\'s health values it is logged here.')}</Info>}>
        {!p ? <Empty>{t('Loading…')}</Empty> : !p.sites.length ? <Empty>{t('No site yet.')}</Empty> : p.sites.map((x) => (
          <div key={x.site} className="grid gap-2">
            <b className="text-meta">{x.name}</b>
            <table className="tbl w-full"><thead><tr><th>{t('Worker')}</th><th>{t('Consent')}</th><th>{t('Since')}</th></tr></thead>
              <tbody>{x.workers.map((w) => <tr key={w.id}><td>{w.name} <span className="text-mute">· {w.id}</span></td>
                <td>{w.consent ? <span className="text-ok">✓ {t('Given')}</span> : <span className="text-bad">{t('Missing')}</span>}</td><td>{(w.since ?? '').slice(0, 10) || '–'}</td></tr>)}
                {!x.workers.length && <tr><td colSpan={3} className="text-mute">{t('No worker registered.')}</td></tr>}</tbody></table>
            <span className="text-meta font-semibold">{t('Health data opened (latest {n})', { n: x.healthViews.length })}</span>
            <table className="tbl w-full"><thead><tr><th>{t('When')}</th><th>{t('Who')}</th><th>{t('Worker')}</th><th>{t('What')}</th></tr></thead>
              <tbody>{x.healthViews.slice(0, 15).map((v, i) => <tr key={i}><td>{v.at.slice(0, 16).replace('T', ' ')}</td><td>{v.by}</td><td>{v.worker ?? '–'}</td><td>{v.what ?? '–'}</td></tr>)}
                {!x.healthViews.length && <tr><td colSpan={4} className="text-mute">{t('Nobody has opened health data.')}</td></tr>}</tbody></table>
          </div>))}
        <p className="m-0 mt-2 text-meta text-mute">{t('To delete one worker and all their wristband readings: Worker Records › ⋮ › Delete worker.')}</p>
      </Card>
    </div>
  )
}

function LicenceTab({ s }: { s: CompanySettings }) {
  const { t } = useT()
  const l = s.licence
  return (
    <Card title={t('Licence')} icon={<BadgeCheck size={18} />}>
      <Row label={t('Plan')}><span className="text-meta">{l.plan ?? t('Pilot (no licence yet)')}</span></Row>
      <Row label={t('Users')}><b>{l.users}</b></Row>
      <Row label={t('Sites')}><b>{l.sites}</b></Row>
      <Row label={t('Registered workers')}><b>{l.workers}</b></Row>
    </Card>
  )
}
