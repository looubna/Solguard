import { useCallback, useEffect, useState } from 'react'
import { authApi, type AccessRequest, type AnalysisItem, type AuditLine, type NewSecret, type Role, type UserRow } from './api'
import { ROLE_NAME, useAccount } from './account'
import { siteName, useT } from './lang'

const ROLE_HELP: Record<Role, string> = {
  supervisor: 'Foreman, crew lead, site manager or safety officer: instructions, alerts, Done, heat rules, register, cameras. No health values. Adds supervisors.',
  medical: 'Licensed nurse, paramedic or occupational doctor: also health values and medical fields. Signs in with a 6-digit code. Adds medical staff.',
}

/** People and their role on each site. Each role adds its own kind: supervisors add supervisors, medical staff add
 * medical staff (so nobody can give themselves access to health data), and only on the sites where they hold it. */
export function UsersPage({ sites, onBack, embedded }: { sites: AnalysisItem[]; onBack: () => void; embedded?: boolean }) {
  const { t } = useT()
  const { me } = useAccount()
  const [users, setUsers] = useState<UserRow[] | null>(null)
  const [err, setErr] = useState('')
  const [secret, setSecret] = useState<(NewSecret & { who: string }) | null>(null)
  const [log, setLog] = useState<AuditLine[] | null>(null)
  const giveable = me.grants
  const [draft, setDraft] = useState({ email: '', name: '', site: '', role: giveable[0] ?? 'supervisor' as Role })
  const load = useCallback(() => authApi.users().then(setUsers, (e) => setErr((e as Error).message)), [])
  useEffect(() => { load() }, [load])
  const act = async (f: () => Promise<unknown>) => {
    setErr('')
    try { await f(); await load() } catch (e) { setErr((e as Error).message) }
  }
  // a role may be given on a site where I hold that same role ('*': every site)
  const mine = (site: string, role: Role) => giveable.includes(role) && (me.sites['*'] === role || (site !== '*' && me.sites[site] === role))
  const canHandle = (u: UserRow) => Object.entries(u.sites).every(([s, r]) => mine(s, r))
  const add = () => act(async () => {
    const r = await authApi.addUser({ email: draft.email, name: draft.name, sites: { [draft.site]: draft.role } })
    setSecret({ ...r, who: r.email })
    setDraft({ ...draft, email: '', name: '', site: '' })
  })
  const setRole = (u: UserRow, site: string, role: Role | '') => act(async () => {
    const s = { ...u.sites }
    if (role) s[site] = role
    else delete s[site]
    const r = await authApi.updateUser(u.id, { sites: s })
    if (r.totpKey) setSecret({ totpKey: r.totpKey, totpUri: r.totpUri, who: u.email })
  })
  const siteList = sites.filter((s) => !s.forecastOf)
  const addSites = [...(me.sites['*'] === draft.role ? [{ id: '*', label: t('Every site') }] : []),
    ...siteList.filter((s) => mine(s.id, draft.role)).map((s) => ({ id: s.id, label: `${siteName(s.name)}${s.date ? ` · ${s.date}` : ''}` }))]
  return (
    <div className="board users-page">
      {!embedded && <div className="b-head"><button className="link" onClick={onBack}>← {t('Back')}</button><h2>{t('Users')}</h2></div>}
      {err && <p className="error" role="alert">{err}</p>}
      {secret && (
        <section className="b-card notice secret" role="status">
          <b>{t('Give this to {n} in person (shown only now):', { n: secret.who })}</b>
          {secret.tempPassword && <p>{t('Temporary password')}: <code dir="ltr">{secret.tempPassword}</code> <span className="muted small">{t('they choose their own at the first sign-in')}</span></p>}
          {secret.totpKey && <p>{t('Authenticator key')}: <code dir="ltr">{secret.totpKey.match(/.{1,4}/g)?.join(' ')}</code><br />
            <span className="muted small">{t('In an authenticator app (Microsoft or Google Authenticator), add an account with this key, or open the link on their phone:')}</span>{' '}
            <a href={secret.totpUri} dir="ltr">otpauth://…</a></p>}
          <button onClick={() => setSecret(null)}>{t('Done')}</button>
        </section>
      )}
      {giveable.includes('medical') && <Requests sites={siteList.filter((s) => mine(s.id, 'medical'))} allSites={me.sites['*'] === 'medical'}
        onApproved={(r) => { if (r.tempPassword || r.totpKey) setSecret({ ...r, who: r.email }); load() }} />}
      <section className="b-card">
        <h3>{t('Add a person')}</h3>
        <div className="users-add">
          <label>{t('Name')}<input value={draft.name} maxLength={80} onChange={(e) => setDraft({ ...draft, name: e.target.value })} /></label>
          <label>{t('Email')}<input type="email" dir="ltr" value={draft.email} maxLength={120} onChange={(e) => setDraft({ ...draft, email: e.target.value })} /></label>
          {giveable.length > 1 ? <label>{t('Role')}<select value={draft.role} onChange={(e) => setDraft({ ...draft, role: e.target.value as Role, site: '' })}>
            {giveable.map((r) => <option key={r} value={r}>{t(ROLE_NAME[r])}</option>)}</select></label>
            : <span className="muted">{t('Role')}: <b>{t(ROLE_NAME[draft.role])}</b></span>}
          <label>{t('Site')}<select value={draft.site} onChange={(e) => setDraft({ ...draft, site: e.target.value })}>
            <option value="">–</option>{addSites.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}</select></label>
          <button className="primary" disabled={!draft.name.trim() || !/^[^@\s]+@[^@\s]+$/.test(draft.email) || !draft.site} onClick={add}>{t('Add')}</button>
        </div>
        <ul className="muted small role-help">{(['supervisor', 'medical'] as Role[]).map((r) => <li key={r}><b>{t(ROLE_NAME[r])}</b>: {t(ROLE_HELP[r])}</li>)}</ul>
      </section>
      <section className="b-card">
        <h3>{t('People')} <span className="muted small">{users?.length ?? ''}</span></h3>
        <div className="b-scroll tall"><table className="tbl users">
          <thead><tr><th>{t('Name')}</th>{siteList.map((s) => <th key={s.id}>{siteName(s.name)}{s.date ? <><br /><span className="muted small" dir="ltr">{s.date}</span></> : null}</th>)}<th /></tr></thead>
          <tbody>{users?.map((u) => {
            const handle = canHandle(u)
            return (
              <tr key={u.id} className={u.disabled ? 'off' : ''}>
                <td><b>{u.name}</b><br /><span className="muted small" dir="ltr">{u.email}</span>
                  {u.mustChange && <><br /><span className="muted small">{t('has not signed in yet')}</span></>}</td>
                {siteList.map((s) => {
                  const r = u.sites['*'] ?? u.sites[s.id]
                  const editable = handle && u.id !== me.id && !u.sites['*'] && (r ? mine(s.id, r) : giveable.some((g) => mine(s.id, g)))
                  return (
                    <td key={s.id}>{editable ? (
                      <select aria-label={`${u.name} · ${siteName(s.name)}`} value={r ?? ''} onChange={(e) => setRole(u, s.id, e.target.value as Role | '')}>
                        <option value="">–</option>{giveable.filter((g) => mine(s.id, g)).map((g) => <option key={g} value={g}>{t(ROLE_NAME[g])}</option>)}</select>
                    ) : <span className={r ? '' : 'muted'}>{r ? t(ROLE_NAME[r]) : '–'}{u.sites['*'] ? <span className="muted small"> ({t('every site')})</span> : null}</span>}</td>
                  )
                })}
                <td className="nowrap">{handle && u.id !== me.id && <>
                  <button className="link small" onClick={() => act(async () => setSecret({ ...(await authApi.resetPassword(u.id)), who: u.email }))}>{t('New password')}</button>{' '}
                  {u.needsCode && <button className="link small" onClick={() => act(async () => setSecret({ ...(await authApi.newKey(u.id)), who: u.email }))}>{t('New code key')}</button>}{' '}
                  <button className="link small" onClick={() => act(() => authApi.updateUser(u.id, { disabled: !u.disabled }))}>{u.disabled ? t('Enable') : t('Disable')}</button>
                </>}</td>
              </tr>
            )
          })}</tbody></table></div>
        <p className="muted small">{t('Supervisors change supervisor accounts; medical staff change medical accounts. A new role applies at the person’s next sign-in; disabling signs them out at once.')}</p>
      </section>
      <section className="b-card">
        <h3>{t('Sign-in log')}</h3>
        {log ? <div className="b-scroll"><table className="tbl"><tbody>{log.slice(0, 100).map((l, i) => (
          <tr key={i}><td className="nowrap">{l.at.replace('T', ' ')}</td><td>{t(EVENT[l.event] ?? l.event)}</td><td dir="ltr">{String(l.by ?? '')}</td>
            <td dir="ltr" className="muted small">{String(l.user ?? '')}</td></tr>))}</tbody></table></div>
          : <button onClick={() => authApi.audit().then(setLog, (e) => setErr((e as Error).message))}>{t('Show')}</button>}
      </section>
    </div>
  )
}

const EVENT: Record<string, string> = {
  access_requested: 'Medical access requested', access_approved: 'Licence checked, access given', access_refused: 'Request refused',
  login: 'Signed in', logout: 'Signed out', login_failed: 'Wrong password', login_failed_code: 'Wrong code',
  password_changed: 'Password changed', password_reset: 'New password given', user_added: 'Person added',
  user_changed: 'Roles changed', user_deleted: 'Person removed', totp_reset: 'New code key given',
}


/** Medical staff: people asking for medical access. Approve only after checking the licence on the health authority's
 * public register; the approval gives them medical access on one of your own sites. */
function Requests({ sites, allSites, onApproved }: { sites: AnalysisItem[]; allSites: boolean; onApproved: (r: UserRow & NewSecret) => void }) {
  const { t } = useT()
  const [list, setList] = useState<AccessRequest[] | null>(null)
  const [err, setErr] = useState('')
  const [pick, setPick] = useState<Record<string, { site: string; checked: boolean }>>({})
  const load = useCallback(() => authApi.requests().then(setList, (e) => setErr((e as Error).message)), [])
  useEffect(() => { load() }, [load])
  const options = [...(allSites ? [{ id: '*', label: t('Every site') }] : []), ...sites.map((s) => ({ id: s.id, label: `${siteName(s.name)}${s.date ? ` · ${s.date}` : ''}` }))]
  const p = (id: string) => pick[id] ?? { site: '', checked: false }
  const act = async (f: () => Promise<unknown>) => {
    setErr('')
    try { await f(); await load() } catch (e) { setErr((e as Error).message) }
  }
  return (
    <section className="b-card requests">
      <h3>{t('Access requests')} <span className="muted small">{list?.length ?? ''}</span></h3>
      <p className="muted small">{t('Medical staff only. Check each licence on the health authority’s public register before approving: health data opens only after that check. Supervisors never see these requests.')}</p>
      {err && <p className="error" role="alert">{err}</p>}
      {list && !list.length && <p className="muted">{t('No request waiting.')}</p>}
      {list?.map((r) => (
        <div key={r.id} className="req">
          <div><b>{r.name}</b> <span className="muted small" dir="ltr">{r.email}</span></div>
          <div className="small">{t(r.authorityName)} · {t('Licence number')} <code dir="ltr">{r.licence}</code>{r.expiry ? <> · {t('valid until')} <span dir="ltr">{r.expiry}</span></> : null}</div>
          <div className="small">{r.verifiedBy ? <span className="chip ok">✓ {r.verifiedBy.name}: {t(r.verifiedBy.level)}</span>
            : <span className="muted">{t('Identity not verified by a national digital identity: check a photo ID in person.')}</span>}
            {r.nameFromId && r.nameFromId !== r.name ? <span className="muted"> · {t('name on the national identity')}: {r.nameFromId}</span> : null}</div>
          <div className="req-actions">
            <label className="check"><input type="checkbox" checked={p(r.id).checked} onChange={(e) => setPick({ ...pick, [r.id]: { ...p(r.id), checked: e.target.checked } })} />
              {' '}{t('I checked this licence on the {a} register: valid, and the name matches.', { a: r.authority })}</label>
            <select aria-label={t('Site')} value={p(r.id).site} onChange={(e) => setPick({ ...pick, [r.id]: { ...p(r.id), site: e.target.value } })}>
              <option value="">{t('Site…')}</option>{options.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}</select>
            <button className="primary" disabled={!p(r.id).checked || !p(r.id).site} onClick={() => act(async () => onApproved(await authApi.approve(r.id, p(r.id).site, true)))}>{t('Approve')}</button>
            <button className="link" onClick={() => act(() => authApi.reject(r.id))}>{t('Refuse (deletes the request)')}</button>
          </div>
        </div>
      ))}
    </section>
  )
}
