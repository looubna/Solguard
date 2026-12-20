import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { AUTHORITIES, authApi, EngineError, type Cap, type Me, type NationalIdentity, type NationalIdOption } from './api'
import { Lock, LogOut, Users } from 'lucide-react'
import { LANGS } from './i18n'
import { useT } from './lang'
import type { Lang } from './i18n'

/** Who is signed in and what they may do on each site (engine heatsim/auth.py checks every request; the screens only
 * hide what the role cannot use). */
type Account = { me: Me; can: (cap: Cap, site?: string | null) => boolean; signOut: () => void; reload: () => void }
const Ctx = createContext<Account | null>(null)

export function useAccount(): Account {
  const a = useContext(Ctx)
  if (!a) throw new Error('useAccount outside SignedIn')
  return a
}

export const ROLE_NAME: Record<string, string> = { supervisor: 'Supervisor', medical: 'Medical staff' }

/** The dashboard behind a sign-in: the sign-in form, then the first-time password change, then the app. */
// what the national digital identity sent the person back with (engine heatsim/auth_api.py national_callback), read once
const BACK = new URLSearchParams(window.location.search)
if (BACK.has('national') || BACK.has('request') || BACK.has('signed')) window.history.replaceState(null, '', window.location.pathname)
const NATIONAL_MSG: Record<string, string> = {
  basic: 'Your {n} account is not fully verified (e.g. UAE PASS basic: Emirates ID not verified). Upgrade it, then try again.',
  unknown: 'No SOLGUARD account is linked to this {n} yet. Medical staff: request access first.',
  cancelled: '{n} sign-in was cancelled.', expired: 'The {n} sign-in took too long. Please try again.',
  failed: '{n} could not be reached. Please try again or sign in with your password.',
}
const VIA_NAME: Record<string, string> = { uaepass: 'UAE PASS', ekey: 'eKey', nafath: 'Nafath', theqa: 'THEQA', tawtheeq: 'Tawtheeq', kmid: 'Kuwait Mobile ID' }

/** The national digital identities and which are switched on (only those get a button). */
function useNationalIds() {
  const [list, setList] = useState<NationalIdOption[]>([])
  useEffect(() => { authApi.nationalIds().then(setList, () => setList([])) }, [])
  return list
}

/** The countries whose national identity is not switched on yet, in one line. */
function Coming({ list }: { list: NationalIdOption[] }) {
  const { t } = useT()
  const off = list.filter((p) => !p.available)
  return off.length ? <p className="muted small">{t('Coming: {l}.', { l: off.map((p) => `${p.name} (${t(p.country)})`).join(', ') })}</p> : null
}

export function SignedIn({ children }: { children: ReactNode }) {
  const [me, setMe] = useState<Me | null | undefined>(undefined)
  const [asking, setAsking] = useState(BACK.has('request'))
  const load = useCallback(() => authApi.me().then(setMe, () => setMe(null)), [])
  useEffect(() => { load() }, [load])
  useEffect(() => {
    const out = () => setMe(null)
    window.addEventListener('solguard:signed-out', out)
    return () => window.removeEventListener('solguard:signed-out', out)
  }, [])
  const signOut = useCallback(() => { authApi.logout().finally(() => setMe(null)) }, [])
  const value = useMemo<Account | null>(() => me ? {
    me, signOut, reload: load,
    can: (cap, site) => (site && me.caps[site] ? me.caps[site] : me.capsAnywhere).includes(cap),   // a site made since sign-in: the general role (the engine checks every call)
  } : null, [me, signOut, load])
  if (me === undefined) return null
  if (me === null) return asking ? <RequestPage onBack={() => setAsking(false)} /> : <SignInPage onDone={setMe} onRequest={() => setAsking(true)} />
  if (me.mustChange) return <PasswordPage me={me} onDone={load} onCancel={signOut} />
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

function Frame({ title, children }: { title: string; children: ReactNode }) {
  const { t, lang, setLang } = useT()
  return (
    <main className="signin">
      <form className="signin-card" onSubmit={(e) => e.preventDefault()}>
        <div className="signin-head"><b className="brand">{t('Heat command centre')}</b>
          <select className="lang-switch" value={lang} onChange={(e) => setLang(e.target.value as Lang)} aria-label={t('Language')}>
            {LANGS.map((l) => <option key={l.id} value={l.id}>{l.name}</option>)}</select></div>
        <h1>{title}</h1>
        {children}
      </form>
    </main>
  )
}

/** Health values are for medical staff only: a medical colleague signs in here (password + 6-digit code) and the whole
 * dashboard switches to their account. A supervisor account that signs in here still sees no health values. */
export function MedicalSignIn() {
  const { t } = useT()
  const { reload } = useAccount()
  const [open, setOpen] = useState(false)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [code, setCode] = useState('')
  const [askCode, setAskCode] = useState(false)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const submit = async (e?: FormEvent) => {
    e?.preventDefault()
    setBusy(true)
    setErr('')
    try {
      const me = await authApi.login(email, password, askCode ? code : undefined)
      if (!me.capsAnywhere.includes('health')) setErr(t('This account is not a medical staff account.'))
      reload()
    } catch (x) {
      if (x instanceof EngineError && x.status === 428) setAskCode(true)
      else setErr(x instanceof EngineError && x.status === 423 ? t('Too many wrong attempts: try again in 15 minutes.')
        : x instanceof EngineError && x.status === 401 ? (askCode ? t('Wrong code.') : t('Wrong email or password.')) : (x as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const input = 'w-full rounded-md border border-solid border-line bg-bg px-2.5 py-1.5 text-body text-ink'
  if (!open) return (
    <button type="button" className="inline-flex items-center gap-2 rounded-lg border-0 bg-accent px-4 py-2 text-body font-semibold text-white"
      onClick={() => setOpen(true)}><Lock size={16} />{t('Medical staff: sign in to see')}</button>
  )
  return (
    <form className="grid w-[min(320px,100%)] gap-2 rounded-xl border border-solid border-line bg-card p-4 text-start shadow-card" onSubmit={submit}>
      <b className="flex items-center gap-2 text-body"><Lock size={16} />{t('Medical staff sign-in')}</b>
      <label className="grid gap-1 text-cap text-mute">{t('Email')}<input className={input} type="email" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} dir="ltr" autoFocus /></label>
      <label className="grid gap-1 text-cap text-mute">{t('Password')}<input className={input} type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} dir="ltr" /></label>
      {askCode && <label className="grid gap-1 text-cap text-mute">{t('6-digit code from your authenticator app')}<input className={input} inputMode="numeric" autoComplete="one-time-code" maxLength={6} value={code}
        onChange={(e) => setCode(e.target.value.replace(/\D/g, ''))} dir="ltr" autoFocus /></label>}
      {err && <p className="m-0 text-cap text-bad" role="alert">{err}</p>}
      <div className="flex justify-end gap-2">
        <button type="button" className="rounded-md border border-solid border-line bg-transparent px-3 py-1.5 text-body text-ink" onClick={() => setOpen(false)}>{t('Cancel')}</button>
        <button type="submit" className="rounded-md border-0 bg-accent px-3 py-1.5 text-body font-semibold text-white disabled:opacity-50"
          disabled={busy || !email || !password || (askCode && code.length !== 6)}>{t('Sign in')}</button>
      </div>
      <p className="m-0 text-cap text-mute">{t('The dashboard switches to the medical account.')}</p>
    </form>
  )
}

function SignInPage({ onDone, onRequest }: { onDone: (m: Me) => void; onRequest: () => void }) {
  const { t } = useT()
  const note = BACK.get('national'), via = VIA_NAME[BACK.get('via') ?? ''] ?? ''
  const ids = useNationalIds()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [code, setCode] = useState('')
  const [askCode, setAskCode] = useState(false)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const submit = async (e?: FormEvent) => {
    e?.preventDefault()
    setBusy(true)
    setErr('')
    try {
      onDone(await authApi.login(email, password, askCode ? code : undefined))
    } catch (x) {
      if (x instanceof EngineError && x.status === 428) setAskCode(true)
      else setErr(x instanceof EngineError && x.status === 423 ? t('Too many wrong attempts: try again in 15 minutes.')
        : x instanceof EngineError && x.status === 401 ? (askCode ? t('Wrong code.') : t('Wrong email or password.')) : (x as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <Frame title={t('Sign in')}>
      <label>{t('Email')}<input type="email" autoComplete="username" value={email} onChange={(e) => setEmail(e.target.value)} dir="ltr" autoFocus /></label>
      <label>{t('Password')}<input type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} dir="ltr" /></label>
      {askCode && <label>{t('6-digit code from your authenticator app')}<input inputMode="numeric" autoComplete="one-time-code" maxLength={6} value={code}
        onChange={(e) => setCode(e.target.value.replace(/\D/g, ''))} dir="ltr" autoFocus /></label>}
      <button className="primary" type="submit" disabled={busy || !email || !password || (askCode && code.length !== 6)} onClick={submit}>{t('Sign in')}</button>
      {err && <p className="error" role="alert">{err}</p>}
      {note && NATIONAL_MSG[note] && <p className="notice" role="status">{t(NATIONAL_MSG[note], { n: via })}</p>}
      {ids.some((p) => p.available) && <div className="or"><span>{t('or')}</span></div>}
      {ids.filter((p) => p.available).map((p) => <a key={p.key} className="national-btn" href={authApi.nationalStart(p.key, 'login')}>{t('Sign in with {n}', { n: p.name })}</a>)}
      <Coming list={ids} />
      <p className="muted small">{t('No account? Ask a supervisor (or, for medical staff, a medical colleague) to add you.')}</p>
      <button type="button" className="link" onClick={onRequest}>{t('Medical staff: request access')}</button>
    </Frame>
  )
}

/** A nurse, paramedic or doctor asks for access. Nothing is visible until a licensed medical colleague (or SOLGUARD, for a
 * company's first one) has checked the licence on the health authority's register. */
function RequestPage({ onBack }: { onBack: () => void }) {
  const { t } = useT()
  const [ident, setIdent] = useState<NationalIdentity | null>(null)
  const ids = useNationalIds()
  const [f, setF] = useState({ name: '', email: '', authority: '', licence: '', expiry: '' })
  const [privacy, setPrivacy] = useState(false)
  const [err, setErr] = useState('')
  const [sent, setSent] = useState<string | null | undefined>(undefined)
  useEffect(() => {
    authApi.nationalIdentity().then((i) => { setIdent(i); if (i.verified) setF((x) => ({ ...x, name: i.name ?? '', email: i.email ?? x.email })) }, () => setIdent(null))
  }, [])
  const set = (k: keyof typeof f) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => setF({ ...f, [k]: e.target.value })
  const submit = async () => {
    setErr('')
    try {
      const r = await authApi.requestAccess({ ...f, expiry: f.expiry || null, privacy })
      setSent(r.verifiedBy)
    } catch (x) { setErr((x as Error).message) }
  }
  if (sent !== undefined) return (
    <Frame title={t('Request sent')}>
      <p>{t('Your request is waiting for a licence check. You will see no worker data until a licensed medical colleague (or SOLGUARD) has checked your licence on the health authority register and approved it.')}</p>
      <p className="muted small">{sent ? t('When it is approved, sign in with {n}.', { n: sent }) : t('When it is approved, the colleague gives you a temporary password and an authenticator key in person.')}</p>
      <button type="button" className="primary" onClick={onBack}>{t('Back to sign in')}</button>
    </Frame>
  )
  const verified = !!ident?.verified
  return (
    <Frame title={t('Medical staff: request access')}>
      <ol className="steps small">
        <li>{t('Prove who you are: your national digital identity (recommended) or your work email.')}</li>
        <li>{t('Give your licence: a licensed medical colleague checks it on the health authority register.')}</li>
        <li>{t('Only then can you see workers’ health data, and only on the sites you are approved for.')}</li>
      </ol>
      {verified ? <p className="ok-box">✓ {t('Identity verified by {n}: {l}', { n: ident!.provider ?? '', l: t(ident!.level ?? '') })}</p>
        : ids.filter((p) => p.available).map((p) => <a key={p.key} className="national-btn" href={authApi.nationalStart(p.key, 'request')}>
          {t('Verify my identity with {n}', { n: p.name })}{p.env === 'staging' ? ` · ${t('test environment')}` : ''}</a>)}
      {!verified && <Coming list={ids} />}
      <label>{t('Full name (as on the licence)')}<input value={f.name} onChange={set('name')} readOnly={verified} maxLength={80} /></label>
      <label>{t('Work email')}<input type="email" dir="ltr" value={f.email} onChange={set('email')} maxLength={120} /></label>
      <label>{t('Health authority that issued the licence')}<select value={f.authority} onChange={set('authority')}>
        <option value="">–</option>{Object.entries(AUTHORITIES).map(([k, v]) => <option key={k} value={k}>{t(v)}</option>)}</select></label>
      <label>{t('Licence number')}<input dir="ltr" value={f.licence} onChange={set('licence')} maxLength={40} /></label>
      <label>{t('Licence valid until')}<input type="date" value={f.expiry} onChange={set('expiry')} /></label>
      <details className="privacy" open>
        <summary>{t('How your data is used')}</summary>
        <ul className="small">
          <li>{t('Kept: your name, work email, licence authority, number and expiry date, and who checked the licence and when.')}</li>
          <li>{t('From your national digital identity (UAE PASS, eKey, Nafath…) we keep only its user number (to recognise you next time) and the verification level. Not kept: national ID number, mobile number, nationality, photos or face data.')}</li>
          <li>{t('Seen only by licensed medical colleagues who check requests, and SOLGUARD. Supervisors never see requests or licences.')}</li>
          <li>{t('A refused request is deleted at once.')}</li>
        </ul>
      </details>
      <label className="check"><input type="checkbox" checked={privacy} onChange={(e) => setPrivacy(e.target.checked)} /> {t('I have read how my data is used.')}</label>
      <button type="submit" className="primary" disabled={!f.name.trim() || !/^[^@\s]+@[^@\s]+$/.test(f.email) || !f.authority || f.licence.trim().length < 3 || !privacy} onClick={submit}>{t('Send request')}</button>
      <button type="button" className="link" onClick={onBack}>{t('Back to sign in')}</button>
      {err && <p className="error" role="alert">{err}</p>}
    </Frame>
  )
}

function PasswordPage({ me, onDone, onCancel }: { me: Me; onDone: () => void; onCancel: () => void }) {
  const { t } = useT()
  const [current, setCurrent] = useState('')
  const [next, setNext] = useState('')
  const [again, setAgain] = useState('')
  const [err, setErr] = useState('')
  const submit = async () => {
    setErr('')
    if (next.length < 10) return setErr(t('At least 10 characters.'))
    if (next !== again) return setErr(t('The two new passwords are different.'))
    try {
      await authApi.password(current, next)
      onDone()
    } catch (x) { setErr((x as Error).message) }
  }
  return (
    <Frame title={t('Choose your password')}>
      <p className="muted small">{t('Welcome, {n}. Replace the temporary password you were given.', { n: me.name })}</p>
      <label>{t('Temporary password')}<input type="password" autoComplete="current-password" value={current} onChange={(e) => setCurrent(e.target.value)} dir="ltr" /></label>
      <label>{t('New password (at least 10 characters)')}<input type="password" autoComplete="new-password" value={next} onChange={(e) => setNext(e.target.value)} dir="ltr" /></label>
      <label>{t('New password again')}<input type="password" autoComplete="new-password" value={again} onChange={(e) => setAgain(e.target.value)} dir="ltr" /></label>
      <button className="primary" type="submit" disabled={!current || !next || !again} onClick={submit}>{t('Save password')}</button>
      <button type="button" className="link" onClick={onCancel}>{t('Sign out')}</button>
      {err && <p className="error" role="alert">{err}</p>}
    </Frame>
  )
}

/** Top bar: one button with who is signed in; it opens their role, the user list (if they may add people) and sign out. */
export function UserMenu({ site, onUsers }: { site?: string | null; onUsers: () => void }) {
  const { t } = useT()
  const { me, signOut } = useAccount()
  const role = site ? me.roles[site] : null
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const out = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', out); document.addEventListener('keydown', esc)
    return () => { document.removeEventListener('mousedown', out); document.removeEventListener('keydown', esc) }
  }, [open])
  const initials = me.name.split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w[0]!.toUpperCase()).join('') || '?'
  const item = 'flex h-9 w-full items-center gap-2.5 rounded-lg border-0 bg-transparent px-2.5 text-start text-body text-ink hover:bg-card2'
  return (
    <div ref={box} className="relative flex-none">
      <button onClick={() => setOpen(!open)} aria-expanded={open} aria-haspopup="menu" title={me.email}
        aria-label={me.name} className="grid h-9 w-9 place-items-center rounded-full border border-solid border-line bg-card2 p-0 text-ink hover:border-accent/50">
        <span className="grid h-7 w-7 place-items-center rounded-full bg-accent text-cap font-bold text-white">{initials}</span>
      </button>
      {open && (
        <div role="menu" className="sg-pop absolute end-0 top-[calc(100%+6px)] z-[2000] grid w-[248px] gap-0.5 rounded-xl border border-solid border-line bg-card p-1.5 shadow-[0_12px_32px_rgba(0,0,0,.22)]">
          <div className="grid px-2.5 pb-2 pt-1.5 leading-tight">
            <b className="truncate text-body">{me.name}</b>
            <span className="truncate text-meta text-mute" dir="ltr">{me.email}</span>
            {role && <span className="mt-1 text-meta font-semibold text-sky">{t(ROLE_NAME[role])}</span>}
          </div>
          <hr className="mx-1 my-1 border-0 border-t border-solid border-line" />
          {me.grants.length > 0 && <button role="menuitem" className={item} onClick={() => (setOpen(false), onUsers())}><Users size={16} className="text-mute" />{t('Users')}</button>}
          <hr className="mx-1 my-1 border-0 border-t border-solid border-line" />
          <button role="menuitem" className={`${item} text-bad`} onClick={signOut}><LogOut size={16} />{t('Sign out')}</button>
        </div>
      )}
    </div>
  )
}
