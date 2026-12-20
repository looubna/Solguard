import type { ReactNode } from 'react'
import {
  BellRing, Box, Brain, Cctv, ChartColumn, ChartLine, FileText, Globe, HeartPulse, House, Settings, ShieldCheck, Thermometer,
  UserRound, Users, Activity, PanelLeftClose, PanelLeftOpen,
} from 'lucide-react'
import { LANGS, type Lang } from './i18n'
import { useT } from './lang'
import { DroneIcon } from './icons'
import { useStoredState } from './hooks'

/** The pages of the left menu, in the order of the reference design (Desktop/Project/dashbord.pdf). */
export const PAGES = ['overview', 'site', 'twin', 'heat', 'coverage', 'workload', 'exposure', 'strain', 'physiology', 'acclim',
  'risk', 'alerts', 'records', 'analytics', 'reports', 'settings'] as const
export type Page = typeof PAGES[number]
export const isPage = (x: unknown): x is Page => typeof x === 'string' && (PAGES as readonly string[]).includes(x)

/** Which screen draws each page: the Overview, Drone Operations (Site & Drone), the site map / 3D screens, one page per agent (phase 2), the crew board
 * (Instructions & Alerts; Worker Records until phase 3) or "built in phase 3". */
export const SCREEN: Record<Page, 'overview' | 'site' | 'drone' | 'workers' | 'records' | 'reports' | 'settings' | 'agent' | 'coverage' | 'soon'> = {
  overview: 'overview', site: 'drone', twin: 'site', heat: 'site', coverage: 'coverage',
  workload: 'agent', exposure: 'agent', strain: 'agent', physiology: 'agent', acclim: 'agent', risk: 'agent',
  alerts: 'workers', records: 'records', analytics: 'agent', reports: 'reports', settings: 'settings',
}
export const PHASE: Partial<Record<Page, number>> = {}

export function pageName(p: Page, t: (s: string) => string): string {
  return {
    overview: t('Overview'), site: t('Site & Drone'), twin: t('Digital Twin'), coverage: t('Camera Coverage'),
    heat: t('Environmental Heat'), workload: t('Workload & Activity'), exposure: t('Exposure & Recovery'), strain: t('Heat Strain'),
    physiology: t('Physiology'), acclim: t('Acclimatization'), risk: t('Risk & Instructions'), alerts: t('Risk & Instructions'),
    records: t('Worker Records'), analytics: t('Analytics'), reports: t('Reports'), settings: t('Settings'),
  }[p]
}

/** Two-tone icons: a white outline with a soft white fill, closer to the solid icons of the reference design. */
const I = { size: 20, strokeWidth: 2, fill: 'currentColor', fillOpacity: 0.32 }
const ICON: Record<Page, ReactNode> = {
  overview: <House {...I} />, site: <DroneIcon size={20} />, twin: <Box {...I} />, coverage: <Cctv {...I} />, heat: <Thermometer {...I} />,
  workload: <ChartColumn {...I} />, exposure: <ShieldCheck {...I} />, strain: <HeartPulse {...I} />, physiology: <Activity {...I} />,
  acclim: <UserRound {...I} />, risk: <Brain {...I} />, alerts: <BellRing {...I} />, records: <Users {...I} />, analytics: <ChartLine {...I} />,
  reports: <FileText {...I} />, settings: <Settings {...I} />,
}

/** The menu in four groups, so 16 pages read as a few short lists. */
export const GROUPS: { label: string; pages: Page[] }[] = [
  { label: 'Site', pages: ['site', 'twin', 'heat', 'coverage'] },   // the Overview opens from the logo
  { label: 'Workers', pages: ['workload', 'exposure', 'strain', 'physiology', 'acclim'] },
  { label: 'Decisions', pages: ['alerts', 'records'] },   // the Risk Engine is part of "Risk & Instructions"
  { label: 'Manage', pages: ['analytics', 'reports', 'settings'] },
]

/** Left menu: the logo, the grouped pages (open alerts counted on "Instructions & Alerts"), the site card, the language
 * and a button that folds the menu to icons (kept per browser). Below 900 px wide it is always folded. */
export function Sidebar({ page, go, alerts, lang, setLang }: {
  page: Page; go: (p: Page) => void; alerts: number; site: { id: string; name: string } | null; online: boolean; lang: Lang; setLang: (l: Lang) => void
}) {
  const { t } = useT()
  const [fold, setFold] = useStoredState<'icons' | 'names'>('heat-nav', 'names', (x): x is 'icons' | 'names' => x === 'icons' || x === 'names')
  const rail = fold === 'icons', setRail = (v: boolean) => setFold(v ? 'icons' : 'names')
  return (
    <nav aria-label={t('Menu')} data-rail={rail} className={`group/nav flex h-full flex-none flex-col overflow-y-auto overflow-x-hidden border-0 border-e border-solid sg-side pb-2 pt-3 transition-[width] duration-200 ease-[var(--ease-out)] ${rail ? 'w-[64px] px-1.5' : 'w-[236px] px-3'} max-[900px]:w-[64px] max-[900px]:px-1.5`}>
      <button type="button" onClick={() => go('overview')} title={t('Overview')} aria-label={t('SOLGUARD: open the Overview')}
        className={`mb-2 flex h-[92px] flex-none cursor-pointer items-center justify-center rounded-lg border-0 bg-transparent p-0 group-data-[rail=true]/nav:h-[52px] max-[900px]:h-[52px] [@media(max-height:900px)]:h-[70px]`}>
        <img className={`h-full w-auto drop-shadow-[0_4px_14px_rgba(249,115,22,.25)] group-data-[rail=true]/nav:!hidden max-[900px]:!hidden`} src="/brand/solguard-dark.png" alt="SOLGUARD" />
        <img className={`hidden h-9 w-auto group-data-[rail=true]/nav:!block max-[900px]:!block`} src="/brand/solguard-shield.png" alt="SOLGUARD" />
      </button>
      {GROUPS.map((g, gi) => (
        <div key={g.label} className="grid grid-cols-[minmax(0,1fr)]">
          <span className={`px-3 pb-0.5 ${gi ? 'pt-2.5' : 'pt-0.5'} text-cap font-semibold uppercase tracking-[.08em] text-mute group-data-[rail=true]/nav:sr-only max-[900px]:sr-only`}>{t(g.label)}</span>
          {gi > 0 && <hr aria-hidden className={`mx-2 my-2 hidden border-0 border-t border-solid border-line group-data-[rail=true]/nav:!block max-[900px]:!block`} />}
          <ul className="m-0 grid list-none grid-cols-[minmax(0,1fr)] gap-px p-0">
            {g.pages.map((p) => {
              const on = page === p
              const name = pageName(p, t)
              const short = p === 'coverage' ? t('Camera Coverage') : name   // the menu is narrow; the page bar shows the full name
              return (
                <li key={p}>
                  <button onClick={() => go(p)} aria-current={on ? 'page' : undefined} title={name}
                    className={`relative flex h-[34px] [@media(max-height:900px)]:h-[30px] w-full items-center gap-3 rounded-[10px] border-0 px-3 transition-colors duration-150 text-start text-body leading-none group-data-[rail=true]/nav:justify-center max-[900px]:justify-center group-data-[rail=true]/nav:px-0 max-[900px]:px-0 ${
                      on ? 'sg-nav-on font-semibold text-white' : 'bg-transparent font-medium text-white/90 hover:bg-white/10 hover:text-white'}`}>
                    <span className={`flex flex-none ${on ? 'text-white' : 'text-white/90'}`}>{ICON[p]}</span>
                    <span className={`min-w-0 flex-1 truncate group-data-[rail=true]/nav:hidden max-[900px]:hidden`}>{short}</span>
                    {p === 'alerts' && alerts > 0 && (
                      <b aria-label={t('{n} open alerts', { n: alerts })} className={`grid h-[18px] min-w-[18px] flex-none place-items-center rounded-full bg-bad px-1 text-cap text-white group-data-[rail=true]/nav:absolute max-[900px]:absolute group-data-[rail=true]/nav:end-0.5 max-[900px]:end-0.5 group-data-[rail=true]/nav:top-0.5 max-[900px]:top-0.5`}>{alerts}</b>
                    )}
                  </button>
                </li>
              )
            })}
          </ul>
        </div>
      ))}
      <span className="min-h-3 flex-1" />
      <div aria-hidden className="mt-3 flex-none px-3 pb-1 [@media(max-height:900px)]:mt-1 group-data-[rail=true]/nav:hidden max-[900px]:hidden [@media(max-height:760px)]:hidden">
        <p className="m-0 text-[17px] font-bold leading-[1.3] text-white [@media(max-height:900px)]:text-[15px]">{t('Safer Workers.')}<br />{t('Smarter Sites.')}</p>
        <svg width="150" height="12" viewBox="0 0 150 12" className="mt-1 block"><path d="M2 10 C 50 3, 100 1, 148 4 C 100 4, 50 6, 2 10 Z" fill="#f97316" stroke="#f97316" strokeWidth="1.6" strokeLinejoin="round" /></svg>
      </div>
      <div className={`mt-2 flex flex-none items-center gap-1 group-data-[rail=true]/nav:flex-col max-[900px]:flex-col`}>
        <label className={`flex min-w-0 flex-1 items-center gap-2 rounded-lg px-2 py-1 text-ink/80 hover:bg-card2 group-data-[rail=true]/nav:flex-none max-[900px]:flex-none group-data-[rail=true]/nav:justify-center max-[900px]:justify-center group-data-[rail=true]/nav:px-0 max-[900px]:px-0`} title={t('Language')}>
          <Globe size={18} strokeWidth={1.7} className="flex-none" />
          <select value={lang} onChange={(e) => setLang(e.target.value as Lang)} aria-label={t('Language')}
            className={`min-w-0 flex-1 cursor-pointer border-0 bg-transparent p-0 text-body font-semibold text-ink group-data-[rail=true]/nav:hidden max-[900px]:hidden`}>
            {LANGS.map((l) => <option key={l.id} value={l.id}>{l.id.toUpperCase()} · {l.name}</option>)}
          </select>
        </label>
        <button onClick={() => setRail(!rail)} aria-pressed={rail} title={rail ? t('Show menu names') : t('Fold menu to icons')} aria-label={rail ? t('Show menu names') : t('Fold menu to icons')}
          className="grid h-8 w-8 flex-none place-items-center rounded-lg border-0 bg-transparent p-0 text-mute hover:bg-card2 hover:text-ink max-[900px]:hidden">
          {rail ? <PanelLeftOpen size={17} strokeWidth={1.7} className="rtl:-scale-x-100" /> : <PanelLeftClose size={17} strokeWidth={1.7} className="rtl:-scale-x-100" />}
        </button>
      </div>
    </nav>
  )
}

/** A page that is not built yet: says when, and opens the screen that has its content meanwhile. */
export function Soon({ page, onOpen }: { page: Page; onOpen: (p: Page) => void }) {
  const { t } = useT()
  const meanwhile: Partial<Record<Page, Page>> = { reports: 'overview', settings: 'heat' }
  const alt = meanwhile[page]
  return (
    <div className="mx-auto my-10 grid max-w-[520px] gap-2 rounded-xl border border-solid border-line bg-card p-6 text-center shadow-card">
      <b className="text-lg">{pageName(page, t)}</b>
      <p className="m-0 text-mute">{t('This page is built in phase {n} of the redesign.', { n: PHASE[page] ?? 2 })}</p>
      {alt && <button className="justify-self-center" onClick={() => onOpen(alt)}>{t('Open {p} meanwhile', { p: pageName(alt, t) })}</button>}
    </div>
  )
}
