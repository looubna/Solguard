import { createContext, useCallback, useContext, useEffect, useMemo, type ReactNode } from 'react'
import { dir, isLang, type Lang } from './i18n'
import { useStoredState } from './hooks'
import { UI } from './strings'

type Params = Record<string, string | number>
// values put into a sentence (times, dates, numbers, names) keep their own direction inside right-to-left text
const fill = (s: string, p?: Params, rtl = false) =>
  p ? s.replace(/\{(\w+)\}/g, (_, k) => (rtl ? `\u2068${p[k] ?? ''}\u2069` : String(p[k] ?? ''))) : s

let current: Lang = 'en'
/** The dashboard text in the chosen language; the English text is the key (falls back to English). Usable outside
 * React (map popups, labels built in plain functions); components use useT() so they re-render on a switch. */
export function tx(s: string, p?: Params, lang: Lang = current): string {
  return fill(lang === 'en' ? s : UI[lang][s] ?? s, p, lang === 'ar')
}

const Ctx = createContext<{ lang: Lang; setLang: (l: Lang) => void }>({ lang: 'en', setLang: () => {} })

/** One language for the whole dashboard (switch in the top bar); Arabic turns the page right-to-left. */
export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useStoredState<Lang>('heat-ui-lang', 'en', isLang)
  current = lang
  useEffect(() => {
    document.documentElement.lang = lang
    document.documentElement.dir = dir(lang)
  }, [lang])
  const v = useMemo(() => ({ lang, setLang }), [lang, setLang])
  return <Ctx.Provider value={v}>{children}</Ctx.Provider>
}

export function useT() {
  const { lang, setLang } = useContext(Ctx)
  const t = useCallback((s: string, p?: Params) => tx(s, p, lang), [lang])
  return { t, lang, setLang }
}

/** Sentences the heat engine writes in English (alerts, actions, advice) in the dashboard language, by their pattern,
 * so analyses made before still read in the chosen language. Unknown text is shown as it is. */
export function engineText(s: string, lang: Lang = current): string {
  const T = (k: string, p?: Params) => tx(k, p, lang)
  const zone = (z: string) => z.replace(/^Zone (\w+)$/, (_, x) => T('Zone {x}', { x }))
  const advice = (a: string): string => {
    if (a === 'normal breaks and water') return T('normal breaks and water')
    let m = a.match(/^no forced breaks; drink ([\d.]+) L of water per hour$/)
    if (m) return T('no forced breaks; drink {l} L of water per hour', { l: m[1] })
    m = a.match(/^work (\d+) min, rest (\d+) min each hour; drink ([\d.]+) L of water per hour$/)
    if (m) return T('work {w} min, rest {r} min each hour; drink {l} L of water per hour', { w: m[1], r: m[2], l: m[3] })
    return a
  }
  const rules: [RegExp, (m: RegExpMatchArray) => string][] = [
    [/^(Easy|Moderate|Hard) work: (.+)$/, (m) => T(`${m[1]} work: {a}`, { a: advice(m[2]) })],
    [/^Shade sail ([\d.]+)×[\d.]+ m in (.+)$/, (m) => T('Shade sail {s}×{s} m in {z}', { s: m[1], z: zone(m[2]) })],
    [/^Shade sail ([\d.]+)×[\d.]+ m$/, (m) => T('Shade sail {s}×{s} m', { s: m[1] })],
    [/^Rest \/ cooling point for (.+)$/, (m) => T('Rest / cooling point for {z}', { z: zone(m[1]) })],
    [/^WBGT sensor in (.+)$/, (m) => T('WBGT sensor in {z}', { z: zone(m[1]) })],
    [/^about −([\d.]+) °C WBGT \(−(\d+) °C radiant\) under it at (\d\d:\d\d)$/, (m) => T('about −{w} °C WBGT (−{r} °C radiant) under it at {t}', { w: m[1], r: m[2], t: m[3] })],
    [/^−([\d.]+) °C WBGT under it at (\d\d:\d\d) \(simulated\)$/, (m) => T('−{w} °C WBGT under it at {t} (simulated)', { w: m[1], t: m[2] })],
    [/^cool area: shaded (\d+) % of the hot hours, ([\d.]+) °C WBGT cooler than in the sun, inside the zone$/, (m) => T('cool area: shaded {p} % of the hot hours, {d} °C WBGT cooler than in the sun, inside the zone', { p: m[1], d: m[2] })],
    [/^cool area: shaded (\d+) % of the hot hours, ([\d.]+) °C WBGT cooler than in the sun, (\d+) m from the zone$/, (m) => T('cool area: shaded {p} % of the hot hours, {d} °C WBGT cooler than in the sun, {m} m from the zone', { p: m[1], d: m[2], m: m[3] })],
    [/^cool area: shaded (\d+) % of the hot hours, inside the zone$/, (m) => T('cool area: shaded {p} % of the hot hours, inside the zone', { p: m[1] })],
    [/^cool area: shaded (\d+) % of the hot hours, (\d+) m from the zone$/, (m) => T('cool area: shaded {p} % of the hot hours, {m} m from the zone', { p: m[1], m: m[2] })],
    [/^shaded at the peak hour, (\d+) m from the zone$/, (m) => T('shaded at the peak hour, {d} m from the zone', { d: m[1] })],
    [/^WBGT category 2 or above from (\S+) to (\S+): schedule hard work before (\S+)$/, (m) => T('WBGT category 2 or above from {a} to {b}: schedule hard work before {a}', { a: m[1], b: m[2] })],
    [/^Zone (\w+)$/, (m) => T('Zone {x}', { x: m[1] })],
    [/^The drone survey reaches ([\d.]+) m beyond the site; ([\d.]+) m is needed for the long morning and evening shadows$/, (m) => T('The drone survey reaches {b} m beyond the site; {m} m is needed for the long morning and evening shadows', { b: m[1], m: m[2] })],
  ]
  for (const [re, f] of rules) { const m = s.match(re); if (m) return f(m) }
  return T(advice(s))  // fixed sentences ('Move heavy work out of the hottest hours', ...) or plain advice
}

const SOURCES: Record<string, string> = { 'on-site station': 'on-site station', 'open-meteo-archive': 'Open-Meteo (past weather)', 'open-meteo-forecast': 'Open-Meteo (forecast)' }
/** Where the weather came from ("on-site station + open-meteo-archive") in the dashboard language. */
export const weatherText = (s: string) => s.split(' + ').map((x) => (SOURCES[x] ? tx(SOURCES[x]) : x)).join(' + ')

/** A site name as shown: the morning-forecast entry's suffix in the dashboard language. */
export const siteName = (n: string) => n.replace(/ · morning forecast$/, () => ` · ${tx('morning forecast')}`)

/** "1 h 20 min", "45 min" (rounded to 5 min above an hour). */
export function duration(seconds: number): string {
  const m = Math.max(1, Math.round(seconds / 60))
  if (m < 60) return tx('{m} min', { m })
  const r = Math.round(m / 5) * 5
  return r % 60 ? tx('{h} h {m} min', { h: Math.floor(r / 60), m: r % 60 }) : tx('{h} h', { h: r / 60 })
}
