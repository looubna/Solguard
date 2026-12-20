import { describe, expect, it } from 'vitest'
import { KEYS, LANGS, WORKER_KEYS, dir, t, tw, wdir, workerKeys } from './i18n'
import { EXTRA_LANGS } from './workerLangs'

describe('alert languages', () => {
  it('has every message in every language', () => {
    const en = KEYS('en').sort()
    for (const l of LANGS) expect(KEYS(l.id).sort()).toEqual(en)
  })
  it('fills parameters and writes Arabic right to left', () => {
    expect(t('ar', 'nosignal', { m: 12 })).toContain('12')
    expect(t('fr', 'r.nosignal', { m: 15 })).toBe('aucune mesure du bracelet depuis 15 min')
    expect(dir('ar')).toBe('rtl')
    expect(dir('es')).toBe('ltr')
  })
  it('covers every action and reason code the engine sends', () => {
    const codes = ['heat.0', 'heat.1', 'heat.2', 'heat.3', 'vital.0', 'vital.1', 'vital.2', 'vital.3', 'nosignal', 'offshift',
      ...['core_high', 'strain_fast', 'strain_build', 'forecast_limit', 'forecast_rise', 'next_risk', 'vitals_range', 'normal', 'nosignal', 'offshift'].map((r) => `r.${r}`)]
    for (const c of codes) expect(KEYS('en')).toContain(c)
  })
})

describe('dashboard language', () => {
  it('has every dashboard text in Arabic, French and Spanish', async () => {
    const { readdirSync, readFileSync } = await import('node:fs')
    const { UI } = await import('./strings')
    const dir = new URL('.', import.meta.url)
    const keys = new Set<string>()
    for (const f of readdirSync(dir).filter((n) => /\.tsx?$/.test(n) && !n.endsWith('.test.ts') && n !== 'strings.ts')) {
      const src = readFileSync(new URL(f, dir), 'utf8')
      for (const m of src.matchAll(/\b(?:t|tx|T)\(\s*(['"])((?:\\.|(?!\1).)*)\1/g)) keys.add(m[2].replace(/\\'/g, "'"))
    }
    expect(keys.size).toBeGreaterThan(300)
    for (const l of ['ar', 'fr', 'es'] as const) expect([...keys].filter((k) => !(k in UI[l]))).toEqual([])
  })

  it('translates the sentences the heat engine writes', async () => {
    const { engineText } = await import('./lang')
    expect(engineText('Moderate work: work 40 min, rest 20 min each hour; drink 0.7 L of water per hour', 'fr'))
      .toBe('Travail modéré : travailler 40 min, se reposer 20 min par heure ; boire 0.7 L d’eau par heure')
    expect(engineText('Shade sail 10×10 m in Zone A', 'es')).toBe('Vela de sombra 10×10 m en Zona A')
    expect(engineText('Move heavy work out of the hottest hours', 'ar')).toBe('انقل العمل الشاق خارج أشد الساعات حرارة')
    expect(engineText('something new from the engine', 'fr')).toBe('something new from the engine')
  })
})


describe('wristband languages', () => {
  it('has every wristband message in Hindi, Urdu, Bengali, Nepali, Malayalam and Tagalog', () => {
    const need = WORKER_KEYS().sort()
    expect(need.length).toBeGreaterThan(30)
    for (const l of EXTRA_LANGS) expect(workerKeys(l.id).sort()).toEqual(need)
  })
  it('fills the place and minutes, and writes Urdu right to left', () => {
    const s = tw('hi', 'pl.iw.stop_rest', { m: 15, place: 'X' })
    expect(s).toContain('15')
    expect(s).toContain('X')
    expect(tw('tl', 'pl.iw.ban', { until: '15:00' })).toBe('Walang trabaho sa labas hanggang 15:00.')
    expect(wdir('ur')).toBe('rtl')
    expect(wdir('ml')).toBe('ltr')
    expect(tw('ar', 'pl.iw.check_band')).toBe(t('ar', 'pl.iw.check_band'))   // the dashboard languages are unchanged
  })
})
