import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { CAT_BOUNDS, LEGENDS, category } from './colors'

const engine = (f: string) => readFileSync(new URL(`../../engine/heatsim/${f}`, import.meta.url), 'utf8')

describe('colors', () => {
  it('uses the NIOSH bounds of the engine (Kim & Ham 2024, Table 2)', () => {
    const m = engine('niosh.py').match(/^BOUNDS = \[(.*)\]/m)!
    expect(CAT_BOUNDS).toEqual(m[1].split(',').map(Number))
  })

  it('puts each WBGT in its category, a bound belonging to the higher one', () => {
    expect([20, 25.6, 27.7, 28, 31.1, 40, NaN].map(category)).toEqual([0, 1, 1, 2, 4, 5, -1])
  })

  it('draws the legends with the stops the engine paints the layers with', () => {
    const src = engine('analysis_api.py')
    for (const f of ['wbgt', 'utci', 'tmrt'] as const) {
      const ramp = src.match(new RegExp(`^${f.toUpperCase()}_RAMP = \\[([^\\]]*)\\]`, 'm'))![1]
      const hex = (c: string) => '#' + c.split(',').map((v) => (+v).toString(16).padStart(2, '0')).join('')
      const stops = [...ramp.matchAll(/\(([\d.]+), \(([\d, ]+)\)\)/g)].map((m) => [+m[1], hex(m[2])])
      expect(LEGENDS[f].stops).toEqual(stops)
    }
  })
})

describe('plain advice', () => {
  it('spells out work/rest and water in litres', async () => {
    const { plainAdvice } = await import('./colors')
    expect(plainAdvice('40/20', 0.75)).toBe('work 40 min, rest 20 min each hour; drink 0.7 L of water per hour')
    expect(plainAdvice('Unlimited', 0.5)).toBe('no forced breaks; drink 0.5 L of water per hour')
  })
})
