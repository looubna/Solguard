import { describe, expect, it } from 'vitest'
import { TWIN_TEMPLATES, matchTwin } from './twinMessages'
import { tx } from './lang'

describe('digital twin validation messages', () => {
  it('recognises engine sentences and their values', () => {
    expect(matchTwin('check points bunched: they enclose 1 % of the target area')).toEqual({ code: 'b1.bunched', p: { p: '1' } })
    expect(matchTwin('inputs refused: the same mark id appears twice; M3: unknown unit ft')?.code).toBe('inputs_refused')
    expect(matchTwin('GCP7: unknown unit ft')).toEqual({ code: 'row', p: { id: 'GCP7', detail: 'unknown unit ft' } })
    expect(matchTwin('something the engine never writes.')).toBeNull()
  })
  it('has every template translated, with the same placeholders', () => {
    for (const [, tpl] of TWIN_TEMPLATES) {
      const ph = (s: string) => (s.match(/\{\w+\}/g) ?? []).sort()
      for (const l of ['ar', 'fr', 'es'] as const) {
        const out = tx(tpl, undefined, l)
        expect(out, `${l}: ${tpl}`).not.toBe(tpl === '{id}: {detail}' ? '__' : tpl)
        expect(ph(out)).toEqual(ph(tpl))
      }
    }
  })
})
