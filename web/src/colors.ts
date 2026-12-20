import { tx } from './lang'

/** NIOSH WBGT categories (Kim & Ham 2024, Table 2). Index 0 = below category 1. */
export const CAT_BOUNDS = [25.6, 27.8, 29.5, 31.1, 32.2]
export const CAT_COLOR = ['#cfe8d8', '#f2d33a', '#f28c28', '#d7301f', '#a3141f', '#5b1660']
export const CAT_INK = ['#16222d', '#16222d', '#16222d', '#ffffff', '#ffffff', '#ffffff']
const CAT_NAMES = ['No risk', 'Category 1', 'Category 2', 'Category 3', 'Category 4', 'Category 5']
/** Category names in the dashboard language (read when shown, so a language switch applies). */
export const CAT_LABEL = new Proxy(CAT_NAMES, { get: (a, k) => (typeof k === 'string' && /^\d+$/.test(k) ? tx(a[+k]) : Reflect.get(a, k)) })
export const category = (w: number) => (Number.isFinite(w) ? CAT_BOUNDS.filter((b) => w >= b).length : -1)

/** Map legends: the same stops the engine uses to colour the layers (analysis_api.py). */
export const LEGENDS = {
  wbgt: { label: 'WBGT', unit: '°C', stops: [[20, '#2b83ba'], [25.6, '#86c97a'], [27.8, '#f2d33a'], [29.5, '#f28c28'], [31.1, '#d7301f'], [32.2, '#8e1a7a'], [34, '#3f0a45']] },
  utci: { label: 'UTCI', unit: '°C', stops: [[18, '#2b83ba'], [26, '#86c97a'], [32, '#f2d33a'], [38, '#d7301f'], [46, '#8e1a7a'], [50, '#3f0a45']] },
  twl: { label: 'TWL (Thermal Work Limit)', unit: 'W/m²', stops: [[60, '#5b1660'], [100, '#d7301f'], [115, '#f28c28'], [140, '#86c97a'], [300, '#86c97a']] },
  tmrt: { label: 'Radiant temperature', unit: '°C', stops: [[30, '#1e3fd8'], [38, '#1f8ef0'], [45, '#22c3a6'], [52, '#7ed321'], [58, '#f5d623'], [64, '#f7931e'], [70, '#e02020']] },
  shade: { label: 'Shade', unit: '', stops: [[0, '#1e1e1e'], [1, '#1e1e1e']] },
  sun: { label: 'Sun on the ground', unit: 'W/m²', stops: [[0, '#262a3c'], [150, '#46507d'], [400, '#967896'], [650, '#eb8c46'], [900, '#fcd23c'], [1050, '#fff5aa']] },
} as const

/** The one colour scale of a value, shared by the map legend, the 3D legend and the 3D bars: class edges = the inner
 * LEGENDS stops, each class coloured with the middle of its two stops (the map's own gradient). */
export function bands(field: keyof typeof LEGENDS): { bounds: number[]; colors: string[] } {
  if (field === 'twl') return { bounds: TWL_BOUNDS, colors: TWL_COLOR }   // the three ADOSH zones (low TWL = high risk)
  const st = LEGENDS[field].stops as unknown as [number, string][]
  const rgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16))
  const mid = (a: string, b: string) => '#' + rgb(a).map((v, i) => Math.round((v + rgb(b)[i]) / 2).toString(16).padStart(2, '0')).join('')
  return { bounds: st.slice(1, -1).map(([v]) => v), colors: st.slice(0, -1).map(([, col], i) => mid(col, st[i + 1][1])) }
}

/** Abu Dhabi ADOSH-SF TWL zones (W/m²): below 115 high risk, 115-140 medium, from 140 low. Low TWL = dangerous. */
export const TWL_BOUNDS = [115, 140]
export const TWL_COLOR = ['#d7301f', '#f28c28', '#86c97a']
export const TWL_ZONE = ['High-risk zone', 'Medium-risk zone', 'Low-risk zone']

/** NIOSH advice in plain words and litres (also rewrites the older "40/20 work/rest ..., 0.75 qt water per hour" texts). */
export const QT_L = 0.946
export function plainAdvice(workRest: string, qt: number | null): string {
  if (workRest === 'Normal' || qt == null) return tx('normal breaks and water')
  const [w, r] = workRest.split('/'), l = (qt * QT_L).toFixed(1)
  return workRest === 'Unlimited' ? tx('no forced breaks; drink {l} L of water per hour', { l })
    : tx('work {w} min, rest {r} min each hour; drink {l} L of water per hour', { w, r, l })
}

/** Short explanations shown with the map's ⓘ: what each field is, its scale and what the dashboard uses it for. */
export function fieldInfo(f: 'wbgt' | 'utci' | 'twl' | 'tmrt' | 'shade' | 'sun'): { title: string; what: string; bands?: [string, string, string][]; use: string } {
  const info = {
    wbgt: {
      title: tx('WBGT: heat risk for work'),
      what: tx('Wet-bulb globe temperature combines air temperature, humidity, wind and the heat from sun and hot surfaces. It is the index the NIOSH work/rest and water rules use.'),
      bands: CAT_NAMES.map((_, i): [string, string, string] => [CAT_LABEL[i], i === 0 ? tx('below {v} °C', { v: CAT_BOUNDS[0] }) : i < CAT_BOUNDS.length ? `${CAT_BOUNDS[i - 1]}–${CAT_BOUNDS[i]} °C` : tx('from {v} °C', { v: CAT_BOUNDS[i - 1] }), CAT_COLOR[i]]),
      use: tx('Alerts, zones, work/rest and water advice are based on it.'),
    },
    utci: {
      title: tx('UTCI: how hot it feels'),
      what: tx('Universal Thermal Climate Index: a "feels-like" temperature from a model of the human body, with air temperature, humidity, wind and the heat from sun and surfaces.'),
      bands: [[tx('No heat stress'), tx('below {v} °C', { v: 26 }), '#86c97a'], [tx('Moderate'), '26–32 °C', '#f2d33a'], [tx('Strong'), '32–38 °C', '#f28c28'],
              [tx('Very strong'), '38–46 °C', '#d7301f'], [tx('Extreme'), tx('from {v} °C', { v: 46 }), '#8e1a7a']] as [string, string, string][],
      use: tx('Shows where people feel the heat most (sun vs. shade). Uses the 10 m wind, so it reads a little low; alerts use WBGT.'),
    },
    twl: {
      title: tx('TWL: Thermal Work Limit (Abu Dhabi)'),
      what: tx('The highest work rate (W/m² of skin) a hydrated, acclimatized worker can keep up without the body overheating, from air temperature, humidity, wind at 1.1 m and the radiant heat at each spot (Brake & Bates 2002). The lower the TWL, the more dangerous. Map for light work clothes.'),
      bands: [[tx('High-risk zone'), tx('below {v} W/m²', { v: 115 }), TWL_COLOR[0]], [tx('Medium-risk zone'), '115–140 W/m²', TWL_COLOR[1]], [tx('Low-risk zone'), tx('from {v} W/m²', { v: 140 }), TWL_COLOR[2]]] as [string, string, string][],
      use: tx('Abu Dhabi ADOSH-SF Safety in the Heat (2024): the zone sets work/rest and water. Shown only on sites with the Abu Dhabi heat rules.'),
    },
    tmrt: {
      title: tx('Radiant temperature (Tmrt)'),
      what: tx('The heat a person absorbs from the sun and from hot ground and walls, computed by SOLWEIG. In the sun on asphalt it often reaches 60–75 °C; in shade 35–45 °C.'),
      use: tx('The main thing shade sails and cool surfaces change; it drives the differences in WBGT and UTCI across the site.'),
    },
    shade: {
      title: tx('Shade'),
      what: tx('Dark = in shade from buildings, trees or added sails at this hour; clear = in the sun (SOLWEIG).'),
      use: tx('Where rest points and work can move during the hottest hours.'),
    },
    sun: {
      title: tx('Sun on the ground (W/m²)'),
      what: tx('Sunlight reaching each spot at this hour, direct and diffuse, after shade from buildings, trees and sails (SOLWEIG). Full summer sun is 800–1000 W/m²; shade is below 200.'),
      use: tx('Shows solar exposure through the day: where shade helps most and when.'),
    },
  }
  return info[f]
}

/** Worker instruction colours: normal work (green), slow down (yellow), stop and rest (orange), emergency (red, shown
 * with an alarm sign). Fill and text on it. */
export const LEVEL_COLOR = ['#86c97a', '#f2d33a', '#f28c28', '#d7301f']
export const LEVEL_INK = ['#16222d', '#16222d', '#16222d', '#ffffff']
