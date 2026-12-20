import { useEffect, useRef, useState } from 'react'
import type { WorkerRow } from './api'
import { deviceMessage } from './Assessment'
import { isLang, t as tr, wdir, type WorkerLang } from './i18n'
import { useT } from './lang'
import { hhmm } from './WorkerPages'

/** The SOLGUARD watch: the user's photo (public/brand/solguard-watch.png, from "Rugged SOLGUARD Smartwatch Showcase")
 * with the message drawn on its black screen, in the photo's style: the shield at the top, big pictures that say the
 * instruction without reading, one short line in the worker's language, and the light bar at the bottom in the
 * instruction's colour. A new instruction makes the band buzz once; the big side button reads it aloud. */
const PHOTO = '/brand/solguard-watch.png'
const RATIO = 990 / 584                                               // photo height / width
const SCREEN = { left: '18.5%', right: '17.8%', top: '19.2%', bottom: '33.3%' }   // the black glass in the photo
const SIDE_BTN = { left: '91.6%', width: '6%', top: '30.5%', height: '24%' }        // the big button on the right of the case

/** Pictures for each instruction, read left to right (a worker who cannot read follows the pictures). */
export const PICTO: Record<string, string[]> = {
  stop_rest: ['🛑', '🌳', '💧'], stop_zone: ['🛑', '☀️', '🌳'], rest_owed: ['🚶', '🌳', '⏱️'], move_cool: ['☀️', '➡️', '🌳'],
  extend: ['🌳', '⏳'], body_check: ['🌳', '⏳'], emergency: ['🆘', '📞'], urgent_cool: ['🆘', '🌳', '💧'],
  ban: ['⛔', '☀️', '🏠'], no_more_hot_work: ['⛔', '☀️'], hot_work_left: ['☀️', '⏱️'], slow_down: ['🐢', '💧'],
  check_band: ['⌚', '🔧'], find_worker: ['📍', '👀'], back_to_work: ['✅', '👷'], normal: ['👷', '💧'],
}
const TONE = ['#22c55e', '#facc15', '#f97316', '#ef4444']
const VOICE: Record<string, string> = { en: 'en', ar: 'ar', fr: 'fr', es: 'es', hi: 'hi', ur: 'ur', bn: 'bn', ne: 'ne', ml: 'ml', tl: 'fil' }

/** Reads the message aloud with the browser's voice for the worker's language (the real band plays recorded clips).
 * Never falls back to another language: no voice, no sound. */
function speak(text: string, dl: WorkerLang): boolean {
  const s = typeof window !== 'undefined' ? window.speechSynthesis : undefined
  if (!s) return false
  const code = VOICE[dl] ?? 'en'
  const voices = s.getVoices()
  const voice = voices.find((v) => v.lang.toLowerCase().startsWith(code)) ?? (dl === 'tl' ? voices.find((v) => v.lang.toLowerCase().startsWith('tl')) : undefined)
  if (!voice) return false
  s.cancel()
  const u = new SpeechSynthesisUtterance(text)
  u.voice = voice
  u.lang = voice.lang
  u.rate = 0.9
  s.speak(u)
  return true
}

export function WatchFace({ w, dl, width = 300 }: { w: WorkerRow; dl: WorkerLang; width?: number; vitals?: { hr?: number | null; skin?: number | null } | null }) {
  const { t } = useT()
  const L = isLang(dl) ? dl : 'en'
  const lv = Math.min(3, w.level)
  const i = w.plan?.instruction
  const c = w.plan?.compliance
  const onBreak = c?.state === 'on_break'
  const tone = onBreak ? TONE[0] : TONE[lv]
  const full = deviceMessage(w, dl) ?? tr(L, `level.${lv}`)
  const text = full.replace(/^\p{Extended_Pictographic}️?\s*/u, '')
  const left = onBreak && c?.restNeed ? Math.max(0, c.restNeed - (c.restDone ?? 0)) : null
  const pics = onBreak ? ['🌳', '⏳'] : PICTO[i?.what ?? ''] ?? (lv >= 2 ? ['🛑', '🌳'] : lv === 1 ? ['🐢', '💧'] : ['👷', '💧'])
  const k = width / 300
  const px = (n: number) => `${n * k}px`

  // one buzz when the instruction changes (not when the page opens or another worker is picked)
  const key = `${w.id}|${i?.what ?? ''}|${i?.params?.m ?? ''}`
  const prev = useRef<string | null>(null)
  const [buzz, setBuzz] = useState(false)
  useEffect(() => {
    const same = prev.current !== null && prev.current.split('|')[0] === w.id
    const changed = same && prev.current !== key
    prev.current = key
    if (!changed) return
    setBuzz(true)
    const id = window.setTimeout(() => setBuzz(false), 2500)
    return () => window.clearTimeout(id)
  }, [key, w.id])

  const [said, setSaid] = useState<'' | 'playing' | 'novoice'>('')
  useEffect(() => () => { window.speechSynthesis?.cancel() }, [])
  const listen = () => {
    const ok = speak(text, dl)
    setSaid(ok ? 'playing' : 'novoice')
    window.setTimeout(() => setSaid(''), ok ? 4000 : 6000)
  }

  return (
    <div className="grid justify-items-center gap-1.5">
      <div className={`relative select-none ${buzz ? 'sg-buzz' : ''}`} style={{ width, height: width * RATIO }} aria-label={text}>
        <img src={PHOTO} alt={t('SOLGUARD wristband')} className="absolute inset-0 h-full w-full" draggable={false} />
        <div className="absolute flex flex-col items-center overflow-hidden bg-black text-white"
          style={{ ...SCREEN, borderRadius: px(30), padding: `${px(10)} ${px(10)} ${px(8)}`, gap: px(6) }}>
          <div className="flex w-full flex-none items-center justify-between text-white/70" style={{ fontSize: px(10) }} dir="ltr">
            <span>{w.last ? hhmm(w.last) : ''}</span>
            <img src="/brand/solguard-shield.png" alt="" style={{ height: px(22) }} draggable={false} />
            <span>{w.battery != null ? `${Math.round(w.battery)}%` : ''}</span>
          </div>
          <div className="flex flex-none items-center justify-center" style={{ gap: px(4), fontSize: px(30), lineHeight: 1 }} aria-hidden dir="ltr">
            {pics.map((p, n) => <span key={n} className="flex items-center" style={{ gap: px(4) }}>{n > 0 && <span style={{ fontSize: px(12), color: 'rgba(255,255,255,.45)' }}>›</span>}{p}</span>)}
          </div>
          {left != null && <b className="flex-none" style={{ fontSize: px(22), color: tone, lineHeight: 1 }} dir="ltr">{left} min</b>}
          <p className="m-0 min-h-0 flex-1 overflow-hidden text-center font-semibold leading-snug"
            style={{ fontSize: px(11.5), display: '-webkit-box', WebkitLineClamp: left != null ? 2 : 4, WebkitBoxOrient: 'vertical' }}
            dir={wdir(dl)}>{text}</p>
          <span className="flex-none rounded-full" style={{ width: px(56), height: px(7), background: tone, boxShadow: `0 0 ${px(10)} ${tone}` }} aria-hidden />
        </div>
        {buzz && <span className="absolute rounded-full bg-black/70 font-bold text-white" style={{ right: px(-4), top: px(4), padding: `${px(2)} ${px(8)}`, fontSize: px(13) }}>📳</span>}
        <button type="button" onClick={listen} title={t('Press to hear the instruction')} aria-label={t('Press to hear the instruction')}
          className="absolute cursor-pointer rounded-md border-0 bg-transparent p-0 hover:bg-white/20 focus-visible:bg-white/25"
          style={SIDE_BTN} />
      </div>
      <span className="text-center text-cap text-mute">
        {said === 'playing' ? `🔊 ${t('Playing…')}` : said === 'novoice' ? `🔇 ${t('No voice for this language in this browser: the wristband plays a recorded message.')}` : `🔊 ${t('Press the side button to hear it')}`}
      </span>
    </div>
  )
}
