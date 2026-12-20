import { useCallback, useEffect, useRef, useState } from 'react'
import { api, type Measures, type Workers } from './api'

/** State kept in localStorage (a remembered choice); falls back to the default in private mode or on bad values. */
export function useStoredState<T extends string>(key: string, init: T, valid: (x: unknown) => x is T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => { try { const s = localStorage.getItem(key); return valid(s) ? s : init } catch { return init } })
  const set = useCallback((x: T) => { setV(x); try { localStorage.setItem(key, x) } catch { /* private mode */ } }, [key])
  return [v, set]
}

/** Calls fn every ms (null = paused), always the latest fn; also once when the page becomes visible again. */
export function useInterval(fn: () => void, ms: number | null) {
  const saved = useRef(fn)
  useEffect(() => { saved.current = fn })
  useEffect(() => {
    if (ms == null) return
    const id = setInterval(() => saved.current(), ms)
    const wake = () => { if (document.visibilityState === 'visible') saved.current() }
    document.addEventListener('visibilitychange', wake)
    return () => { clearInterval(id); document.removeEventListener('visibilitychange', wake) }
  }, [ms])
}

/** The current time, re-read every ms (for "updated n s ago"); use it in small components so only they re-render. */
export function useNow(ms = 5000) {
  const [now, setNow] = useState(() => Date.now())
  useInterval(() => setNow(Date.now()), ms)
  return now
}

/** One site's crew data: worker levels (with measurements in the health & safety view), live status and measures.
 * Only the newest answer is kept (switching site or view fast never shows an older response), the previous data stays
 * on screen while the next loads (no flicker), and live data refreshes by itself: every 5 s while waiting for the first
 * readings, then every 30 s so "No signal" appears even when nothing arrives. */
export function useCrew(aid: string, health: boolean, forecast = false) {
  const [data, setData] = useState<Workers | null | undefined>(undefined)
  const [live, setLive] = useState<boolean | null>(null)
  const [measures, setMeasures] = useState<Measures | null>(null)
  const seq = useRef(0)
  const site = useRef(aid)

  const reload = useCallback(async () => {
    const n = ++seq.current
    const [w, l, m] = await Promise.all([
      api.workers(aid, health, forecast).catch(() => null),
      api.liveStatus(aid).then((x) => x.active, () => null),
      api.measures(aid).catch(() => null),
    ])
    if (n !== seq.current) return  // a newer request was started meanwhile
    setData(w); setLive(l); setMeasures(m)
  }, [aid, health, forecast])

  useEffect(() => {
    if (site.current !== aid) { site.current = aid; setData(undefined); setMeasures(null) }  // another site: start clean
    reload()
  }, [aid, reload])
  useInterval(reload, live ? (data ? 30000 : 5000) : null)

  return { data, live, measures, reload, setData, setLive, setMeasures }
}

/** A WebSocket that stays connected (reconnects after 2, 4, 8… s, at most 30 s) and hands each JSON message to onMessage.
 * Returns whether it is open now. */
export function useLiveFeed(url: string | null, onMessage: (m: unknown) => void) {
  const [open, setOpen] = useState(false)
  const handler = useRef(onMessage)
  useEffect(() => { handler.current = onMessage })
  useEffect(() => {
    if (!url) return
    let ws: WebSocket | null = null, timer: ReturnType<typeof setTimeout> | undefined, tries = 0, stopped = false
    const connect = () => {
      ws = new WebSocket(url)
      ws.onopen = () => { tries = 0; setOpen(true) }
      ws.onmessage = (e) => { try { handler.current(JSON.parse(e.data)) } catch { /* not JSON */ } }
      ws.onclose = () => {
        setOpen(false)
        if (!stopped) timer = setTimeout(connect, Math.min(30000, 2000 * 2 ** tries++))
      }
    }
    connect()
    return () => { stopped = true; clearTimeout(timer); ws?.close() }
  }, [url])
  return open
}
