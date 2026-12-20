import { useEffect, useState } from 'react'
import type { Analysis, NowResult } from './api'
import { useT } from './lang'

interface Props {
  analysis: Analysis; hourIdx: number; setHourIdx: (k: number) => void
  live?: NowResult | null; liveRunning?: boolean; liveOn?: boolean; setLiveOn?: (on: boolean) => void
}

/** Hour player inside the map (bottom): play/pause, the hour, the live simulation and the hour's weather. What the map
 * shows and its colour scale are in the map's layer panel and legend (MapLayers). */
export function Timeline({ analysis, hourIdx, setHourIdx, live, liveRunning, liveOn, setLiveOn }: Props) {
  const { t } = useT()
  const [playing, setPlaying] = useState(false)
  const n = analysis.times.length
  useEffect(() => {
    if (!playing) return
    const t = setInterval(() => setHourIdx((hourIdx + 1) % n), 900)
    return () => clearInterval(t)
  }, [playing, hourIdx, n, setHourIdx])
  const h = analysis.hours[hourIdx]
  return (
    <div className="timeline in-map">
      <button className="play" onClick={() => (setLiveOn?.(false), setPlaying(!playing))} aria-label={playing ? t('Pause') : t('Play the day')}>{playing ? '❚❚' : '▶'}</button>
      <b className="hour">{liveOn && live ? live.time.slice(11, 16) : analysis.times[hourIdx].slice(11, 16)}</b>
      <input type="range" min={0} max={n - 1} value={hourIdx} className={liveOn ? 'dim' : ''} onChange={(e) => (setPlaying(false), setLiveOn?.(false), setHourIdx(+e.target.value))} aria-label={t('Hour of the day')} />
      {live && setLiveOn && (
        <button className={`live-btn${liveOn ? ' on' : ''}${liveRunning ? ' busy-sim' : ''}`} onClick={() => (setPlaying(false), setLiveOn(!liveOn))} aria-pressed={liveOn}
          title={t('Live simulation from the stations (SOLWEIG run at {t}, {s} s)', { t: live.ranAt.slice(11, 16), s: live.seconds })}>
          <span className="pulse on" /> {liveRunning ? t('Live · updating…') : t('Live {t}', { t: live.time.slice(11, 16) })}</button>
      )}
      <span className="wx">{liveOn && live
        ? <>{t('Measured')}: {[live.measured.ta != null && `${live.measured.ta} °C`, live.measured.rh != null && `${live.measured.rh} %`, live.measured.ghi != null && `${live.measured.ghi} W/m²`, live.measured.ws != null && `${live.measured.ws} m/s`].filter(Boolean).join(' · ')}</>
        : <>{t('Air {ta} °C · humidity {rh} % · sun {ghi} W/m² · wind {ws} m/s', { ta: h.ta.toFixed(0), rh: h.rh.toFixed(0), ghi: Math.round(h.ghi), ws: h.ws.toFixed(1) })}{h.fromStation ? ` ${t('(station)')}` : ''}</>}</span>
    </div>
  )
}
