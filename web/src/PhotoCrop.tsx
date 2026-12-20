import { useEffect, useRef, useState } from 'react'
import { Minus, Plus, RotateCcw } from 'lucide-react'
import { useT } from './lang'

const V = 240      // the round frame on screen (px)
const OUT = 320    // the saved photo (px): what the engine stores

/** Frame a worker photo: drag to move it, zoom in or out (slider, buttons, mouse wheel, pinch on a touch pad), then
 * keep the square inside the round frame as a 320 px JPEG. */
export function PhotoCrop({ src, onDone, onCancel }: { src: string; onDone: (f: File) => void; onCancel: () => void }) {
  const { t } = useT()
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [zoom, setZoom] = useState(1)
  const [off, setOff] = useState({ x: 0, y: 0 })
  const drag = useRef<{ x: number; y: number; ox: number; oy: number } | null>(null)
  const frame = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const i = new Image()
    i.onload = () => { setImg(i); setZoom(1); setOff({ x: 0, y: 0 }) }
    i.src = src
  }, [src])
  const base = img ? V / Math.min(img.naturalWidth, img.naturalHeight) : 1   // zoom 1: the photo just fills the frame
  const scale = base * zoom
  const w = (img?.naturalWidth ?? 0) * scale, h = (img?.naturalHeight ?? 0) * scale
  const clamp = (o: { x: number; y: number }, s = scale) => {   // the photo always covers the whole frame
    const mx = Math.max(0, ((img?.naturalWidth ?? 0) * s - V) / 2), my = Math.max(0, ((img?.naturalHeight ?? 0) * s - V) / 2)
    return { x: Math.min(mx, Math.max(-mx, o.x)), y: Math.min(my, Math.max(-my, o.y)) }
  }
  const setZ = (z: number) => {
    const nz = Math.min(5, Math.max(1, z))
    setZoom(nz)
    setOff((o) => clamp({ x: o.x * nz / zoom, y: o.y * nz / zoom }, base * nz))
  }
  useEffect(() => {   // mouse wheel / touch-pad pinch zooms (not the page)
    const el = frame.current
    if (!el) return
    const wheel = (e: WheelEvent) => { e.preventDefault(); setZ(zoom * Math.exp(-e.deltaY / 400)) }
    el.addEventListener('wheel', wheel, { passive: false })
    return () => el.removeEventListener('wheel', wheel)
  })
  const save = () => {
    if (!img) return
    const left = V / 2 - w / 2 + off.x, top = V / 2 - h / 2 + off.y
    const c = document.createElement('canvas')
    c.width = c.height = OUT
    c.getContext('2d')!.drawImage(img, -left / scale, -top / scale, V / scale, V / scale, 0, 0, OUT, OUT)
    c.toBlob((b) => b && onDone(new File([b], 'photo.jpg', { type: 'image/jpeg' })), 'image/jpeg', 0.9)
  }
  return (
    <div className="grid justify-items-center gap-2">
      <div ref={frame} className="relative cursor-grab touch-none select-none overflow-hidden rounded-full border-2 border-solid border-accent bg-card2 active:cursor-grabbing"
        style={{ width: V, height: V }} aria-label={t('Drag to move the photo')}
        onPointerDown={(e) => { (e.target as Element).setPointerCapture(e.pointerId); drag.current = { x: e.clientX, y: e.clientY, ox: off.x, oy: off.y } }}
        onPointerMove={(e) => { const d = drag.current; if (d) setOff(clamp({ x: d.ox + e.clientX - d.x, y: d.oy + e.clientY - d.y })) }}
        onPointerUp={() => { drag.current = null }} onPointerCancel={() => { drag.current = null }}>
        {img && <img src={src} alt="" draggable={false} className="pointer-events-none absolute max-w-none"
          style={{ width: w, height: h, left: V / 2 - w / 2 + off.x, top: V / 2 - h / 2 + off.y }} />}
      </div>
      <div className="flex w-full max-w-[260px] items-center gap-1.5">
        <button type="button" className="small" onClick={() => setZ(zoom / 1.2)} aria-label={t('Zoom out')} disabled={zoom <= 1}><Minus size={13} /></button>
        <input type="range" min={1} max={5} step={0.01} value={zoom} onChange={(e) => setZ(+e.target.value)} className="min-w-0 flex-1" aria-label={t('Zoom')} />
        <button type="button" className="small" onClick={() => setZ(zoom * 1.2)} aria-label={t('Zoom in')} disabled={zoom >= 5}><Plus size={13} /></button>
        <button type="button" className="small" onClick={() => { setZoom(1); setOff({ x: 0, y: 0 }) }} aria-label={t('Reset')} title={t('Reset')}><RotateCcw size={13} /></button>
      </div>
      <span className="text-cap text-mute">{t('Drag to move, zoom with the slider or the mouse wheel.')}</span>
      <span className="flex gap-1.5">
        <button type="button" className="small primary" onClick={save} disabled={!img}>{t('Use this photo')}</button>
        <button type="button" className="small" onClick={onCancel}>{t('Cancel')}</button>
      </span>
    </div>
  )
}
