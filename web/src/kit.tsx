import { useEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { ArrowDown, ArrowUp, ChevronRight, Info as InfoIcon, X, CircleAlert } from 'lucide-react'
import type { WorkerRow } from './api'
import { useT } from './lang'
import { Avatar } from './WorkerPages'

/** The redesign's building blocks (Desktop/Project/dashbord.pdf): cards, number tiles, tables. Tailwind classes on the
 * theme variables of index.css, so light and dark both work. */
export const RED = '#ef4444', ORANGE = '#f59e0b', BLUE = '#3b82f6', SKY = '#38bdf8', GREEN = '#22c55e', VIOLET = '#a855f7', PINK = '#ec4899'
export const lvColor = (l: number) => (l >= 3 ? RED : l === 2 ? '#f97316' : l === 1 ? ORANGE : GREEN)
/** Text colour for a solid coloured label: white or near-black, whichever reads better (WCAG contrast), so amber and
 * orange labels are not white-on-orange (2.8:1) but dark-on-orange (above 4.5:1). */
export function onColor(hex: string): string {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim())
  if (!m) return '#fff'
  const n = parseInt(m[1], 16)
  const lin = (c: number) => { const v = c / 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4 }
  const L = 0.2126 * lin(n >> 16) + 0.7152 * lin((n >> 8) & 255) + 0.0722 * lin(n & 255)
  return (1.05 / (L + 0.05)) >= ((L + 0.05) / (0.0137 + 0.05)) ? '#fff' : '#111827'
}
export const card = 'min-w-0 rounded-xl border border-solid border-line bg-card shadow-card'

export function Card({ title, icon, extra, className = '', bodyClass = '', children, tone }: {
  title: ReactNode; icon: ReactNode; extra?: ReactNode; className?: string; bodyClass?: string; children: ReactNode; tone?: string
}) {
  return (
    <section className={`${card} flex flex-col px-3.5 pb-3 pt-2.5 ${className}`}>
      <header className="mb-2 flex min-h-[26px] items-center gap-2">
        <span className="flex" style={{ color: tone ?? 'var(--sky)' }}>{icon}</span>
        <b className="text-title font-semibold" style={tone ? { color: tone } : undefined}>{title}</b>
        <span className="flex-1" />{extra}
      </header>
      <div className={`min-h-0 flex-1 ${bodyClass}`}>{children}</div>
    </section>
  )
}

export function ViewAll({ onClick, label }: { onClick: () => void; label?: string }) {
  const { t } = useT()
  return <button onClick={onClick} className="flex items-center gap-0.5 border-0 bg-transparent p-0 text-meta font-semibold text-sky">{label ?? t('View all')}<ChevronRight size={14} /></button>
}

export const Empty = ({ children }: { children: ReactNode }) => <p className="m-0 text-body text-mute">{children}</p>

/** The CSS --ease-out curve, cubic-bezier(0.23, 1, 0.32, 1), solved for x (Newton's method), so numbers move like the rest. */
function easeOut(x: number): number {
  const [x1, y1, x2, y2] = [0.23, 1, 0.32, 1]
  const bx = (t: number) => 3 * x1 * t * (1 - t) ** 2 + 3 * x2 * t * t * (1 - t) + t ** 3
  const by = (t: number) => 3 * y1 * t * (1 - t) ** 2 + 3 * y2 * t * t * (1 - t) + t ** 3
  const dx = (t: number) => 3 * x1 * (1 - t) ** 2 + 6 * (x2 - x1) * t * (1 - t) + 3 * (1 - x2) * t * t
  let t = x
  for (let i = 0; i < 6; i++) { const d = dx(t); if (Math.abs(d) < 1e-6) break; t = Math.min(1, Math.max(0, t - (bx(t) - x) / d)) }
  return by(t)
}

/** A number that counts up to its new value (240 ms, the --ease-out curve), so a change is seen; text values show as they are. */
export function useCountUp(v: ReactNode): ReactNode {
  const [shown, setShown] = useState(v)
  const from = useRef<number | null>(typeof v === 'number' ? v : null)
  useEffect(() => {
    if (typeof v !== 'number' || window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) { setShown(v); from.current = typeof v === 'number' ? v : null; return }
    const a = from.current ?? 0, b = v, t0 = performance.now(), dec = Number.isInteger(b) ? 0 : 1
    let raf = 0
    const step = (t: number) => {
      const k = Math.min(1, (t - t0) / 240), e = easeOut(k)
      setShown(+(a + (b - a) * e).toFixed(dec))
      if (k < 1) raf = requestAnimationFrame(step); else from.current = b
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [v])
  return shown
}

/** A number tile: status colour on its edge first, then the number, then one short label. */
export function Kpi({ icon, color, label, value, unit, delta, sub, tone }: { icon: ReactNode; color: string; label: string; value: ReactNode; unit?: string; delta?: ReactNode; sub?: ReactNode; tone?: string }) {
  const shown = useCountUp(value)
  return (
    <div className={`${card} relative flex h-[68px] items-center gap-3.5 px-4`} style={tone ? { borderColor: `${tone}66` } : undefined}>
      <span className="grid h-9 w-9 flex-none place-items-center rounded-lg" style={{ color: tone ?? color, background: `${tone ?? color}1f` }}>{icon}</span>
      <div className="grid min-w-0">
        <span className="truncate text-body text-mute">{label}</span>
        <span className="flex items-baseline gap-2 whitespace-nowrap">
          <b className="text-num font-bold leading-tight [font-stretch:88%]" style={tone ? { color: tone } : undefined}>{shown}{unit && <span className="text-title">{unit}</span>}</b>
          {delta}
        </span>
        {sub && <span className="truncate text-cap text-mute">{sub}</span>}
      </div>
    </div>
  )
}

/** The explanation, out of the way: an (i) that opens it in a small panel. */
export function Info({ children, label, bang }: { children: ReactNode; label?: string; bang?: boolean }) {   // bang: a (!) instead of (i)
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null)   // fixed: never clipped by a scrolling column
  const open = pos !== null
  const box = useRef<HTMLSpanElement>(null)
  const pop = useRef<HTMLSpanElement>(null)   // the panel lives in <body> (a moving page frame would shift a fixed panel)
  const inside = (n: EventTarget | null) => !!(box.current?.contains(n as Node) || pop.current?.contains(n as Node))
  const place = () => {
    const r = box.current!.getBoundingClientRect(), w = Math.min(360, window.innerWidth * 0.8), rtl = document.documentElement.dir === 'rtl'
    const left = Math.max(8, Math.min(window.innerWidth - w - 8, rtl ? r.left : r.right - w))
    setPos({ top: Math.min(r.bottom + 6, window.innerHeight - 120), left })
  }
  useEffect(() => {
    if (!open) return
    const out = (e: MouseEvent) => { if (!inside(e.target)) setPos(null) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setPos(null) }
    const away = (e: Event) => { if (!inside(e.target)) setPos(null) }   // scrolling the panel itself keeps it open
    document.addEventListener('mousedown', out); document.addEventListener('keydown', esc)
    window.addEventListener('resize', away); window.addEventListener('scroll', away, true)
    return () => { document.removeEventListener('mousedown', out); document.removeEventListener('keydown', esc); window.removeEventListener('resize', away); window.removeEventListener('scroll', away, true) }
  }, [open])
  return (
    <span ref={box} className="relative inline-flex">
      <button type="button" aria-expanded={open} aria-label={label ?? 'Info'} onClick={() => (open ? setPos(null) : place())}
        className="grid h-6 w-6 place-items-center rounded-full border-0 bg-transparent p-0 text-mute hover:bg-card2 hover:text-ink">{bang ? <CircleAlert size={14} /> : <InfoIcon size={15} />}</button>
      {open && createPortal(
        <span ref={pop} role="dialog" className={`${card} sg-pop fixed z-[2000] grid w-[min(360px,80vw)] gap-1.5 p-3 text-start text-body font-normal leading-snug text-ink shadow-[0_12px_32px_rgba(0,0,0,.25)]`}
          style={{ top: pos.top, left: pos.left, maxHeight: `calc(100vh - ${pos.top + 8}px)`, overflowY: 'auto' }}>
          <button type="button" onClick={() => setPos(null)} aria-label="Close" className="absolute end-1.5 top-1.5 grid h-6 w-6 place-items-center border-0 bg-transparent p-0 text-mute"><X size={14} /></button>
          {children}
        </span>, document.body,
      )}
    </span>
  )
}

/** A page's top line: what it is about in a few words, the explanation behind (i), the page's actions on the right. */
export function PageBar({ icon, color, title, info, actions }: { icon?: ReactNode; color?: string; title: ReactNode; info?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="flex min-h-[40px] flex-wrap items-center gap-2.5">
      {icon && <span className="grid h-8 w-8 flex-none place-items-center rounded-lg" style={{ color, background: `${color}1f` }}>{icon}</span>}
      <b className="min-w-0 text-title font-semibold">{title}</b>
      {info && <Info>{info}</Info>}
      <span className="flex-1" />
      {actions}
    </div>
  )
}

/** A grey shape where content is loading. */
export const Skeleton = ({ h = 68, className = '' }: { h?: number; className?: string }) => <div className={`sg-skel ${className}`} style={{ height: h }} aria-hidden />

export const Delta = ({ v, unit = '', hot }: { v: number; unit?: string; hot?: boolean }) => (
  v === 0 ? null : <span className="inline-flex items-center gap-0.5 text-body font-semibold" style={{ color: hot && v > 0 ? ORANGE : GREEN }}>{v > 0 ? <ArrowUp size={12} aria-hidden /> : <ArrowDown size={12} aria-hidden />}{v > 0 ? '+' : ''}{Number.isInteger(v) ? v : v.toFixed(1)}{unit}</span>
)

/** A coloured pill: an instruction, a status, a category. */
export const Pill = ({ c, children, solid = true }: { c: string; children: ReactNode; solid?: boolean }) => (
  <span className="inline-block max-w-full truncate rounded-md px-2 py-0.5 text-cap font-bold" style={solid ? { background: c, color: onColor(c) } : { background: `${c}22`, color: c, border: `1px solid ${c}66` }}>{children}</span>
)

/** What an agent page is about: the question in one line; who does the job and what goes in and out behind (i). */
export function Intro({ icon, color, question, who, inputs, outputs }: { icon: ReactNode; color: string; question: string; who: string; inputs: string; outputs: string }) {
  const { t } = useT()
  return (
    <PageBar icon={icon} color={color} title={question} info={<>
      <span className="text-mute">{who}</span>
      <span><b className="text-sky">{t('What goes in')}</b><br />{inputs}</span>
      <span><b className="text-good">{t('What comes out')}</b><br />{outputs}</span>
    </>} />
  )
}

const ALIGN = { start: 'text-start', end: 'text-end', center: 'text-center' } as const

export type Col<T> = { key: string; label: string; cell: (r: T) => ReactNode; align?: 'start' | 'end' | 'center'; width?: string }

/** A table of workers: one row each, click to see the details on the right. */
export function WorkerTable<T extends { id: string }>({ aid, rows, cols, worker, sel, onSel, empty }: {
  aid: string; rows: T[]; cols: Col<T>[]; worker: (r: T) => WorkerRow | undefined; sel: string | null; onSel: (id: string) => void; empty: string
}) {
  const { t } = useT()
  if (!rows.length) return <Empty>{empty}</Empty>
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-body">
        <thead>
          <tr className="text-start text-meta text-mute">
            <th className="border-0 border-b border-solid border-line px-2 py-1.5 text-start font-semibold">{t('Worker')}</th>
            {cols.map((c) => <th key={c.key} className={`border-0 border-b border-solid border-line px-2 py-1.5 font-semibold ${ALIGN[c.align ?? 'start']}`} style={c.width ? { width: c.width } : undefined}>{c.label}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const w = worker(r)
            const on = sel === r.id
            return (
              <tr key={r.id} onClick={() => onSel(r.id)} aria-selected={on}
                className={`cursor-pointer ${on ? 'bg-accent/15' : 'hover:bg-card2'}`}>
                <td className="border-0 border-b border-solid border-line px-2 py-1.5">
                  <span className="flex items-center gap-2">
                    <Avatar aid={aid} m={{ id: r.id, name: w?.name, photo: w?.photo }} level={w?.level ?? null} cls="!h-7 !w-7 !text-cap flex-none" />
                    <span className="grid leading-tight"><b className="font-semibold">{w?.name ?? r.id}</b><small className="text-cap text-mute">{r.id}</small></span>
                  </span>
                </td>
                {cols.map((c) => <td key={c.key} dir="auto" className={`border-0 border-b border-solid border-line px-2 py-1.5 ${ALIGN[c.align ?? 'start']}`}>{c.cell(r)}</td>)}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

/** A label and its value on a detail card. */
export const Field = ({ label, children }: { label: string; children: ReactNode }) => (
  <div className="flex items-baseline justify-between gap-3 border-0 border-b border-dashed border-line py-1.5 text-body">
    <span className="text-mute">{label}</span><span dir="auto" className="text-end font-semibold">{children}</span>
  </div>
)

/** A bar that fills to a share, e.g. cool rest done of rest needed. */
export const Bar = ({ v, of, c }: { v: number; of: number; c: string }) => (
  <span className="block h-2 w-full overflow-hidden rounded-full bg-card2"><i className="block h-full rounded-full" style={{ width: `${of > 0 ? Math.min(100, (100 * v) / of) : 0}%`, background: c }} /></span>
)
