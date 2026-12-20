import { ShieldCheck } from 'lucide-react'
import { Line, LineChart, ReferenceLine, ResponsiveContainer, XAxis, YAxis } from 'recharts'
import { MedicalSignIn } from './account'
import { useT } from './lang'

/** Health values are for medical staff only. For anyone else a chart is drawn from a made-up curve (no worker values reach
 * this browser), blurred, with a medical staff sign-in on top. */
const PLACEHOLDER = Array.from({ length: 40 }, (_, i) => ({ x: i, a: 37.2 + 0.018 * i + 0.05 * Math.sin(i / 3), b: i > 8 ? 37.25 + 0.018 * i + 0.07 * Math.sin(i / 2.5) : null }))

export function LockedChart({ note, height = 300, two = false }: { note: string; height?: number; two?: boolean }) {
  return (
    <div className="relative" style={{ minHeight: height }}>
      <div aria-hidden className="pointer-events-none select-none opacity-70 blur-[5px]">
        <ResponsiveContainer width="100%" height={height}>
          <LineChart data={PLACEHOLDER} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
            <XAxis dataKey="x" hide /><YAxis domain={[36.5, 39.5]} hide />
            <ReferenceLine y={38.5} stroke="#ef4444" strokeDasharray="4 3" />
            <Line dataKey="a" stroke="#38bdf8" strokeWidth={2.5} dot={false} isAnimationActive={false} />
            {two && <Line dataKey="b" stroke="#8b5cf6" strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} />}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <MedicalOverlay note={note} />
    </div>
  )
}

/** The "medical staff only" message and sign-in, centred over blurred content. */
export function MedicalOverlay({ note }: { note: string }) {
  const { t } = useT()
  return (
    <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 p-3 text-center">
      <p className="m-0 flex items-center gap-1.5 text-body font-semibold"><ShieldCheck size={16} />{t('Medical staff only')}</p>
      <p className="m-0 max-w-[420px] text-cap text-mute">{note}</p>
      <MedicalSignIn />
    </div>
  )
}

/** A table cell whose value is hidden: a blurred dummy (not the real value, which never reaches this browser). */
export const BlurCell = ({ w = 3 }: { w?: number }) => <span aria-label="hidden" className="select-none text-mute blur-[4px]">{'8'.repeat(w)}</span>
