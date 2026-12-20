import { Box, Map as MapIcon } from 'lucide-react'
import type { Field } from './api'
import { bands, CAT_LABEL, LEGENDS, TWL_ZONE } from './colors'
import { useT } from './lang'
import { card } from './kit'

/** Inside the Environmental Heat view: heat on the map or in 3D, and (on the map) the colour scale of the value shown
 * with its numbers; for WBGT also the NIOSH categories. The 3D view draws its own legend. */
export function HeatTools({ field, show3d, setShow3d, can3d }: { field: Field; show3d: boolean; setShow3d: (v: boolean) => void; can3d: boolean }) {
  const { t } = useT()
  const leg = LEGENDS[field]
  // one row per class of the shared scale (colors.ts bands), hottest on top: the same classes as the 3D view
  const { bounds, colors } = bands(field === 'shade' ? 'wbgt' : field)
  const all = colors.map((c, i) => ({ c, i, text: i === 0 ? `< ${bounds[0]}` : i === bounds.length ? `> ${bounds[i - 1]}` : `${bounds[i - 1]}–${bounds[i]}` }))
  const rows = field === 'twl' ? all : all.reverse()   // most dangerous on top: for TWL that is the LOWEST value
  return (
    <>
      <div className="seg absolute start-14 top-2.5 z-[1200] !m-0 bg-card shadow-card" role="tablist" aria-label={t('View')}>
        <button role="tab" aria-selected={!show3d} className={!show3d ? 'on' : ''} onClick={() => setShow3d(false)}><MapIcon size={14} className="me-1 inline align-[-2px]" />{t('Map')}</button>
        <button role="tab" aria-selected={show3d} className={show3d ? 'on' : ''} disabled={!can3d} onClick={() => setShow3d(true)}
          title={can3d ? '' : t('Heat in 3D needs a usable digital twin')}><Box size={14} className="me-1 inline align-[-2px]" />{t('Heat in 3D')}</button>
      </div>
      {!show3d && (
        <aside className={`${card} absolute end-2.5 top-2.5 z-[1100] grid gap-1.5 px-3 py-2.5 text-meta`} aria-label={t('Colour scale')} dir="ltr">
          <b className="text-body">{t(leg.label)}{leg.unit && ` (${leg.unit})`}</b>
          {field === 'shade' ? (
            <>
              <span className="flex items-center gap-1.5"><i className="inline-block h-3 w-3 rounded-sm" style={{ background: 'rgba(30,30,30,.65)' }} />{t('Shade')}</span>
              <span className="flex items-center gap-1.5"><i className="inline-block h-3 w-3 rounded-sm border border-solid border-line" />{t('Sun')}</span>
            </>
          ) : (
            <div className="grid gap-0.5">
              {rows.map((r) => (
                <span key={r.c} className="flex items-center gap-1.5 whitespace-nowrap">
                  <i className="inline-block h-3.5 w-4 flex-none rounded-sm" style={{ background: r.c }} />
                  <span>{r.text}</span>
                  {field === 'wbgt' && <small className="text-mute">{CAT_LABEL[r.i]}</small>}
                  {field === 'twl' && <small className="text-mute">{t(TWL_ZONE[r.i])}</small>}
                </span>
              ))}
            </div>
          )}
        </aside>
      )}
    </>
  )
}
