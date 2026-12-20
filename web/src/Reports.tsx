import { FileText } from 'lucide-react'
import type { Analysis } from './api'
import { useCrew } from './hooks'
import { useT } from './lang'
import { MeasuresView } from './WorkerBoard'

/** Reports: the day's safety and productivity measures for the site (crew level, no health data), downloadable as a
 * CSV that opens in Excel. */
export function ReportsPage({ a }: { a: Analysis }) {
  const { t } = useT()
  const { data, measures } = useCrew(a.id, false)
  return (
    <div className="board sg-enter">
      <section className="b-card">
        <h2 className="flex items-center gap-1.5"><FileText size={18} />{t('Report of the day')} <span className="muted small">{data?.day ?? a.date}</span></h2>
        {data === undefined ? <p className="muted">{t('Loading…')}</p>
          : measures ? <MeasuresView m={measures} site={a.name} day={data?.day ?? a.date} />
          : <p className="muted">{t('No wristband data yet today: the report fills in as readings arrive.')}</p>}
      </section>
    </div>
  )
}
