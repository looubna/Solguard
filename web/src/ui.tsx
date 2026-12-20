import { Component, useEffect, useState, type ReactNode } from 'react'
import { tx, useT } from './lang'

/** A delete button that asks once more in place ("Delete? Yes / Cancel"), so one slip never removes data. */
export function ConfirmButton({ label, ask, onYes, yes, className = 'small' }: { label: string; ask: string; onYes: () => Promise<unknown> | void; yes?: string; className?: string }) {
  const { t } = useT()
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  useEffect(() => { if (!open) return; const t = setTimeout(() => setOpen(false), 6000); return () => clearTimeout(t) }, [open])
  if (!open) return <button className={className} onClick={() => setOpen(true)}>{label}</button>
  return (
    <span className="confirm" role="group" aria-label={ask}>
      <span className="small">{ask}</span>
      <button className="small danger" disabled={busy} onClick={async () => { setBusy(true); try { await onYes() } finally { setBusy(false); setOpen(false) } }}>{yes ?? t('Yes, {x}', { x: label.toLowerCase() })}</button>
      <button className="small" onClick={() => setOpen(false)}>{t('Cancel')}</button>
    </span>
  )
}

/** Keeps an error in one screen from blanking the whole dashboard: shows what failed and a way back. */
export class ErrorBoundary extends Component<{ children: ReactNode; name: string }, { err: Error | null }> {
  state = { err: null as Error | null }
  static getDerivedStateFromError(err: Error) { return { err } }
  componentDidCatch(err: Error) { console.error(`[${this.props.name}]`, err) }
  render() {
    if (!this.state.err) return this.props.children
    return (
      <div className="crashed" role="alert">
        <b>{tx('The {x} screen hit a problem.', { x: this.props.name })}</b>
        <p className="muted small">{this.state.err.message}</p>
        <div className="row"><button className="primary" onClick={() => this.setState({ err: null })}>{tx('Try again')}</button><button onClick={() => location.reload()}>{tx('Reload the page')}</button></div>
      </div>
    )
  }
}

/** A file picker whose button and "no file" text follow the dashboard language (the browser's own does not). */
export function FileInput({ accept, multiple, disabled, onChange }: {
  accept?: string; multiple?: boolean; disabled?: boolean; onChange: (e: React.ChangeEvent<HTMLInputElement>) => void
}) {
  const { t } = useT()
  const [names, setNames] = useState('')
  return (
    <span className={`file-input${disabled ? ' disabled' : ''}`}>
      <span className="file-btn" aria-hidden>{multiple ? t('Choose files') : t('Choose file')}</span>
      <span className="file-name">{names || t('No file chosen')}</span>
      <input type="file" accept={accept} multiple={multiple} disabled={disabled} onChange={(e) => {
        const f = [...(e.target.files ?? [])]
        setNames(f.length > 1 ? t('{n} files', { n: f.length }) : f[0]?.name ?? '')
        onChange(e)
      }} />
    </span>
  )
}
