import { useId, type ReactNode } from 'react'
import './StudioProgress.css'

type ProgressStatus = 'queued' | 'running' | 'paused' | 'stopping' | 'succeeded' | 'failed' | 'cancelled'

type ProgressProps = {
  title: string
  label?: string
  description?: string
  status: ProgressStatus
  fraction: number
  elapsed?: string
  quality?: ReactNode
  eta?: string
  subprogress?: { label: string; fraction: number }
  onPause?: () => void
  onResume?: () => void
  onStop?: () => void
}

function ProgressBar({ label, fraction, secondary = false }: { label: string; fraction: number; secondary?: boolean }) {
  const percent = Number.isFinite(fraction) ? Math.round(Math.max(0, Math.min(1, fraction)) * 100) : 0
  const labelId = useId()
  return <div className="studio-progress__meter">
    <span className="studio-progress__label" id={labelId}>{label}</span>
    <div
      className={`studio-progress__track${secondary ? ' studio-progress__track--secondary' : ''}`}
      role="progressbar"
      aria-labelledby={labelId}
      aria-valuenow={percent}
      aria-valuemin={0}
      aria-valuemax={100}
      title={`${label}: ${percent}%`}
    ><span style={{ width: `${percent}%` }} /></div>
  </div>
}

function ProgressIcon({ action }: { action: 'pause' | 'resume' | 'stop' }) {
  return <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
    {action === 'pause' ? <path d="M6 3.5v9m4-9v9" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      : action === 'resume' ? <path d="m6 3.5 6 4.5-6 4.5z" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
      : <path d="m4 4 8 8m0-8-8 8" stroke="currentColor" strokeWidth="1.45" strokeLinecap="round" />}
  </svg>
}

export function StudioProgress({ title, label, description, status, fraction, elapsed, eta, quality, subprogress, onPause, onResume, onStop }: ProgressProps) {
  const paused = status === 'paused'
  const stopping = status === 'stopping'
  const finished = status === 'succeeded' || status === 'failed' || status === 'cancelled'
  const pauseAction = paused ? onResume : onPause
  const showControls = !finished && Boolean(onStop || pauseAction)
  const etaLabel = paused ? 'Paused' : stopping ? 'Stopping…' : status === 'succeeded' ? 'ETA 0s' : status === 'failed' ? 'Failed' : status === 'cancelled' ? 'Stopped' : `ETA ${eta || 'estimating…'}`

  return <section className={`studio-progress${showControls ? ' studio-progress--controls' : ''}`} aria-label="Analysis progress" data-status={status}>
    <div className="studio-progress__message" role="status">
      <strong>{title}</strong>
      {description && <span>{description}</span>}
    </div>
    <div className="studio-progress__times">
      <span>Elapsed {elapsed || '—'}</span>
      <span>{etaLabel}</span>
    </div>
    <div className="studio-progress__bars">
      <ProgressBar label={label ?? `${title} progress`} fraction={status === 'succeeded' ? 1 : fraction} />
      {subprogress && <ProgressBar label={subprogress.label} fraction={subprogress.fraction} secondary />}
      {showControls && <div className="studio-progress__actions" role="group" aria-label="Progress controls">
        {pauseAction && !stopping && <button type="button" aria-label={paused ? 'Resume' : 'Pause'} title={paused ? 'Resume' : 'Pause'} onClick={pauseAction}><ProgressIcon action={paused ? 'resume' : 'pause'} /></button>}
        {onStop && <button type="button" aria-label="Stop" title="Stop" disabled={stopping} onClick={onStop}><ProgressIcon action="stop" /></button>}
      </div>}
    </div>
    {quality}
  </section>
}

export type RunQuality = {
  total_rows: number
  sample_rows: number
  label_column: string | null
  hierarchy: number | null
  hierarchy_note: string | null
  informative_triplets: number
  false_neighbor_rate: number | null
  false_neighbor_note: string | null
  false_links: number
  neighbor_links: number
  neighbor_count?: number
  knn_balanced_accuracy: number | null
  knn_note: string | null
}

function qualityPercent(value?: number | null) {
  if (value == null) return '—'
  if (value > 0 && value < .0001) return '<0.01%'
  return `${(value * 100).toFixed(2)}%`
}

export function RunQualitySummary({ loading, data }: { loading: boolean; data?: RunQuality }) {
  const wholeMap = data?.sample_rows === data?.total_rows
  const scope = data && [
    wholeMap ? `${data.sample_rows.toLocaleString()} points` : `Sample: ${data.sample_rows.toLocaleString()} of ${data.total_rows.toLocaleString()} points`,
    data.label_column ? `Classes: ${data.label_column}` : 'No class column',
  ].join(' · ')
  const scores = [
    { label: 'Hierarchy agreement', value: data?.hierarchy, hint: data?.hierarchy_note ||
      'Higher is better. Agreement of the first merge in each informative triple of source-defined class groups.' },
    { label: 'False-neighbor rate', value: data?.false_neighbor_rate, hint: data?.false_neighbor_note ||
      `Lower is better. ${data?.false_links.toLocaleString()} of ${data?.neighbor_links.toLocaleString()} map links exceed 3× the source neighborhood radius (k=${data?.neighbor_count}).` },
    { label: '5-NN balanced accuracy', value: data?.knn_balanced_accuracy, hint: data?.knn_note ||
      'Higher is better. Class-balanced accuracy of 5-nearest-neighbor classification across five stratified folds.' },
  ]
  return <div className="run-quality" role="group" aria-label="Run quality measures">
    <dl>{scores.map(({ label, value, hint }) => <div key={label} title={data ? hint : undefined}><dt>{label}</dt><dd>{qualityPercent(value)}</dd></div>)}</dl>
    <small aria-live="polite">{loading ? 'Scoring the map…' : scope ?? 'Quality measures could not be loaded.'}</small>
  </div>
}
