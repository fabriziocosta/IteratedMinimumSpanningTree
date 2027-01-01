import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import './ServerCard.css'

type ServerStatus = {
  uptime_seconds: number
  active_jobs: number
  saved_runs: number
  datasets: number
  server_id: string
  imste_version: string
  restart_allowed: boolean
  restart_blocker: string | null
  restart_token: string | null
  cleanup_allowed: boolean
  cleanup_blocker: string | null
  cleanup_token: string | null
}

class HttpError extends Error {}

async function request<T>(action: 'status' | 'restart' | 'cache', options?: RequestInit): Promise<T> {
  const response = await fetch(`/api/server/${action}`, { ...options, cache: 'no-store', signal: AbortSignal.timeout(action === 'cache' ? 120000 : 3000) })
  if (!response.ok) {
    const data = await response.json().catch(() => null)
    throw new HttpError(typeof data?.detail === 'string' ? data.detail : 'Server controls are unavailable.')
  }
  return response.json()
}

function counted(value: number, singular: string) {
  return `${value.toLocaleString()} ${singular}${value === 1 ? '' : 's'}`
}

function uptime(seconds: number) {
  const parts = [[86400, 'd'], [3600, 'h'], [60, 'm'], [1, 's']] as const
  return parts.map(([unit, label]) => {
    const count = Math.floor(seconds / unit)
    seconds %= unit
    return count ? `${count}${label}` : ''
  }).filter(Boolean).slice(0, 2).join(' ') || '0s'
}

type CleanupResult = { embeddings_removed: number; inputs_removed: number; folders_removed: number; folder_failures: number }

export function ServerCard({ icon, restartIcon, onCleanup }: {
  icon: ReactNode; restartIcon: ReactNode; onCleanup: (removedEmbeddings: boolean) => void
}) {
  const [open, setOpen] = useState(false)
  const [snapshot, setSnapshot] = useState<ServerStatus | null>(null)
  const [restarting, setRestarting] = useState(false)
  const [cleaning, setCleaning] = useState(false)
  const [showCleanup, setShowCleanup] = useState(false)
  const [removeEmbeddings, setRemoveEmbeddings] = useState(false)
  const [message, setMessage] = useState('Checking server…')
  const [result, setResult] = useState('')

  useEffect(() => {
    if (!open || restarting || cleaning) return
    let live = true
    let timer: ReturnType<typeof setTimeout>
    const refresh = async () => {
      try {
        const data = await request<ServerStatus>('status')
        if (live) { setSnapshot(data); setMessage('Running locally.') }
      } catch {
        if (live) { setSnapshot(null); setMessage('Could not reach the local server controls. Retrying…') }
      }
      if (live) timer = setTimeout(refresh, 4000)
    }
    void refresh()
    return () => { live = false; clearTimeout(timer) }
  }, [open, restarting, cleaning])

  async function restart() {
    if (restarting || cleaning || !snapshot?.restart_allowed || !snapshot.restart_token) return
    setRestarting(true)
    setResult('')
    setMessage('Requesting restart…')
    try {
      try {
        await request('restart', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ token: snapshot.restart_token }),
        })
      } catch (error) {
        if (error instanceof HttpError) throw error
        // A closing connection may mean an accepted restart. Verify; never resend.
      }
      setMessage('Restarting… waiting for Explorer to reconnect.')
      const deadline = Date.now() + 25000
      while (Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 500))
        const next = await request<ServerStatus>('status').catch(() => null)
        if (next && next.server_id !== snapshot.server_id) {
          setSnapshot(next)
          setResult('Server restarted.')
          return
        }
      }
      setSnapshot(null)
      setResult('Could not verify the restart. Check that the server is running before trying again.')
    } catch (error) {
      setSnapshot(null)
      setResult(error instanceof Error ? error.message : 'The server could not be restarted.')
    } finally {
      setRestarting(false)
    }
  }

  async function cleanup() {
    if (cleaning || restarting || !snapshot?.cleanup_allowed || !snapshot.cleanup_token) return
    setCleaning(true)
    setResult('')
    setMessage('Clearing Explorer cache…')
    try {
      const data = await request<CleanupResult>('cache', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token: snapshot.cleanup_token, remove_embeddings: removeEmbeddings }),
      })
      onCleanup(removeEmbeddings)
      setShowCleanup(false)
      setRemoveEmbeddings(false)
      setResult(`Removed ${counted(data.inputs_removed, 'cached input')}${removeEmbeddings ? ` and ${counted(data.embeddings_removed, 'saved embedding')}` : ''}. Datasets kept.${data.folder_failures ? ` Could not clear ${counted(data.folder_failures, 'folder')}; try again after checking permissions.` : ''}`)
    } catch (error) {
      setSnapshot(null)
      setResult(error instanceof HttpError ? error.message : 'Could not verify cleanup. Check the counts before trying again.')
    } finally {
      setCleaning(false)
    }
  }

  return <details className="map-entry-card server-card" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary className="studio-section-heading">{icon}Server<span className="card-caret" aria-hidden="true"><svg className="card-chevron" viewBox="0 0 12 8"><path d="m2 2 4 4 4-4" /></svg></span></summary>
    <div className="server-body">
    <dl className="server-stats">
      <div><dt>Uptime</dt><dd>{snapshot ? uptime(snapshot.uptime_seconds) : '—'}</dd></div>
      <div><dt>IMSTE package</dt><dd>{snapshot?.imste_version ?? '—'}</dd></div>
      <div><dt>Active jobs</dt><dd>{snapshot?.active_jobs.toLocaleString() ?? '—'}</dd></div>
      <div><dt>Saved embeddings</dt><dd>{snapshot?.saved_runs.toLocaleString() ?? '—'}</dd></div>
      <div><dt>Datasets</dt><dd>{snapshot?.datasets.toLocaleString() ?? '—'}</dd></div>
    </dl>
    <p role="status">{restarting || cleaning ? message : result || snapshot?.restart_blocker || message}</p>
    <div className="server-actions">
      <button type="button" className="secondary-button" disabled={restarting || cleaning || !snapshot?.restart_allowed} onClick={() => void restart()}>
        {restartIcon}{restarting ? 'Restarting…' : 'Restart server'}
      </button>
      <button type="button" className="secondary-button" aria-expanded={showCleanup} aria-controls="server-cleanup"
        disabled={restarting || cleaning || !snapshot?.cleanup_allowed} title={snapshot?.cleanup_blocker ?? undefined}
        onClick={() => { setShowCleanup(!showCleanup); setRemoveEmbeddings(false) }}>Clear cache</button>
    </div>
    {showCleanup && <fieldset id="server-cleanup" disabled={cleaning || restarting} className="server-cleanup">
      <legend>Clear Explorer cache</legend>
      <p>Remove cached inputs not needed by saved maps. Source datasets and model downloads are kept.</p>
      <label><input type="checkbox" checked={removeEmbeddings} onChange={(event) => setRemoveEmbeddings(event.target.checked)} />
        Also delete all saved embeddings</label>
      {removeEmbeddings && <p role="note">Permanently deletes all saved maps and completed cached inputs across all datasets. Paused input jobs are kept. This cannot be undone.</p>}
      {snapshot?.cleanup_blocker && <p>{snapshot.cleanup_blocker}</p>}
      <div className="server-actions">
        <button type="button" className="secondary-button" onClick={() => setShowCleanup(false)}>Cancel</button>
        <button type="button" className={removeEmbeddings ? 'secondary-button cleanup-delete' : 'secondary-button'}
          disabled={cleaning || !snapshot?.cleanup_allowed} onClick={() => void cleanup()}>
          {cleaning ? 'Clearing…' : removeEmbeddings ? 'Delete embeddings and cache' : 'Confirm clear cache'}
        </button>
      </div>
    </fieldset>}
    </div>
  </details>
}
