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
}

class HttpError extends Error {}

async function request<T>(action: 'status' | 'restart', options?: RequestInit): Promise<T> {
  const response = await fetch(`/api/server/${action}`, { ...options, cache: 'no-store', signal: AbortSignal.timeout(3000) })
  if (!response.ok) {
    const data = await response.json().catch(() => null)
    throw new HttpError(typeof data?.detail === 'string' ? data.detail : 'Server controls are unavailable.')
  }
  return response.json()
}

function uptime(seconds: number) {
  const parts = [[86400, 'd'], [3600, 'h'], [60, 'm'], [1, 's']] as const
  return parts.map(([unit, label]) => {
    const count = Math.floor(seconds / unit)
    seconds %= unit
    return count ? `${count}${label}` : ''
  }).filter(Boolean).slice(0, 2).join(' ') || '0s'
}

export function ServerCard({ icon, restartIcon }: { icon: ReactNode; restartIcon: ReactNode }) {
  const [open, setOpen] = useState(false)
  const [snapshot, setSnapshot] = useState<ServerStatus | null>(null)
  const [restarting, setRestarting] = useState(false)
  const [message, setMessage] = useState('Checking server…')
  const [result, setResult] = useState('')

  useEffect(() => {
    if (!open || restarting) return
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
  }, [open, restarting])

  async function restart() {
    if (restarting || !snapshot?.restart_allowed || !snapshot.restart_token) return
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

  return <details className="pipeline-step server-card" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>{icon}Server</summary>
    <dl className="server-stats">
      <div><dt>Uptime</dt><dd>{snapshot ? uptime(snapshot.uptime_seconds) : '—'}</dd></div>
      <div><dt>IMSTE package</dt><dd>{snapshot?.imste_version ?? '—'}</dd></div>
      <div><dt>Active jobs</dt><dd>{snapshot?.active_jobs.toLocaleString() ?? '—'}</dd></div>
      <div><dt>Saved embeddings</dt><dd>{snapshot?.saved_runs.toLocaleString() ?? '—'}</dd></div>
      <div><dt>Datasets</dt><dd>{snapshot?.datasets.toLocaleString() ?? '—'}</dd></div>
    </dl>
    <p role="status">{restarting ? message : snapshot?.restart_blocker || result || message}</p>
    <button type="button" className="secondary-button" disabled={restarting || !snapshot?.restart_allowed} onClick={() => void restart()}>
      {restartIcon}{restarting ? 'Restarting…' : 'Restart server'}
    </button>
  </details>
}
