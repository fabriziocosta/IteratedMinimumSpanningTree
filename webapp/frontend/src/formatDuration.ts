/** Compact elapsed/estimated time with at most two human-readable units. */
export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds)) return '—'
  const total = Math.max(0, Math.floor(seconds))
  if (total >= 86400) return `${Math.floor(total / 86400)}d ${Math.floor(total / 3600) % 24}h`
  if (total >= 3600) return `${Math.floor(total / 3600)}h ${Math.floor(total / 60) % 60}m`
  if (total >= 60) return `${Math.floor(total / 60)}m ${total % 60}s`
  return `${total}s`
}
