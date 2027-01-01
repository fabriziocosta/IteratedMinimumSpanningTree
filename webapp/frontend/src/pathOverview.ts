/** Half-open range in the ordered list of matched path instances. */
export type PathRange = { start: number; end: number }
export type PathBucket = PathRange & { representative: number; count: number }
export type PathBand = { kind: 'overview' | 'before' | 'focus' | 'after'; range: PathRange; buckets: PathBucket[] }

/** Contiguous, approximately equal-count groups. Never drop or duplicate a match. */
export function partitionPath(range: PathRange, slots: number, total: number): PathBucket[] {
  const count = range.end - range.start
  if (count <= 0) return []
  const n = Math.max(1, Math.min(count, Math.floor(slots)))
  return Array.from({ length: n }, (_, i) => {
    const start = range.start + Math.floor(i * count / n)
    const end = range.start + Math.floor((i + 1) * count / n)
    // Anchor the two extremities of the path; interior tiles show central members.
    const representative = start === 0 ? 0 : end === total ? total - 1 : Math.floor((start + end - 1) / 2)
    return { start, end, representative, count: end - start }
  })
}

export function pathBands(total: number, columns: number, rows: number, focus?: PathRange): PathBand[] {
  if (total <= 0) return []
  columns = Math.max(1, Math.floor(columns))
  rows = Math.max(3, Math.floor(rows))
  const whole = { start: 0, end: total }
  if (!focus || focus.start < 0 || focus.end > total || focus.end <= focus.start || (focus.start === 0 && focus.end === total)) {
    return [{ kind: 'overview', range: whole, buckets: partitionPath(whole, Math.max(2, columns * rows), total) }]
  }
  const bands: PathBand[] = []
  if (focus.start > 0) {
    const range = { start: 0, end: focus.start }
    bands.push({ kind: 'before', range, buckets: partitionPath(range, columns, total) })
  }
  const contextRows = Number(focus.start > 0) + Number(focus.end < total)
  bands.push({ kind: 'focus', range: focus, buckets: partitionPath(focus, Math.max(2, columns * Math.max(2, rows - contextRows)), total) })
  if (focus.end < total) {
    const range = { start: focus.end, end: total }
    bands.push({ kind: 'after', range, buckets: partitionPath(range, columns, total) })
  }
  return bands
}
