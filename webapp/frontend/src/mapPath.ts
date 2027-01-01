export type PathPoint = { x: number; y: number }
export type PathShape = 'line' | 'arc' | 'bezier' | 'freehand'
export type MapPath = { runId: string; points: PathPoint[]; span: number; shape: PathShape }
export type PathMatch<T> = { point: T; along: number; distance: number }

export function makePath(shape: PathShape, points: PathPoint[], midpoint?: PathPoint, secondAnchor?: PathPoint): PathPoint[] {
  if (points.length < 2) return []
  const a = points[0], b = points[points.length - 1]
  if (shape === 'line') return [a, b]
  if (shape === 'arc') {
    // Quadratic arch on the left of the direction of travel.
    const c = midpoint
      ? { x: 2 * midpoint.x - (a.x + b.x) / 2, y: 2 * midpoint.y - (a.y + b.y) / 2 }
      : { x: (a.x + b.x) / 2 - (b.y - a.y) * .75, y: (a.y + b.y) / 2 + (b.x - a.x) * .75 }
    return Array.from({ length: 49 }, (_, i) => {
      const t = i / 48, u = 1 - t
      return { x: u*u*a.x + 2*u*t*c.x + t*t*b.x, y: u*u*a.y + 2*u*t*c.y + t*t*b.y }
    })
  }
  if (shape === 'bezier') {
    // Use a gently S-shaped cubic to start. When editing, solve the two
    // Bernstein equations at t=1/3 and 2/3 so the handles lie on the curve,
    // rather than requiring the user to manipulate off-curve control points.
    const dx = (b.x-a.x), dy = (b.y-a.y)
    let c1 = { x: a.x+dx/3-dy*.55, y: a.y+dy/3+dx*.55 }
    let c2 = { x: a.x+2*dx/3+dy*.55, y: a.y+2*dy/3-dx*.55 }
    if (midpoint && secondAnchor) {
      const r1 = { x: 27*midpoint.x-8*a.x-b.x, y: 27*midpoint.y-8*a.y-b.y }
      const r2 = { x: 27*secondAnchor.x-a.x-8*b.x, y: 27*secondAnchor.y-a.y-8*b.y }
      c1 = { x: (2*r1.x-r2.x)/18, y: (2*r1.y-r2.y)/18 }
      c2 = { x: (2*r2.x-r1.x)/18, y: (2*r2.y-r1.y)/18 }
    }
    return Array.from({ length: 61 }, (_, i) => {
      if (i === 0) return a
      if (i === 60) return b
      if (i === 20 && midpoint) return midpoint
      if (i === 40 && secondAnchor) return secondAnchor
      const t=i/60, u=1-t
      return { x:u**3*a.x+3*u*u*t*c1.x+3*u*t*t*c2.x+t**3*b.x,
        y:u**3*a.y+3*u*u*t*c1.y+3*u*t*t*c2.y+t**3*b.y }
    })
  }
  // Bound the cost of distance-to-polyline queries on long freehand strokes.
  if (points.length <= 160) return points
  return Array.from({ length: 160 }, (_, i) => points[Math.round(i * (points.length - 1) / 159)])
}

export type PathHandle = 'start' | 'end' | 'midpoint' | 'anchor1' | 'anchor2'

export function pathHandle(path: MapPath, handle: PathHandle): PathPoint | undefined {
  if (!path.points.length) return undefined
  if (handle === 'start') return path.points[0]
  if (handle === 'end') return path.points.at(-1)
  if (handle === 'midpoint' && path.shape === 'arc') return path.points[(path.points.length - 1) / 2]
  if (path.shape === 'bezier' && (handle === 'anchor1' || handle === 'anchor2')) return path.points[(path.points.length - 1) * (handle === 'anchor1' ? 1 : 2) / 3]
  return undefined
}

export function movePathHandle(path: MapPath, handle: PathHandle, position: PathPoint): MapPath {
  if (path.shape === 'freehand' || !pathHandle(path, handle)) return path
  const start = handle === 'start' ? position : pathHandle(path, 'start')!
  const end = handle === 'end' ? position : pathHandle(path, 'end')!
  const firstHandle = path.shape === 'bezier' ? 'anchor1' : 'midpoint'
  const first = handle === firstHandle ? position : pathHandle(path, firstHandle)
  const second = handle === 'anchor2' ? position : pathHandle(path, 'anchor2')
  return { ...path, points: makePath(path.shape, [start, end], first, second) }
}

export function pathBounds(points: PathPoint[], radius: number) {
  return {
    xmin: Math.min(...points.map(p => p.x)) - radius, xmax: Math.max(...points.map(p => p.x)) + radius,
    ymin: Math.min(...points.map(p => p.y)) - radius, ymax: Math.max(...points.map(p => p.y)) + radius,
  }
}

export function pathMatches<T extends PathPoint & { id: string }>(points: T[], path: PathPoint[], radius: number): PathMatch<T>[] {
  let length = 0
  const segments = path.slice(1).flatMap((b, i) => {
    const a = path[i], dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy)
    if (!len) return []
    const segment = { a, dx, dy, len, start: length }
    length += len
    return [segment]
  })
  if (!length || radius < 0) return []
  const bounds = pathBounds(path, radius), radius2 = radius * radius
  const matches: PathMatch<T>[] = []
  for (const point of points) {
    if (point.x < bounds.xmin || point.x > bounds.xmax || point.y < bounds.ymin || point.y > bounds.ymax) continue
    let best = Infinity, along = 0
    for (const { a, dx, dy, len, start } of segments) {
      const t = Math.max(0, Math.min(1, ((point.x-a.x)*dx + (point.y-a.y)*dy)/(len*len)))
      const dist2 = (point.x-a.x-t*dx)**2 + (point.y-a.y-t*dy)**2
      if (dist2 < best) { best = dist2; along = start + t*len }
    }
    if (best <= radius2) matches.push({ point, along: along / length, distance: Math.sqrt(best) })
  }
  return matches.sort((a,b) => a.along-b.along || a.distance-b.distance || a.point.id.localeCompare(b.point.id))
}

// Normalize the displayed sequence between the first and last matched point.
// Retain each point's actual geometric path position separately for inspection.
export function pathProgress(matches: readonly { along: number }[], index: number): number {
  const last = matches.length - 1
  if (last < 0 || index < 0 || index > last) return 0
  if (index === last) return 100
  if (index === 0) return 0
  const start = matches[0].along, end = matches[last].along
  return Math.round(100 * (end > start ? (matches[index].along - start) / (end - start) : index / last))
}
