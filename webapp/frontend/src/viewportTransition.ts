/** Shared viewport morph: the same 3s cubic ease-in-out as Semantic Studio. */
export type MapBounds = { xmin: number; xmax: number; ymin: number; ymax: number }
export type MapPoint = { id: string; x: number; y: number }
export type MapTrace = { x?: ArrayLike<number>; y?: ArrayLike<number>; customdata?: ArrayLike<unknown> }

export const VIEWPORT_TRANSITION_MS = 3000
export function easeViewport(progress: number) {
  const p = Math.max(0, Math.min(1, progress))
  return p < .5 ? 4 * p ** 3 : 1 - (-2 * p + 2) ** 3 / 2
}

/** Match Plotly's equal-scale axes without cropping any of the requested map. */
export function fitViewportAspect(bounds: MapBounds, width: number, height: number): MapBounds {
  const aspect = width / height, w = bounds.xmax - bounds.xmin, h = bounds.ymax - bounds.ymin
  if (!(aspect > 0) || !(w > 0) || !(h > 0)) return bounds
  const cx = (bounds.xmin + bounds.xmax) / 2, cy = (bounds.ymin + bounds.ymax) / 2
  const nextW = Math.max(w, h * aspect), nextH = Math.max(h, w / aspect)
  return { xmin: cx - nextW / 2, xmax: cx + nextW / 2, ymin: cy - nextH / 2, ymax: cy + nextH / 2 }
}

/** Express destination screen positions in the source axes during the morph.
 * Switching to the destination axes at the end then causes no visible jump.
 */
export function viewportTargets(traces: MapTrace[], points: MapPoint[], source: MapBounds, target: MapBounds) {
  const byId = new Map(points.map(p => [p.id, p]))
  const targetWidth = target.xmax - target.xmin, targetHeight = target.ymax - target.ymin
  const sourceWidth = source.xmax - source.xmin, sourceHeight = source.ymax - source.ymin
  const result = traces.map(trace => {
    const x = Array.from(trace.x ?? []), y = Array.from(trace.y ?? [])
    const tx = x.slice(), ty = y.slice()
    let found = false
    for (let i = 0; i < x.length; i++) {
      const point = byId.get(String(trace.customdata?.[i] ?? ''))
      if (!point || !Number.isFinite(point.x) || !Number.isFinite(point.y)) continue
      found = true
      tx[i] = source.xmin + (point.x - target.xmin) / targetWidth * sourceWidth
      ty[i] = source.ymin + (point.y - target.ymin) / targetHeight * sourceHeight
    }
    return { x, y, tx, ty, found }
  })
  return result
}

/** Skip a redundant transition when every destination screen position is
 * already effectively identical (including an equivalent uniform rescale).
 * The authoritative target data and fitted bounds are still installed. */
export function viewportHasMotion(frames: ReturnType<typeof viewportTargets>, bounds: MapBounds) {
  const epsilonX = Math.abs(bounds.xmax - bounds.xmin) * 1e-6
  const epsilonY = Math.abs(bounds.ymax - bounds.ymin) * 1e-6
  return frames.some(frame => frame.found && frame.x.some((x, i) =>
    Math.abs(frame.tx[i] - x) > epsilonX || Math.abs(frame.ty[i] - frame.y[i]) > epsilonY))
}

/** The actual final fit-to-view operation, split into equally spaced bounds.
 * No coordinates are generated or changed. Equal bounds need no resize. */
export function interpolateBounds(source: MapBounds, target: MapBounds, fraction: number): MapBounds {
  if (fraction >= 1) return target
  if (fraction <= 0) return source
  const keys: (keyof MapBounds)[] = ['xmin', 'xmax', 'ymin', 'ymax']
  return Object.fromEntries(keys.map(key => [key, source[key] + fraction * (target[key] - source[key])])) as MapBounds
}

export function resizeMilestones(source: MapBounds, target: MapBounds, steps: number): MapBounds[] {
  const keys: (keyof MapBounds)[] = ['xmin', 'xmax', 'ymin', 'ymax']
  const tolerance = 1e-6 * Math.max(source.xmax - source.xmin, source.ymax - source.ymin,
    target.xmax - target.xmin, target.ymax - target.ymin)
  if (steps <= 0 || keys.every(key => Math.abs(source[key] - target[key]) <= tolerance)) return []
  return Array.from({ length: steps }, (_, i) => interpolateBounds(source, target, (i + 1) / steps))
}
