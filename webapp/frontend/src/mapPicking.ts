type Marker = { size?: number | ArrayLike<number>; opacity?: number | ArrayLike<number>; line?: { width?: number | ArrayLike<number> } }
type MapTrace = { type?: string; meta?: unknown; visible?: boolean | 'legendonly'; x?: ArrayLike<number>; y?: ArrayLike<number>; customdata?: ArrayLike<unknown>; marker?: Marker }
type Axis = { d2p: (value: number) => number }
const at = (value: number | ArrayLike<number> | undefined, i: number, fallback: number) =>
  typeof value === 'number' ? value : value?.[i] ?? fallback

/** Hit-test the actual rendered base markers, not hidden labels or inspection rings.
 * Screen-pixel tolerances remain consistent across zoom levels and aspect ratios.
 */
export function pickVisibleMarker(traces: MapTrace[], x: Axis, y: Axis, px: number, py: number, tolerance: number) {
  let best = Infinity
  let match: { id: string; x: number; y: number } | null = null
  for (const trace of traces) {
    if (trace.type !== 'scattergl' || trace.meta === 'map-highlight' || trace.visible === false || trace.visible === 'legendonly' || !trace.x || !trace.y || !trace.customdata) continue
    for (let i=0; i<trace.x.length; i++) {
      const id=trace.customdata[i], a=trace.x[i], b=trace.y[i]
      if (typeof id !== 'string' || !Number.isFinite(a) || !Number.isFinite(b) || at(trace.marker?.opacity,i,1)===0) continue
      const radius=at(trace.marker?.size,i,6)/2+at(trace.marker?.line?.width,i,0)/2+tolerance
      const dx=x.d2p(a)-px, dy=y.d2p(b)-py
      if (Math.abs(dx)>radius || Math.abs(dy)>radius) continue
      const distance=dx*dx+dy*dy
      if (distance<=radius*radius && distance<=best) { best=distance; match={id,x:a,y:b} }
    }
  }
  return match
}
