import { useEffect, useRef } from 'react'
import { makePath, type MapPath, type PathPoint, type PathShape } from './mapPath'

type Axis = { range: number[]; p2d: (p: number) => number; d2p: (d: number) => number }
type Plot = HTMLDivElement & { _fullLayout?: { _size: { l:number; t:number; w:number; h:number }; xaxis: Axis; yaxis: Axis } }
type Props = { plotRef: { current: HTMLDivElement | null }; path: MapPath | null; shape: PathShape; width: number; drawing: boolean; runId: string; onFinish: (path: MapPath) => void; onCancel: () => void }

export function PathOverlay({ plotRef, path, shape, width, drawing, runId, onFinish, onCancel }: Props) {
  const svg = useRef<SVGSVGElement>(null), band = useRef<SVGPolylineElement>(null), line = useRef<SVGPolylineElement>(null)
  const ends = useRef<SVGCircleElement[]>([]), draft = useRef<PathPoint[]>([]), pointer = useRef<number | null>(null), span = useRef(1)
  const settings = useRef({ path, shape, width, drawing })
  settings.current = { path, shape, width, drawing }
  useEffect(() => {
    let frame = 0
    const paint = () => {
      const root = plotRef.current as Plot | null, full = root?._fullLayout
      const state = settings.current
      const stroke = pointer.current !== null ? makePath(state.shape, draft.current) : state.path?.points ?? []
      if (root && full && svg.current && line.current && band.current) {
        const box = svg.current.getBoundingClientRect(), rect = root.getBoundingClientRect()
        const dx = rect.left - box.left + full._size.l, dy = rect.top - box.top + full._size.t
        const screen = stroke.map(p => [dx + full.xaxis.d2p(p.x), dy + full.yaxis.d2p(p.y)])
        const pts = screen.map(p => p.join(',')).join(' ')
        const scale = Math.abs(full.xaxis.d2p(1) - full.xaxis.d2p(0))
        const thickness = Math.max(0, scale * (pointer.current !== null ? span.current : state.path?.span ?? 0) * state.width / 100)
        if (line.current.getAttribute('points') !== pts) { line.current.setAttribute('points', pts); band.current.setAttribute('points', pts) }
        band.current.setAttribute('stroke-width', String(thickness))
        ends.current.forEach((el,i) => {
          const p = i ? screen.at(-1) : screen[0]
          el.setAttribute('visibility', p ? 'visible' : 'hidden')
          if (p) { el.setAttribute('cx', String(p[0])); el.setAttribute('cy', String(p[1])) }
        })
      }
      frame = requestAnimationFrame(paint)
    }
    frame = requestAnimationFrame(paint)
    return () => cancelAnimationFrame(frame)
  }, [plotRef])
  useEffect(() => {
    if (!drawing) { draft.current = []; pointer.current = null }
  }, [drawing, shape, runId])
  useEffect(() => {
    if (!drawing) return
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { draft.current = []; pointer.current = null; onCancel() } }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [drawing, onCancel])
  const locate = (e: React.PointerEvent<SVGSVGElement>) => {
    const root = plotRef.current as Plot | null, full = root?._fullLayout
    if (!root || !full) return null
    const rect = root.getBoundingClientRect()
    const x = Math.max(0, Math.min(full._size.w, e.clientX - rect.left - full._size.l))
    const y = Math.max(0, Math.min(full._size.h, e.clientY - rect.top - full._size.t))
    return { point: { x: full.xaxis.p2d(x), y: full.yaxis.p2d(y) }, span: Math.min(Math.abs(full.xaxis.range[1]-full.xaxis.range[0]), Math.abs(full.yaxis.range[1]-full.yaxis.range[0])) }
  }
  return <svg ref={svg} className={`map-path-overlay${drawing ? ' drawing' : ''}`} aria-label={drawing ? 'Draw path on map' : 'Path on map'}
    onPointerDown={e => {
      if (!drawing || e.button !== 0 || pointer.current !== null) return
      const p = locate(e); if (!p) return
      e.preventDefault(); e.stopPropagation(); e.currentTarget.setPointerCapture(e.pointerId)
      pointer.current = e.pointerId; span.current = p.span; draft.current = [p.point]
    }}
    onPointerMove={e => {
      if (pointer.current !== e.pointerId) return
      const p = locate(e); if (!p) return
      if (shape !== 'freehand') draft.current = [draft.current[0], p.point]
      else { const last = draft.current.at(-1)!; if (Math.hypot(p.point.x-last.x, p.point.y-last.y) > span.current / 1000) draft.current.push(p.point) }
    }}
    onPointerUp={e => {
      if (pointer.current !== e.pointerId) return
      const p = locate(e)
      if (p) { if (shape === 'freehand') draft.current.push(p.point); else draft.current = [draft.current[0], p.point] }
      const points = makePath(shape, draft.current)
      const length = points.slice(1).reduce((sum, b, i) => sum + Math.hypot(b.x-points[i].x,b.y-points[i].y),0)
      pointer.current = null; draft.current = []
      if (length > span.current / 500) onFinish({ runId, points, span: span.current })
    }}
    onPointerCancel={() => { pointer.current = null; draft.current = [] }}
    onClick={e => e.stopPropagation()}>
    <polyline ref={band} fill="none" stroke="#2c7c9a" strokeOpacity=".19" strokeLinecap="round" strokeLinejoin="round" />
    <polyline ref={line} fill="none" stroke="#245b76" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    {[0,1].map(i => <circle key={i} ref={el => { if (el) ends.current[i] = el }} r="4" fill={i ? '#245b76' : '#fff'} stroke="#245b76" strokeWidth="1.5" visibility="hidden"/>)}
  </svg>
}
