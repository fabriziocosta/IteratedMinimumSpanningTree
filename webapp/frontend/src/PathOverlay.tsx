import { useEffect, useRef } from 'react'
import { makePath, movePathHandle, pathHandle, type MapPath, type PathPoint, type PathShape, type PathHandle } from './mapPath'

type Axis = { range: number[]; p2d: (p: number) => number; d2p: (d: number) => number }
type Plot = HTMLDivElement & { _fullLayout?: { _size: { l:number; t:number; w:number; h:number }; xaxis: Axis; yaxis: Axis } }
type Props = { plotRef: { current: HTMLDivElement | null }; path: MapPath | null; shape: PathShape; width: number; drawing: boolean; runId: string; onFinish: (path: MapPath) => void; onCancel: () => void }
const HANDLES: PathHandle[] = ['start', 'end', 'midpoint', 'anchor1', 'anchor2']
const LABELS = { start: 'Path start', end: 'Path end', midpoint: 'Arch midpoint', anchor1: 'Bézier anchor 1', anchor2: 'Bézier anchor 2' }
const pathLength = (pts: PathPoint[]) => pts.slice(1).reduce((sum, b, i) => sum + Math.hypot(b.x-pts[i].x,b.y-pts[i].y),0)

export function PathOverlay({ plotRef, path, shape, width, drawing, runId, onFinish, onCancel }: Props) {
  const svg = useRef<SVGSVGElement>(null), band = useRef<SVGPolylineElement>(null), line = useRef<SVGPolylineElement>(null)
  const handles = useRef<Partial<Record<PathHandle, SVGGElement>>>({})
  const draft = useRef<PathPoint[]>([]), pointer = useRef<number | null>(null), span = useRef(1)
  const edit = useRef<{ original: MapPath; path: MapPath; handle: PathHandle; offset: PathPoint } | null>(null)
  const settings = useRef({ path, shape, width, drawing })
  settings.current = { path, shape, width, drawing }
  const clearGesture = () => { draft.current = []; pointer.current = null; edit.current = null }
  useEffect(() => {
    let frame = 0
    const paint = () => {
      const root = plotRef.current as Plot | null, full = root?._fullLayout
      const state = settings.current
      const current = edit.current?.path ?? (pointer.current !== null
        ? { runId, shape: state.shape, points: makePath(state.shape, draft.current), span: span.current }
        : state.path)
      const stroke = current?.points ?? []
      if (root && full && svg.current && line.current && band.current) {
        const box = svg.current.getBoundingClientRect(), rect = root.getBoundingClientRect()
        const dx = rect.left - box.left + full._size.l, dy = rect.top - box.top + full._size.t
        const screen = (p: PathPoint) => [dx + full.xaxis.d2p(p.x), dy + full.yaxis.d2p(p.y)]
        const pts = stroke.map(p => screen(p).join(',')).join(' ')
        const scale = Math.abs(full.xaxis.d2p(1) - full.xaxis.d2p(0))
        const thickness = Math.max(0, scale * (current?.span ?? 0) * state.width / 100)
        if (line.current.getAttribute('points') !== pts) { line.current.setAttribute('points', pts); band.current.setAttribute('points', pts) }
        band.current.setAttribute('stroke-width', String(thickness))
        HANDLES.forEach(handle => {
          const el = handles.current[handle]
          if (!el) return
          const p = current && pathHandle(current, handle)
          if (!p) { el.setAttribute('visibility', 'hidden'); return }
          const [x,y] = screen(p)
          el.setAttribute('visibility', 'visible')
          el.setAttribute('transform', `translate(${x} ${y})`)
        })
      }
      frame = requestAnimationFrame(paint)
    }
    frame = requestAnimationFrame(paint)
    return () => cancelAnimationFrame(frame)
  }, [plotRef, runId])
  useEffect(clearGesture, [drawing, shape, runId])
  // Safari/Chromium can otherwise treat a touch on an SVG child as page scroll.
  // Only cancel gestures that began on the drawing surface or a handle.
  useEffect(() => {
    const el = svg.current
    if (!el) return
    const preventScroll = (e: TouchEvent) => { if (pointer.current !== null && e.cancelable) e.preventDefault() }
    el.addEventListener('touchmove', preventScroll, { passive: false })
    return () => el.removeEventListener('touchmove', preventScroll)
  }, [])

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      if (pointer.current !== null || drawing) { clearGesture(); if (drawing) onCancel() }
    }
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
  const canEdit = !drawing && !!path && path.shape !== 'freehand'
  const handleShape = drawing ? shape : path?.shape
  const changeHandle = (position: PathPoint) => {
    const e = edit.current
    if (e) e.path = movePathHandle(e.original, e.handle, { x: position.x + e.offset.x, y: position.y + e.offset.y })
  }
  return <svg ref={svg} className={`map-path-overlay${drawing ? ' drawing' : ''}`} aria-label={drawing ? 'Draw path on map' : 'Path on map'}
    onPointerDown={e => {
      if (e.button !== 0 || pointer.current !== null) return
      const p = locate(e); if (!p) return
      const handle = (e.target as Element).closest('[data-path-handle]')?.getAttribute('data-path-handle') as PathHandle | null
      if (!drawing) {
        if (!canEdit || !path || !handle) return
        const anchor = pathHandle(path, handle)
        if (!anchor) return
        edit.current = { original: path, path, handle, offset: { x: anchor.x - p.point.x, y: anchor.y - p.point.y } }
      } else { span.current = p.span; draft.current = [p.point] }
      e.preventDefault(); e.stopPropagation(); e.currentTarget.setPointerCapture(e.pointerId)
      pointer.current = e.pointerId
    }}
    onPointerMove={e => {
      if (pointer.current !== e.pointerId) return
      const p = locate(e); if (!p) return
      e.preventDefault(); e.stopPropagation()
      if (edit.current) changeHandle(p.point)
      else if (shape !== 'freehand') draft.current = [draft.current[0], p.point]
      else { const last = draft.current.at(-1)!; if (Math.hypot(p.point.x-last.x, p.point.y-last.y) > span.current / 1000) draft.current.push(p.point) }
    }}
    onPointerUp={e => {
      if (pointer.current !== e.pointerId) return
      e.preventDefault(); e.stopPropagation()
      const p = locate(e)
      if (edit.current) {
        if (p) changeHandle(p.point)
        const updated = edit.current.path
        clearGesture()
        if (pathLength(updated.points) > updated.span / 500) onFinish(updated)
        return
      }
      if (p) { if (shape === 'freehand') draft.current.push(p.point); else draft.current = [draft.current[0], p.point] }
      const points = makePath(shape, draft.current)
      clearGesture()
      if (pathLength(points) > span.current / 500) onFinish({ runId, points, span: span.current, shape })
    }}
    onPointerCancel={clearGesture} onLostPointerCapture={clearGesture}
    onClick={e => e.stopPropagation()}>
    <polyline ref={band} fill="none" stroke="#2c7c9a" strokeOpacity=".19" strokeLinecap="round" strokeLinejoin="round" />
    <polyline ref={line} fill="none" stroke="#245b76" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    {HANDLES.filter(handle => handle === 'start' || handle === 'end' || (handle === 'midpoint' ? handleShape === 'arc' : handleShape === 'bezier')).map(handle => <g
      key={handle} ref={el => { if (el) handles.current[handle] = el; else delete handles.current[handle] }}
      data-path-handle={handle} visibility="hidden" className={canEdit ? 'path-handle editable' : 'path-handle'}
      tabIndex={canEdit ? 0 : undefined} role={canEdit ? 'button' : undefined} aria-label={canEdit ? LABELS[handle] : undefined}
      onKeyDown={e => {
        if (!canEdit || !path) return
        const dirs: Record<string, [number,number]> = { ArrowLeft: [-1,0], ArrowRight: [1,0], ArrowUp: [0,1], ArrowDown: [0,-1] }
        const dir = dirs[e.key], anchor = pathHandle(path, handle)
        if (!dir || !anchor) return
        e.preventDefault(); e.stopPropagation()
        const size = path.span * (e.shiftKey ? .05 : .01)
        const updated = movePathHandle(path, handle, { x: anchor.x + dir[0]*size, y: anchor.y + dir[1]*size })
        if (pathLength(updated.points) > path.span / 500) onFinish(updated)
      }}>
      {canEdit && <circle className="path-handle-hit" r="16" fill="transparent" />}
      {handle !== 'start' && handle !== 'end'
        ? <rect className="path-handle-visible" x="-5" y="-5" width="10" height="10" transform="rotate(45)" fill="#fff" stroke="#245b76" strokeWidth="1.8" />
        : <circle className="path-handle-visible" r={canEdit ? 5.5 : 4} fill={handle === 'end' ? '#245b76' : '#fff'} stroke="#245b76" strokeWidth="1.8" />}
    </g>)}
  </svg>
}
