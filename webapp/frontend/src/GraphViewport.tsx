import { useEffect, useId, useRef, useState } from 'react'
import type { KeyboardEvent, PointerEvent as ReactPointerEvent } from 'react'
import './GraphViewport.css'

type Point = { x: number; y: number }
type View = Point & { scale: number }
const FIT: View = { x: 0, y: 0, scale: 1 }
const MIN = .5
const MAX = 12
const STEP = 1.25
const savedView = (key: string, url: string): View => {
  try {
    const saved = JSON.parse(sessionStorage.getItem(key) || 'null')
    const view = saved?.view
    if (saved?.url === url && [view?.x, view?.y, view?.scale].every(Number.isFinite) &&
        view.scale >= MIN && view.scale <= MAX) return view
  } catch { /* Storage is optional. */ }
  return FIT
}
const midpoint = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 })
const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y)

function GraphViewport({ url, id, fullSize = false }: { url: string; id: string; fullSize?: boolean }) {
  const viewStorageKey = fullSize ? 'imste-full-graph-camera' : 'imste-detail-graph-camera'
  const [view, setView] = useState<View>(() => savedView(viewStorageKey, url))
  const [status, setStatus] = useState<'loading' | 'loaded' | 'failed'>('loading')
  const [dragging, setDragging] = useState(false)
  const stage = useRef<HTMLDivElement>(null)
  const image = useRef<HTMLImageElement>(null)
  const pointers = useRef(new Map<number, Point>())
  const instructionsId = useId()

  useEffect(() => {
    const save = () => {
      try { sessionStorage.setItem(viewStorageKey, JSON.stringify({ url, view })) }
      catch { /* Storage is optional. */ }
    }
    const timer = window.setTimeout(save, 120)
    window.addEventListener('pagehide', save)
    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('pagehide', save)
    }
  }, [url, viewStorageKey, view])

  const constrain = (next: View) => {
    const width = stage.current?.clientWidth || 1
    const height = stage.current?.clientHeight || 1
    const naturalWidth = image.current?.naturalWidth || width
    const naturalHeight = image.current?.naturalHeight || height
    const fit = Math.min(width / naturalWidth, height / naturalHeight)
    const limitX = (width + naturalWidth * fit * next.scale) / 2 - Math.min(40, width / 4)
    const limitY = (height + naturalHeight * fit * next.scale) / 2 - Math.min(40, height / 4)
    return { ...next, x: Math.max(-limitX, Math.min(limitX, next.x)), y: Math.max(-limitY, Math.min(limitY, next.y)) }
  }

  const changeView = (factor: number, anchor?: Point, shift: Point = { x: 0, y: 0 }) => {
    const rect = stage.current?.getBoundingClientRect()
    if (!rect) return
    const x = anchor ? anchor.x - rect.left - rect.width / 2 : 0
    const y = anchor ? anchor.y - rect.top - rect.height / 2 : 0
    setView((current) => {
      const scale = Math.min(MAX, Math.max(MIN, current.scale * factor))
      const ratio = scale / current.scale
      return constrain({ scale, x: x - (x - current.x) * ratio + shift.x, y: y - (y - current.y) * ratio + shift.y })
    })
  }

  useEffect(() => {
    const el = stage.current
    if (!el || status !== 'loaded') return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const units = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? el.clientHeight : 1
      const exponent = Math.max(-.5, Math.min(.5, -event.deltaY * units * .002))
      changeView(Math.exp(exponent), { x: event.clientX, y: event.clientY })
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [status])

  const onDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (status !== 'loaded' || event.button !== 0 || pointers.current.size >= 2) return
    event.currentTarget.focus({ preventScroll: true })
    event.currentTarget.setPointerCapture(event.pointerId)
    pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY })
    setDragging(true)
  }

  const onMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const previous = pointers.current.get(event.pointerId)
    if (!previous) return
    const current = { x: event.clientX, y: event.clientY }
    const other = [...pointers.current.entries()].find(([id]) => id !== event.pointerId)?.[1]
    pointers.current.set(event.pointerId, current)
    if (other) {
      const anchor = midpoint(previous, other)
      const next = midpoint(current, other)
      changeView(Math.max(1, distance(current, other)) / Math.max(1, distance(previous, other)),
        anchor, { x: next.x - anchor.x, y: next.y - anchor.y })
    } else {
      changeView(1, undefined, { x: current.x - previous.x, y: current.y - previous.y })
    }
  }

  const onEnd = (event: ReactPointerEvent<HTMLDivElement>) => {
    pointers.current.delete(event.pointerId)
    if (!pointers.current.size) setDragging(false)
  }

  const onKey = (event: KeyboardEvent<HTMLDivElement>) => {
    if (status !== 'loaded' || event.ctrlKey || event.metaKey || event.altKey) return
    const step = event.shiftKey ? 120 : 40
    const shift = { ArrowLeft: { x: step, y: 0 }, ArrowRight: { x: -step, y: 0 },
      ArrowUp: { x: 0, y: step }, ArrowDown: { x: 0, y: -step } }[event.key]
    if (shift) changeView(1, undefined, shift)
    else if (event.key === '+' || event.key === '=') changeView(STEP)
    else if (event.key === '-' || event.key === '−') changeView(1 / STEP)
    else if (event.key === '0' || event.key === 'Home') setView(FIT)
    else return
    event.preventDefault()
  }

  return <div className="graphviz-detail interactive-graph">
    <div className="graph-toolbar">
      {status === 'loaded' && !fullSize && <a href={`/?${new URLSearchParams({ graph: url })}`} target="_blank" rel="noreferrer">Open full-size Graphviz view ↗</a>}
      <div className="graph-zoom-controls" role="group" aria-label="Graph zoom controls">
        <button type="button" aria-label="Zoom out" title="Zoom out (−)" disabled={status !== 'loaded' || view.scale <= MIN} onClick={() => changeView(1 / STEP)}>−</button>
        <output aria-label="Graph zoom">{Math.round(view.scale * 100)}%</output>
        <button type="button" aria-label="Zoom in" title="Zoom in (+)" disabled={status !== 'loaded' || view.scale >= MAX} onClick={() => changeView(STEP)}>+</button>
        <button type="button" className="graph-fit" aria-label="Fit graph" title="Fit graph (0)" disabled={status !== 'loaded'} onClick={() => setView(FIT)}>Fit</button>
      </div>
      <span className="graph-zoom-tip" id={instructionsId}>Scroll or pinch to zoom. Drag to pan. Keyboard: +, −, arrows, 0.</span>
    </div>
    <div className={`graph-viewport${dragging ? ' is-dragging' : ''}`} ref={stage} role="region" aria-label="Graph canvas" aria-describedby={instructionsId} tabIndex={0}
      onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onEnd} onPointerCancel={onEnd} onLostPointerCapture={onEnd} onKeyDown={onKey}>
      {status === 'loading' && <span className="graphviz-loading" role="status">Rendering graph…</span>}
      {status === 'failed' ? <div className="empty-detail">Graphviz couldn’t render this item.{!fullSize && ' Try the D3 force layout in Display settings.'}</div>
        : <img ref={image} src={url} alt={`Graphviz rendering for ${id}`} draggable={false}
          style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}
          onLoad={() => setStatus('loaded')} onError={() => setStatus('failed')} />}
    </div>
  </div>
}

export function GraphvizDetail(props: { url: string; id: string }) {
  return <GraphViewport {...props} />
}

export function FullGraphPage({ source }: { source: string }) {
  // The standalone viewer can only load the Explorer's own graph endpoint.
  let graph: URL | undefined
  try {
    const candidate = new URL(source, window.location.origin)
    if (candidate.origin === window.location.origin && /^\/api\/datasets\/[a-zA-Z0-9_-]+\/graphviz\.svg$/.test(candidate.pathname) && candidate.searchParams.has('item_id')) graph = candidate
  } catch { /* Invalid source. */ }
  return <main className="full-graph-page">
    <header><h1>Graph details</h1><a href="/">Open IMSTE Explorer</a></header>
    {graph ? <GraphViewport url={graph.pathname + graph.search} id={graph.searchParams.get('item_id') || 'selected item'} fullSize />
      : <p>This graph link isn’t valid. Open a graph from IMSTE Explorer.</p>}
  </main>
}
