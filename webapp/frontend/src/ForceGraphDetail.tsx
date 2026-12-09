import { useEffect, useId, useMemo, useRef, useState } from 'react'
import type { KeyboardEvent, PointerEvent } from 'react'
import { forceCollide, forceLink, forceManyBody, forceSimulation, forceX, forceY } from 'd3-force'
import type { Simulation, SimulationLinkDatum, SimulationNodeDatum } from 'd3-force'
import type { ForceLayoutOptions } from './ForceLayoutSettings'
import { FullGraphLink } from './FullGraphLink'
import './ForceGraphDetail.css'

type GraphNode = { id: string; label?: string; node_type?: string; focal?: boolean }
type GraphEdge = { source: string; target: string; label?: string }
export type ForceGraph = { directed?: boolean; nodes: GraphNode[]; edges: GraphEdge[] }
type Point = { x: number; y: number }
type Body = GraphNode & SimulationNodeDatum
type Spring = SimulationLinkDatum<Body>
type DrawnNode = Point & { pinned: boolean }
type Drag = { pointer: number; node: Body; start: Point; offset: Point; previous: { fx: Body['fx']; fy: Body['fy'] }; moved: boolean }

const RADIUS = 8
const PADDING = 24
const PIN_STORAGE = 'imste:force-graph-pins:v1'
const MAX_SAVED_GRAPHS = 20
const MAX_SAVED_PINS = 120
type SavedPin = [id: string, x: number, y: number]
type SavedGraph = [sessionKey: string, pins: SavedPin[]]

function savedGraphs(): SavedGraph[] {
  try {
    const raw = sessionStorage.getItem(PIN_STORAGE)
    if (!raw || raw.length > 500_000) return []
    const value: unknown = JSON.parse(raw)
    if (!Array.isArray(value)) return []
    return value.slice(0, MAX_SAVED_GRAPHS).flatMap((entry): SavedGraph[] => {
      if (!Array.isArray(entry) || typeof entry[0] !== 'string' || entry[0].length > 512 || !Array.isArray(entry[1])) return []
      const pins = entry[1].slice(0, MAX_SAVED_PINS).filter((pin): pin is SavedPin =>
        Array.isArray(pin) && typeof pin[0] === 'string' && pin[0].length <= 256 &&
        pin.slice(1, 3).length === 2 && pin.slice(1, 3).every((v) => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1))
      return [[entry[0], pins]]
    })
  } catch { return [] }
}

function writePins(key: string | undefined, nodes: Body[], size: { width: number; height: number }) {
  if (!key || key.length > 512) return
  try {
    const other = savedGraphs().filter(([savedKey]) => savedKey !== key)
    const pins = nodes.flatMap((node): SavedPin[] =>
      node.fx != null && node.fy != null && node.id.length <= 256
        ? [[node.id, clamp(node.fx / size.width, 0, 1), clamp(node.fy / size.height, 0, 1)]]
        : []).slice(0, MAX_SAVED_PINS)
    if (pins.length) other.unshift([key, pins])
    if (other.length) sessionStorage.setItem(PIN_STORAGE, JSON.stringify(other.slice(0, MAX_SAVED_GRAPHS)))
    else sessionStorage.removeItem(PIN_STORAGE)
  } catch { /* A blocked or full storage area does not break pinning. */ }
}

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value))
const shorten = (label: string, max: number) => label.length <= max ? label : label.slice(0, max - 1) + '…'

const nodeColors: Record<string, [string, string]> = {
  event: ['#dbeafe', '#2563eb'],
  actor: ['#fef3c7', '#d97706'],
  resource: ['#ede9fe', '#7c3aed'],
  context: ['#dcfce7', '#15803d'],
}

function edgeGeometry(a: Point, b: Point, offset: number, directed: boolean) {
  if (a === b) {
    const lift = 25 + Math.abs(offset)
    return { d: `M ${a.x - 5} ${a.y - 7} C ${a.x - lift} ${a.y - lift * 2} ${a.x + lift} ${a.y - lift * 2} ${a.x + 6} ${a.y - 9}`,
      x: a.x, y: a.y - lift * 1.55 }
  }
  const dx = b.x - a.x, dy = b.y - a.y
  const length = Math.hypot(dx, dy) || 1
  const middle = { x: (a.x + b.x) / 2 - dy * offset / length, y: (a.y + b.y) / 2 + dx * offset / length }
  const trim = (point: Point, toward: Point, radius: number) => {
    const distance = Math.hypot(toward.x - point.x, toward.y - point.y) || 1
    const ratio = Math.min(.6, radius / distance)
    return { x: point.x + (toward.x - point.x) * ratio, y: point.y + (toward.y - point.y) * ratio }
  }
  const start = trim(a, middle, RADIUS + 1)
  const end = trim(b, middle, RADIUS + (directed ? 3 : 1))
  return { d: `M ${start.x} ${start.y} Q ${middle.x} ${middle.y} ${end.x} ${end.y}`,
    x: (start.x + 2 * middle.x + end.x) / 4, y: (start.y + 2 * middle.y + end.y) / 4 - 3 }
}

export function ForceGraphDetail({ graph, sessionKey, fullViewSource, options }: { graph: ForceGraph; options: ForceLayoutOptions; sessionKey?: string; fullViewSource?: string }) {
  const svg = useRef<SVGSVGElement>(null)
  const simulation = useRef<Simulation<Body, Spring> | null>(null)
  const bodies = useRef(new Map<string, Body>())
  const drag = useRef<Drag | null>(null)
  const bounds = useRef({ width: 640, height: 440 })
  const [size, setSize] = useState(bounds.current)
  const [positions, setPositions] = useState<Record<string, DrawnNode>>({})
  const [dragged, setDragged] = useState<string | null>(null)
  const arrow = useId()
  const help = useId()

  const edges = useMemo(() => {
    const nodes = new Set(graph.nodes.map((node) => node.id))
    const pairs = new Map<string, number[]>()
    const edges = graph.edges.filter((edge) => nodes.has(edge.source) && nodes.has(edge.target))
    const order = edges.map((edge, index) => {
      const key = JSON.stringify([edge.source, edge.target].sort())
      const siblings = pairs.get(key) || []
      siblings.push(index)
      pairs.set(key, siblings)
      return { edge, siblings, index, slot: siblings.length - 1 }
    })
    return order.map(({ edge, siblings, index, slot }) => ({
      ...edge, index,
      offset: (slot - (siblings.length - 1) / 2) * 20 * (edge.source <= edge.target ? 1 : -1),
    }))
  }, [graph])

  const fit = (point: Point): Point => ({
    x: clamp(point.x, PADDING, bounds.current.width - PADDING),
    y: clamp(point.y, PADDING, bounds.current.height - PADDING),
  })

  const draw = (nodes: Body[]) => {
    const frame: Record<string, DrawnNode> = Object.create(null)
    for (const node of nodes) {
      const point = fit({ x: node.x || 0, y: node.y || 0 })
      node.x = point.x
      node.y = point.y
      if (node.fx != null) node.fx = point.x
      if (node.fy != null) node.fy = point.y
      frame[node.id] = { ...point, pinned: node.fx != null && node.fy != null }
    }
    setPositions(frame)
  }

  useEffect(() => {
    if (!svg.current) return
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      if (!width || !height) return
      const next = { width: Math.max(75, width), height: Math.max(75, height) }
      const previous = bounds.current
      bounds.current = next
      setSize(next)
      const current = simulation.current
      if (current && (previous.width !== next.width || previous.height !== next.height)) {
        for (const node of current.nodes()) {
          if (node.fx != null) node.fx = node.x = node.fx * next.width / previous.width
          if (node.fy != null) node.fy = node.y = node.fy * next.height / previous.height
        }
        draw(current.nodes())
      }
      current?.force<ReturnType<typeof forceX<Body>>>('x')?.x(next.width / 2)
      current?.force<ReturnType<typeof forceY<Body>>>('y')?.y(next.height / 2)
      current?.alpha(.28).restart()
    })
    observer.observe(svg.current)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const { width, height } = bounds.current
    const restored = new Map((sessionKey ? savedGraphs().find(([key]) => key === sessionKey)?.[1] || [] : [])
      .map(([id, x, y]) => [id, { x: x * width, y: y * height }]))
    const nodes: Body[] = graph.nodes.map((node, index) => {
      const pinned = restored.get(node.id)
      if (pinned) return { ...node, ...pinned, fx: pinned.x, fy: pinned.y }
      const angle = index * Math.PI * (3 - Math.sqrt(5))
      const radius = Math.min(width, height) * .3 * Math.sqrt((index + .5) / Math.max(1, graph.nodes.length))
      return { ...node, x: width / 2 + radius * Math.cos(angle), y: height / 2 + radius * Math.sin(angle) }
    })
    bodies.current = new Map(nodes.map((node) => [node.id, node]))
    const seen = new Set<string>()
    const springs: Spring[] = []
    for (const edge of edges) {
      if (edge.source === edge.target) continue
      const key = JSON.stringify([edge.source, edge.target].sort())
      if (seen.has(key)) continue
      seen.add(key)
      springs.push({ source: edge.source, target: edge.target })
    }
    const current = forceSimulation<Body, Spring>(nodes)
      .force('link', forceLink<Body, Spring>(springs).id((node) => node.id))
      .force('charge', forceManyBody<Body>())
      .force('collide', forceCollide<Body>(nodes.length < 50 ? 23 : 14))
      .force('x', forceX<Body>(width / 2))
      .force('y', forceY<Body>(height / 2))
      .on('tick', () => draw(nodes))
    simulation.current = current
    draw(nodes)
    return () => {
      current.on('tick', null).stop()
      simulation.current = null
      drag.current = null
    }
  }, [graph.nodes, edges, sessionKey])

  // Retune the existing simulation so slider changes never recreate nodes or clear pins.
  useEffect(() => {
    const current = simulation.current
    if (!current) return
    current.force<ReturnType<typeof forceLink<Body, Spring>>>('link')
      ?.distance(options.distance).strength(options.link / 100)
    current.force<ReturnType<typeof forceManyBody<Body>>>('charge')?.strength(-options.repulsion)
    current.force<ReturnType<typeof forceX<Body>>>('x')?.strength(options.center / 100)
    current.force<ReturnType<typeof forceY<Body>>>('y')?.strength(options.center / 100)
    current.alpha(Math.max(current.alpha(), .55)).restart()
  }, [options, graph.nodes, edges, sessionKey])

  function pointAt(event: PointerEvent<SVGGElement>): Point {
    const element = svg.current
    const matrix = element?.getScreenCTM()
    return matrix ? new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse())
      : { x: event.clientX, y: event.clientY }
  }

  function pin(node: Body, point: Point) {
    const next = fit(point)
    node.fx = node.x = next.x
    node.fy = node.y = next.y
    draw(simulation.current?.nodes() || [])
  }

  function release(node: Body) {
    node.fx = null
    node.fy = null
    draw(simulation.current?.nodes() || [])
    simulation.current?.alpha(.4).restart()
    writePins(sessionKey, simulation.current?.nodes() || [], bounds.current)
  }

  function onPointerDown(event: PointerEvent<SVGGElement>, id: string) {
    const node = bodies.current.get(id)
    if (drag.current || !node || event.button !== 0) return
    const point = pointAt(event)
    const start = { x: event.clientX, y: event.clientY }
    event.currentTarget.focus({ preventScroll: true })
    event.currentTarget.setPointerCapture(event.pointerId)
    drag.current = { pointer: event.pointerId, node, start, offset: { x: (node.x || 0) - point.x, y: (node.y || 0) - point.y },
      previous: { fx: node.fx, fy: node.fy }, moved: false }
  }

  function onPointerMove(event: PointerEvent<SVGGElement>) {
    const active = drag.current
    if (!active || active.pointer !== event.pointerId) return
    if (!active.moved) {
      if (Math.hypot(event.clientX - active.start.x, event.clientY - active.start.y) < 4) return
      active.moved = true
      setDragged(active.node.id)
      simulation.current?.alphaTarget(.27).restart()
    }
    const point = pointAt(event)
    pin(active.node, { x: point.x + active.offset.x, y: point.y + active.offset.y })
  }

  function finishDrag(event: PointerEvent<SVGGElement>, cancelled = false) {
    const active = drag.current
    if (!active || active.pointer !== event.pointerId) return
    drag.current = null
    setDragged(null)
    simulation.current?.alphaTarget(0)
    if (cancelled && active.moved) {
      active.node.fx = active.previous.fx
      active.node.fy = active.previous.fy
      draw(simulation.current?.nodes() || [])
    } else if (!cancelled && !active.moved && active.node.fx != null) {
      release(active.node)
    } else if (!cancelled && active.moved) {
      writePins(sessionKey, simulation.current?.nodes() || [], bounds.current)
    }
  }

  function onNodeKey(event: KeyboardEvent<SVGGElement>, id: string) {
    const node = bodies.current.get(id)
    if (!node) return
    if (event.key === 'Enter' || event.key === ' ' || event.key === 'Escape') {
      event.preventDefault()
      if (node.fx != null) release(node)
      else if (event.key !== 'Escape') {
        pin(node, { x: node.x || 0, y: node.y || 0 })
        writePins(sessionKey, simulation.current?.nodes() || [], bounds.current)
      }
      return
    }
    const shift: Record<string, [number, number]> = { ArrowLeft: [-12, 0], ArrowRight: [12, 0],
      ArrowUp: [0, -12], ArrowDown: [0, 12] }
    const move = shift[event.key]
    if (!move) return
    event.preventDefault()
    pin(node, { x: (node.x || 0) + move[0], y: (node.y || 0) + move[1] })
    writePins(sessionKey, simulation.current?.nodes() || [], bounds.current)
    simulation.current?.alpha(.3).restart()
  }

  const pins = Object.values(positions).filter((node) => node.pinned).length
  return <div className="force-graph-detail">
    <div className="force-graph-hint">
      {fullViewSource && <FullGraphLink source={fullViewSource} layout="force" />}
      <span id={help}>Drag a node to pin it. Click it to release.</span>
      {pins > 0 && <output aria-label="Pinned nodes">{pins} pinned</output>}
    </div>
    <svg className="force-graph-canvas" ref={svg} viewBox={`0 0 ${size.width} ${size.height}`} role="group" aria-label="Interactive force graph" aria-describedby={help}>
      <defs><marker id={arrow} viewBox="0 0 9 9" refX="8" refY="4.5" markerWidth="7" markerHeight="7" orient="auto">
        <path d="M1 1 L8 4.5 L1 8 Z" fill="#7d8796" />
      </marker></defs>
      {edges.map((edge) => {
        const a = positions[edge.source], b = positions[edge.target]
        if (!a || !b) return null
        const path = edgeGeometry(a, b, edge.offset, !!graph.directed)
        return <g key={edge.index} className="force-graph-edge">
          <path d={path.d} markerEnd={graph.directed ? `url(#${arrow})` : undefined} className={edge.label?.startsWith('PRECEDES_SHARED_') ? 'is-contextual' : undefined}>
            {edge.label && <title>{edge.label}</title>}
          </path>
          {edge.label && (edges.length <= 36 || a.pinned || b.pinned) && <text x={path.x} y={path.y}>{shorten(edge.label, 26)}</text>}
        </g>
      })}
      {graph.nodes.map((node) => {
        const point = positions[node.id]
        if (!point) return null
        const label = node.label || node.id
        const [fill, border] = (node.focal ? ['#ffedd5', '#c2410c'] : nodeColors[node.node_type?.toLowerCase() || '']) || ['#f1f5f9', '#64748b']
        return <g key={node.id} className={`force-graph-node${dragged === node.id ? ' is-dragged' : ''}`} transform={`translate(${point.x},${point.y})`}
          role="button" tabIndex={0} aria-label={label} aria-pressed={point.pinned}
          aria-description="Enter toggles pinned position. Arrow keys move and pin. Escape releases."
          onPointerDown={(event) => onPointerDown(event, node.id)} onPointerMove={onPointerMove}
          onPointerUp={(event) => finishDrag(event)} onPointerCancel={(event) => finishDrag(event, true)}
          onLostPointerCapture={(event) => finishDrag(event, true)} onKeyDown={(event) => onNodeKey(event, node.id)}>
          <title>{label}{point.pinned ? ' (pinned)' : ''}</title>
          <circle className="force-node-ring" r={RADIUS + 4} />
          <circle r={RADIUS} fill={fill} stroke={border} strokeWidth={node.focal ? 2.4 : 1.6} />
          {(graph.nodes.length <= 55 || point.pinned || node.focal) && <text y={RADIUS + 12}>{shorten(label, 24)}</text>}
        </g>
      })}
    </svg>
  </div>
}
