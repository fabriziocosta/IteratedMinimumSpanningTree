import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Plot from 'react-plotly.js'
import type { Data, Layout } from 'plotly.js'

type Dataset = { id: string; name: string; modality: 'text' | 'image' | 'graph'; item_count: number; metadata_columns: string[]; created_at: string }
type Run = { id: string; dataset_id: string; status: string; progress: number; stage: string; error?: string; created_at: string; settings: { vectorizer: Record<string, unknown>; estimator: Record<string, unknown> } }
type Parameter = { name: string; default: unknown; kind: string }
type Point = { id: string; x: number; y: number; metadata: Record<string, unknown>; distance?: number }
type Bounds = { xmin: number; xmax: number; ymin: number; ymax: number }
type View = { visible_count: number; bounds: Bounds; points?: Point[] }
type Item = { id: string; modality: string; text?: string; metadata?: Record<string, unknown>; asset_url?: string; graph_view?: { nodes: { id: string; x: number; y: number; metadata?: Record<string, unknown> }[]; edges: { source: string; target: string }[] } }
type Cell = { row: number; col: number; point?: Point; center?: boolean }
type NeighborResponse = { center: { id: string; x: number; y: number }; neighbors: Point[] }

const api = async <T,>(url: string, init?: RequestInit): Promise<T> => {
  const response = await fetch(url, init)
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`
    try { message = (await response.json()).detail || message } catch { /* keep status */ }
    throw new Error(message)
  }
  return response.json() as Promise<T>
}

function remember<K, V>(cache: Map<K, V>, key: K, value: V, limit: number) {
  cache.delete(key)
  cache.set(key, value)
  while (cache.size > limit) cache.delete(cache.keys().next().value as K)
}

function fileKind(modality: string) {
  if (modality === 'image') return '.zip'
  if (modality === 'graph') return '.json'
  return '.csv,.json'
}

function App() {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [datasetId, setDatasetId] = useState('')
  const dataset = datasets.find((entry) => entry.id === datasetId)
  const [runs, setRuns] = useState<Run[]>([])
  const [runId, setRunId] = useState('')
  const run = runs.find((entry) => entry.id === runId)
  const [parameters, setParameters] = useState<Parameter[]>([])
  const [estimator, setEstimator] = useState<Record<string, unknown>>({})
  const [vectorizer, setVectorizer] = useState<Record<string, unknown>>({})
  const [targetColumn, setTargetColumn] = useState('')
  const [modality, setModality] = useState<'text' | 'image' | 'graph'>('text')
  const [textColumn, setTextColumn] = useState('text')
  const [idColumn, setIdColumn] = useState('id')
  const [upload, setUpload] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const [fitting, setFitting] = useState(false)
  const [error, setError] = useState('')
  const [selectedId, setSelectedId] = useState('')
  const [detail, setDetail] = useState<Item | null>(null)
  const [graphLayout, setGraphLayout] = useState('kamada_kawai')
  const [availableGraphLayouts, setAvailableGraphLayouts] = useState<string[]>(['kamada_kawai'])
  const [gridSize, setGridSize] = useState(5)
  const [gridShape, setGridShape] = useState<'square' | 'hex'>('square')
  const [neighbors, setNeighbors] = useState<Point[]>([])
  const [sourcePreviews, setSourcePreviews] = useState<Record<string, Item>>({})
  const [neighborCenter, setNeighborCenter] = useState<{ x: number; y: number } | null>(null)
  const [view, setView] = useState<View | null>(null)
  const [viewBounds, setViewBounds] = useState<Bounds | null>(null)
  const [rasterUrl, setRasterUrl] = useState('')
  const [pickedCount, setPickedCount] = useState(0)
  const [loading, setLoading] = useState(false)
  const [showSettings, setShowSettings] = useState(false)
  const plotRef = useRef<HTMLDivElement | null>(null)
  const refreshTimer = useRef<number | undefined>(undefined)
  const previewCache = useRef(new Map<string, Item>())
  const detailCache = useRef(new Map<string, Item>())
  const neighborsCache = useRef(new Map<string, NeighborResponse>())

  const loadDatasets = useCallback(async () => {
    try { setDatasets(await api<Dataset[]>('/api/datasets')) } catch (e) { setError((e as Error).message) }
  }, [])

  useEffect(() => {
    void loadDatasets()
    api<Parameter[]>('/api/estimator-parameters').then((items) => {
      setParameters(items)
      setEstimator(Object.fromEntries(items.map((item) => [item.name, item.default])))
    }).catch((e) => setError(e.message))
  }, [loadDatasets])

  useEffect(() => {
    api<{ available: string[] }>('/api/graph-layouts').then((result) => setAvailableGraphLayouts(result.available)).catch(() => {})
  }, [])

  const loadRuns = useCallback(async (id: string) => {
    if (!id) { setRuns([]); setRunId(''); return }
    try {
      const items = await api<Run[]>(`/api/datasets/${id}/runs`)
      setRuns(items)
      if (!items.some((item) => item.id === runId)) setRunId(items.find((item) => item.status === 'succeeded')?.id || items[0]?.id || '')
    } catch (e) { setError((e as Error).message) }
  }, [runId])

  useEffect(() => { void loadRuns(datasetId) }, [datasetId, loadRuns])

  useEffect(() => {
    if (!run || !['queued', 'running'].includes(run.status)) return
    const timer = window.setInterval(async () => {
      try {
        const latest = await api<Run>(`/api/runs/${run.id}`)
        setRuns((all) => all.map((item) => item.id === latest.id ? latest : item))
      } catch (e) { setError((e as Error).message) }
    }, 1200)
    return () => window.clearInterval(timer)
  }, [run?.id, run?.status])

  const uploadDataset = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!upload) return
    setError(''); setUploading(true)
    try {
      const body = new FormData(); body.append('modality', modality); body.append('file', upload)
      body.append('text_column', textColumn); body.append('id_column', idColumn)
      const created = await api<Dataset>('/api/datasets', { method: 'POST', body })
      const next = await api<Dataset[]>('/api/datasets')
      setDatasets(next); setDatasetId(created.id); setSelectedId(''); setUpload(null)
    } catch (e) { setError((e as Error).message) } finally { setUploading(false) }
  }

  const startFit = async () => {
    if (!dataset) return
    setError(''); setFitting(true)
    const vectorizerOptions = dataset.modality === 'graph'
      ? { radius: 2, distance: 3, nbits: 12, parallel: false, ...vectorizer }
      : { model_name: 'google/embeddinggemma-2', batch_size: 32, device: 'auto', ...vectorizer }
    try {
      const created = await api<Run>(`/api/datasets/${dataset.id}/runs`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ vectorizer: vectorizerOptions, estimator, target_column: targetColumn || null }),
      })
      setRuns((all) => [created, ...all]); setRunId(created.id); setSelectedId(''); setViewBounds(null); setNeighborCenter(null)
      setTimeout(() => { void loadRuns(dataset.id) }, 400)
    } catch (e) { setError((e as Error).message) } finally { setFitting(false) }
  }

  useEffect(() => {
    if (!run || run.status !== 'succeeded') { setView(null); setRasterUrl(''); setNeighbors([]); return }
    let live = true
    setLoading(true)
    const params = new URLSearchParams()
    if (viewBounds) Object.entries(viewBounds).forEach(([key, value]) => params.set(key, String(value)))
    api<View>(`/api/runs/${run.id}/view?${params}`)
      .then(async (result) => {
        if (!live) return
        setView(result); setPickedCount(result.visible_count)
        if (result.visible_count > 10_000 && viewBounds) {
          const rasterParams = new URLSearchParams(Object.entries({ ...viewBounds, width: '1100', height: '760' }).map(([key, value]) => [key, String(value)]))
          setRasterUrl(`/api/runs/${run.id}/raster.png?${rasterParams}`)
        } else setRasterUrl('')
        if (!viewBounds) setViewBounds(result.bounds)
      })
      .catch((e) => setError(e.message))
      .finally(() => { if (live) setLoading(false) })
    return () => { live = false }
  }, [run?.id, run?.status, viewBounds])

  useEffect(() => {
    if (!run || !dataset || !selectedId || run.status !== 'succeeded') { setDetail(null); setNeighbors([]); setNeighborCenter(null); setSourcePreviews({}); return }
    let live = true
    setDetail(null); setNeighbors([]); setNeighborCenter(null); setSourcePreviews({})
    const layoutParam = dataset.modality === 'graph' ? `?graph_layout=${graphLayout}` : ''
    const detailKey = `${dataset.id}|${selectedId}|${dataset.modality === 'graph' ? graphLayout : 'raw'}`
    const itemPromise = detailCache.current.get(detailKey)
      ? Promise.resolve(detailCache.current.get(detailKey)!)
      : api<Item>(`/api/datasets/${dataset.id}/item?item_id=${encodeURIComponent(selectedId)}${layoutParam.replace('?', '&')}`).then((item) => {
        remember(detailCache.current, detailKey, item, 120)
        return item
      })
    const neighborKey = `${run.id}|${selectedId}`
    const neighborPromise = neighborsCache.current.get(neighborKey)
      ? Promise.resolve(neighborsCache.current.get(neighborKey)!)
      : api<NeighborResponse>(`/api/runs/${run.id}/neighbors?item_id=${encodeURIComponent(selectedId)}&count=120`).then((local) => {
        remember(neighborsCache.current, neighborKey, local, 300)
        return local
      })
    Promise.all([itemPromise, neighborPromise]).then(([item, local]) => {
      const visibleNeighbors = local.neighbors.slice(0, gridSize * gridSize - 1)
      const previewIds = visibleNeighbors.map((neighbor) => neighbor.id)
      const missingIds = previewIds.filter((id) => !previewCache.current.has(`${dataset.id}|${id}`))
      const previewPromise = missingIds.length ? api<Item[]>(`/api/datasets/${dataset.id}/previews`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ item_ids: missingIds }),
      }) : Promise.resolve([] as Item[])
      return previewPromise.then((previews) => {
        previews.forEach((preview) => remember(previewCache.current, `${dataset.id}|${preview.id}`, preview, 500))
        const visiblePreviews = Object.fromEntries(previewIds.flatMap((id) => {
          const preview = previewCache.current.get(`${dataset.id}|${id}`)
          return preview ? [[id, preview]] : []
        }))
        if (live) {
          setDetail(item); setNeighbors(local.neighbors); setNeighborCenter(local.center)
          setSourcePreviews(visiblePreviews)
        }
      })
    }).catch((e) => setError((e as Error).message))
    return () => { live = false }
  }, [run?.id, run?.status, dataset?.id, dataset?.modality, selectedId, gridSize, graphLayout])

  const plotData = useMemo<Data[]>(() => {
    if (rasterUrl) return neighborCenter ? [{
      type: 'scattergl', mode: 'markers', x: [neighborCenter.x], y: [neighborCenter.y],
      marker: { size: 13, color: '#e87967', line: { color: '#fff', width: 2 } },
      hoverinfo: 'skip', name: 'Selected item',
    } as Data] : []
    if (!view?.points) return []
    const points = view.points
    const traces: Data[] = [{
      type: 'scattergl', mode: 'markers',
      x: points.map((point) => point.x), y: points.map((point) => point.y),
      customdata: points.map((point) => point.id),
      marker: { size: points.length > 3000 ? 4 : 7, color: '#5273a4', opacity: 0.68 },
      hovertemplate: 'ID: %{customdata}<extra></extra>',
      name: 'Items',
    } as Data]
    if (neighborCenter) traces.push({ type: 'scattergl', mode: 'markers', x: [neighborCenter.x], y: [neighborCenter.y], marker: { size: 13, color: '#e87967', line: { color: '#fff', width: 2 } }, hoverinfo: 'skip', name: 'Selected item' } as Data)
    return traces
  }, [view, rasterUrl, neighborCenter])

  const plotLayout = useMemo<Partial<Layout>>(() => {
    if (!view) return {}
    const b = viewBounds || view.bounds
    return {
      autosize: true, showlegend: false, dragmode: 'pan',
      margin: { l: 42, r: 16, t: 16, b: 38 },
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: '#fbfcfe',
      xaxis: { range: [b.xmin, b.xmax], showgrid: true, gridcolor: '#edf0f5', zeroline: false, title: { text: 'IMSTE 1', font: { size: 11 } } },
      yaxis: { range: [b.ymin, b.ymax], showgrid: true, gridcolor: '#edf0f5', zeroline: false, scaleanchor: 'x', scaleratio: 1, title: { text: 'IMSTE 2', font: { size: 11 } } },
      images: rasterUrl ? [{ source: rasterUrl, xref: 'x', yref: 'y', x: b.xmin, y: b.ymax, sizex: b.xmax - b.xmin, sizey: b.ymax - b.ymin, sizing: 'stretch', opacity: 1, layer: 'below' }] : [],
      shapes: [],
    }
  }, [view, viewBounds, rasterUrl, selectedId, detail])

  const refreshViewport = (event: Record<string, unknown>) => {
    const left = event['xaxis.range[0]']; const right = event['xaxis.range[1]']
    const bottom = event['yaxis.range[0]']; const top = event['yaxis.range[1]']
    if ([left, right, bottom, top].every((value) => typeof value === 'number')) {
      if (refreshTimer.current) window.clearTimeout(refreshTimer.current)
      refreshTimer.current = window.setTimeout(() => setViewBounds({ xmin: left as number, xmax: right as number, ymin: bottom as number, ymax: top as number }), 250)
    }
  }

  useEffect(() => {
    const root = plotRef.current as (HTMLDivElement & { _fullLayout?: any }) | null
    if (!root || !run || !view) return
    const handleMapClick = (click: MouseEvent) => {
      const full = root._fullLayout
      if (!full || (click.target as HTMLElement)?.closest('.modebar')) return
      const rect = root.getBoundingClientRect()
      const px = click.clientX - rect.left - full._size.l
      const py = click.clientY - rect.top - full._size.t
      if (px < 0 || py < 0 || px > full._size.w || py > full._size.h) return
      const x = full.xaxis.p2d(px); const y = full.yaxis.p2d(py)
      const span = Math.max(Math.abs((viewBounds?.xmax || 1) - (viewBounds?.xmin || 0)), Math.abs((viewBounds?.ymax || 1) - (viewBounds?.ymin || 0)))
      const maxDistance = Math.max(span * 0.025, 1e-8)
      api<{ id: string }>(`/api/runs/${run.id}/pick?x=${x}&y=${y}&max_distance=${maxDistance}`).then((picked) => setSelectedId(picked.id)).catch(() => {})
    }
    root.addEventListener('click', handleMapClick)
    return () => root.removeEventListener('click', handleMapClick)
  }, [run?.id, run?.status, view, rasterUrl, viewBounds])

  const gridCells = useMemo<Cell[]>(() => {
    const half = Math.floor(gridSize / 2)
    const cells: Cell[] = []
    for (let row = 0; row < gridSize; row++) for (let col = 0; col < gridSize; col++) {
      if (row === half && col === half) cells.push({ row, col, center: true })
      else cells.push({ row, col })
    }
    if (!selectedId || !view) return cells
    const available = cells.filter((cell) => !cell.center)
    const sorted = [...neighbors].sort((a, b) => (a.distance ?? 0) - (b.distance ?? 0))
    const maxDistance = sorted.at(-1)?.distance || 1
    const placed = new Map<string, Point>()
    for (const point of sorted) {
      const angle = Math.atan2(point.y - (neighborCenter?.y || 0), point.x - (neighborCenter?.x || 0))
      const radius = Math.min(1, (point.distance || 0) / maxDistance)
      let best: Cell | undefined; let bestScore = Infinity
      for (const cell of available) {
        if (placed.has(`${cell.row}-${cell.col}`)) continue
        const dx = cell.col - half; const dy = half - cell.row
        const cellAngle = Math.atan2(dy, dx)
        let angleDiff = Math.abs(angle - cellAngle); angleDiff = Math.min(angleDiff, Math.PI * 2 - angleDiff)
        const cellRadius = Math.hypot(dx, dy) / Math.hypot(half, half)
        const score = angleDiff + Math.abs(radius - cellRadius) * 0.65
        if (score < bestScore) { best = cell; bestScore = score }
      }
      if (best) placed.set(`${best.row}-${best.col}`, point)
    }
    return cells.map((cell) => cell.center ? cell : { ...cell, point: placed.get(`${cell.row}-${cell.col}`) })
  }, [gridSize, selectedId, neighbors, view, neighborCenter])

  const renderGraph = () => {
    const graph = detail?.graph_view
    if (!graph) return <div className="empty-detail">Select a graph to inspect its layout.</div>
    if (!graph.nodes.length) return <div className="empty-detail">This graph has no nodes.</div>
    const pad = 24; const size = 300
    const nodes = graph.nodes.map((node) => ({ ...node, px: pad + node.x * (size - pad * 2), py: pad + (1 - node.y) * (size - pad * 2) }))
    const positions = new Map(nodes.map((node) => [node.id, node]))
    return <svg className="graph-svg" viewBox={`0 0 ${size} ${size}`} role="img" aria-label="Graph layout">
      {graph.edges.map((edge, index) => { const a = positions.get(edge.source); const b = positions.get(edge.target); return a && b ? <line key={index} x1={a.px} y1={a.py} x2={b.px} y2={b.py} /> : null })}
      {nodes.map((node) => <g key={node.id}><circle cx={node.px} cy={node.py} r="7"/><text x={node.px + 9} y={node.py + 4}>{node.id}</text></g>)}
    </svg>
  }

  const busy = run && ['queued', 'running'].includes(run.status)
  return <main className="app-shell">
    <header className="topbar">
      <div className="brand-mark">i</div>
      <div><div className="brand-title">IMSTE <span>Explorer</span></div><div className="brand-subtitle">Map a dataset. Find its neighborhoods.</div></div>
      <div className="topbar-right"><span className="server-pill"><i /> Local workspace</span><button className="quiet-button" onClick={() => setShowSettings((value) => !value)}>{showSettings ? 'Hide fit settings' : 'Fit settings'}</button></div>
    </header>

    <section className="workspace-bar">
      <div className="dataset-select"><label htmlFor="dataset-select">DATASET</label><select id="dataset-select" value={datasetId} onChange={(e) => { setDatasetId(e.target.value); setSelectedId(''); setViewBounds(null); setNeighborCenter(null); setTargetColumn('') }}><option value="">Choose a dataset</option>{datasets.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.item_count.toLocaleString()} {item.modality}</option>)}</select></div>
      {dataset && <div className="dataset-summary"><span className={`modality-tag ${dataset.modality}`}>{dataset.modality}</span><span>{dataset.item_count.toLocaleString()} items</span><span>{dataset.metadata_columns.length} metadata fields</span></div>}
      {dataset && <div className="run-select"><label htmlFor="run-select">RUN</label><select id="run-select" value={runId} onChange={(e) => { setRunId(e.target.value); setSelectedId(''); setViewBounds(null); setNeighborCenter(null) }}><option value="">No run yet</option>{runs.map((item) => <option key={item.id} value={item.id}>{new Date(item.created_at).toLocaleString()} · {item.status} · {item.id.slice(0, 6)}</option>)}</select></div>}
      <form className="upload-inline" onSubmit={uploadDataset}>
        <select value={modality} onChange={(e) => setModality(e.target.value as typeof modality)} aria-label="Upload modality"><option value="text">Text</option><option value="image">Images</option><option value="graph">Graphs</option></select>
        {modality === 'text' && <><input className="column-input" value={textColumn} onChange={(e) => setTextColumn(e.target.value)} aria-label="Text column" title="Text column name" placeholder="text column"/><input className="column-input id-column" value={idColumn} onChange={(e) => setIdColumn(e.target.value)} aria-label="ID column" title="ID column name (optional)" placeholder="ID column"/></>}
        <label className="file-button">{upload?.name || 'Choose file'}<input type="file" accept={fileKind(modality)} onChange={(e) => setUpload(e.target.files?.[0] || null)} /></label>
        <button className="secondary-button" type="submit" disabled={!upload || uploading}>{uploading ? 'Importing…' : 'Import'}</button>
      </form>
      {dataset && <button className="primary-button" onClick={startFit} disabled={fitting || !!busy}>{fitting || busy ? 'Fitting…' : 'Run IMSTE'} <span>↗</span></button>}
    </section>

    {error && <div className="error-banner"><span>{error}</span><button onClick={() => setError('')}>Dismiss</button></div>}
    {showSettings && dataset && <section className="settings-panel">
      <div className="settings-heading"><div><h2>Fit configuration</h2><p>Settings are saved with each run.</p></div><button onClick={() => setEstimator(Object.fromEntries(parameters.map((parameter) => [parameter.name, parameter.default])))}>Reset defaults</button></div>
      <div className="settings-content">
        <div className="settings-group"><h3>Vectorizer</h3>{dataset.modality === 'graph' ? <>
          <Field label="Radius" value={vectorizer.radius ?? 2} onChange={(value) => setVectorizer((v) => ({ ...v, radius: value }))} kind="number" />
          <Field label="Distance" value={vectorizer.distance ?? 3} onChange={(value) => setVectorizer((v) => ({ ...v, distance: value }))} kind="number" />
          <Field label="Bits" value={vectorizer.nbits ?? 12} onChange={(value) => setVectorizer((v) => ({ ...v, nbits: value }))} kind="number" />
          <Field label="Parallel" value={vectorizer.parallel ?? false} onChange={(value) => setVectorizer((v) => ({ ...v, parallel: value }))} kind="boolean" />
        </> : <>
          <Field label="Model ID" value={vectorizer.model_name ?? 'google/embeddinggemma-2'} onChange={(value) => setVectorizer((v) => ({ ...v, model_name: value }))} kind="string" />
          <Field label="Batch size" value={vectorizer.batch_size ?? 32} onChange={(value) => setVectorizer((v) => ({ ...v, batch_size: value }))} kind="number" />
          <Field label="Device" value={vectorizer.device ?? 'auto'} onChange={(value) => setVectorizer((v) => ({ ...v, device: value }))} kind="choice" choices={['auto', 'cpu', 'cuda', 'mps']} />
        </>}</div>
        <div className="settings-group"><h3>Supervision</h3><label className="field target-field"><span>Metadata target</span><select value={targetColumn} onChange={(e) => setTargetColumn(e.target.value)}><option value="">Unsupervised</option>{dataset.metadata_columns.map((column) => <option key={column} value={column}>{column}</option>)}</select><small>Choose a metadata column when label_strength or target_strength is positive.</small></label></div>
        <div className="settings-group estimator-group"><h3>IMSTE estimator</h3><div className="parameter-grid">{parameters.map((parameter) => <Field key={parameter.name} label={parameter.name} value={estimator[parameter.name] ?? parameter.default} kind={parameter.kind} onChange={(value) => setEstimator((current) => ({ ...current, [parameter.name]: value }))} />)}</div></div>
      </div>
    </section>}

    {busy && <div className="progress-card"><div className="progress-copy"><span>{run?.stage || 'Preparing'}</span><b>{Math.round((run?.progress || 0) * 100)}%</b></div><div className="progress-track"><i style={{ width: `${Math.max(4, (run?.progress || 0) * 100)}%` }} /></div><small>Vectorization and fitting run on this server. You can keep this page open while the job completes.</small></div>}
    {run?.status === 'failed' && <div className="error-banner"><span>Run failed: {run.error || run.stage}</span></div>}

    <section className="explorer-heading"><div><div className="eyebrow">EMBEDDING WORKSPACE</div><h1>{dataset ? dataset.name : 'Explore your data'}</h1><p>{dataset ? 'Select a point to follow its neighborhood from the map to the original item.' : 'Import text, images, or graphs to build your first IMSTE map.'}</p></div>{run?.status === 'succeeded' && <div className="fit-badge"><span className="check">✓</span><span>Embedding ready<br/><b>{pickedCount.toLocaleString()} visible points</b></span></div>}</section>

    <section className="panels">
      <article className="panel global-panel">
        <PanelHeading index="A" title="Global view" subtitle="Zoomable embedding" trailing={run?.status === 'succeeded' ? <span className="renderer-tag">{rasterUrl ? 'DATASHADER' : 'PLOTLY WEBGL'}</span> : null} />
        <div className="global-plot">
          {run?.status === 'succeeded' && view ? <Plot
            ref={(node: any) => { plotRef.current = node?.el || node || null }}
            data={plotData} layout={plotLayout} config={{ responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d'] }}
            onRelayout={refreshViewport as any}
            style={{ width: '100%', height: '100%' }} useResizeHandler
          /> : <div className="empty-map"><div className="map-orbit orbit-one"/><div className="map-orbit orbit-two"/><div className="map-center">{loading ? 'Loading map…' : dataset ? 'Run IMSTE to create a map' : 'Your map will appear here'}</div></div>}
          {selectedId && <div className="selection-chip"><span className="selection-dot"/>Selected <b>{selectedId}</b></div>}
        </div>
        <div className="panel-footer"><span>Each point is one source item</span><span>Click the map to select · drag to pan</span></div>
      </article>

      <article className="panel neighborhood-panel">
        <PanelHeading index="B" title="Neighborhood" subtitle="Nearby items, arranged by direction" trailing={<div className="grid-controls"><select value={gridSize} onChange={(e) => setGridSize(Number(e.target.value))} aria-label="Grid size">{[5, 7, 9, 11].map((size) => <option key={size} value={size}>{size}×{size}</option>)}</select><select value={gridShape} onChange={(e) => setGridShape(e.target.value as typeof gridShape)} aria-label="Grid shape"><option value="square">Square</option><option value="hex">Hex</option></select></div>} />
        <div className={`neighborhood-grid ${gridShape}`} style={{ '--grid-size': gridSize } as React.CSSProperties}>
          {gridCells.map((cell) => {
            const point = cell.center ? undefined : cell.point
            return <button key={`${cell.row}-${cell.col}`} className={`neighbor-cell ${cell.center ? 'center-cell' : ''} ${point ? 'has-point' : ''} ${selectedId === point?.id ? 'is-selected' : ''} ${gridShape === 'hex' ? 'hex-cell' : ''}`} style={{ gridRow: cell.row + 1, gridColumn: cell.col + 1, transform: gridShape === 'hex' && cell.row % 2 ? 'translateX(14%)' : undefined }} onClick={() => cell.center ? undefined : point && setSelectedId(point.id)} title={point ? `${point.id} · ${point.distance?.toPrecision(3) || ''}` : cell.center ? 'Selected item' : 'No item in this direction'} disabled={!cell.center && !point}>
              {cell.center ? selectedId ? <><div className="center-instance"><NeighborPreview item={sourcePreviews[selectedId] || detail} /></div><small>{selectedId.slice(0, 12)}</small></> : <><span className="center-cross">✦</span><small>SELECT</small></> : point ? <><NeighborPreview item={sourcePreviews[point.id]} /><small>{point.id.slice(0, 10)}</small></> : <span className="empty-cell-dot"/>}
            </button>
          })}
        </div>
        <div className="panel-footer"><span>{selectedId ? `${neighbors.length} nearest neighbors` : 'Select a point to populate the grid'}</span><span>Closer items appear near the center</span></div>
      </article>

      <article className="panel detail-panel">
        <PanelHeading index="C" title="Selected item" subtitle={detail ? `ID · ${detail.id}` : 'Original dataset record'} trailing={detail?.modality === 'graph' ? <select value={graphLayout} onChange={(e) => setGraphLayout(e.target.value)} aria-label="Graph layout">{availableGraphLayouts.map((layout) => <option key={layout} value={layout}>{layout === 'dot' ? 'Graphviz dot' : 'Kamada–Kawai'}</option>)}</select> : null} />
        <div className="detail-content">
          {!detail ? <div className="empty-detail"><div className="detail-placeholder">↖</div><span>Choose an item from the map or neighborhood.</span></div> : detail.modality === 'image' ? <div className="image-detail"><img src={detail.asset_url} alt={`Dataset item ${detail.id}`} /><div className="detail-caption">{detail.id}</div></div> : detail.modality === 'text' ? <div className="text-detail"><div className="quote-mark">“</div><p>{detail.text}</p><span className="detail-caption">{detail.id}</span></div> : renderGraph()}
        </div>
        {detail && <div className="metadata-list"><div className="metadata-title">ITEM DETAILS</div>{Object.entries(detail.metadata || {}).slice(0, 8).map(([key, value]) => <div className="metadata-row" key={key}><span>{key}</span><b>{String(value)}</b></div>)}</div>}
        <div className="panel-footer"><span>{detail ? detail.modality.toUpperCase() : 'SOURCE PREVIEW'}</span>{detail?.modality === 'graph' && <span>{String(detail.metadata?.node_count ?? 0)} nodes · {String(detail.metadata?.edge_count ?? 0)} edges</span>}</div>
      </article>
    </section>
    <footer className="app-footer"><span>IMSTE Explorer · self-hosted workspace</span><span>Data and embeddings remain on this server</span></footer>
  </main>
}

function Field({ label, value, onChange, kind, choices }: { label: string; value: unknown; onChange: (value: unknown) => void; kind: string; choices?: string[] }) {
  if (kind === 'bool' || kind === 'boolean') return <label className="field boolean-field"><span>{label}</span><input type="checkbox" checked={Boolean(value)} onChange={(e) => onChange(e.target.checked)} /></label>
  if (kind === 'choice' && choices) return <label className="field"><span>{label}</span><select value={String(value)} onChange={(e) => onChange(e.target.value)}>{choices.map((choice) => <option key={choice}>{choice}</option>)}</select></label>
  if (typeof value === 'boolean') return <label className="field boolean-field"><span>{label}</span><input type="checkbox" checked={value} onChange={(e) => onChange(e.target.checked)} /></label>
  if (kind === 'json') return <JsonField label={label} value={value} onChange={onChange} />
  const optionalNumber = kind === 'NoneType'
  return <label className="field"><span>{label}</span><input type={kind === 'int' || kind === 'float' || typeof value === 'number' || optionalNumber ? 'number' : 'text'} step={kind === 'float' || (typeof value === 'number' && !Number.isInteger(value)) ? 'any' : '1'} value={value === null ? '' : String(value)} placeholder={value === null ? 'None' : ''} onChange={(e) => {
    const raw = e.target.value
    if (raw === '' && value === null) onChange(null)
    else if (kind === 'int' || kind === 'float' || typeof value === 'number' || optionalNumber) onChange(raw === '' ? null : Number(raw))
    else onChange(raw)
  }} /></label>
}

function JsonField({ label, value, onChange }: { label: string; value: unknown; onChange: (value: unknown) => void }) {
  const [draft, setDraft] = useState<string>(value == null ? '' : JSON.stringify(value) ?? '')
  const [invalid, setInvalid] = useState(false)
  useEffect(() => { setDraft(value == null ? '' : JSON.stringify(value) ?? ''); setInvalid(false) }, [value])
  return <label className="field json-field"><span>{label} (JSON)</span><textarea value={draft} placeholder="Optional matrix, e.g. [[0, 0], [1, 1]]" aria-invalid={invalid} onChange={(event) => setDraft(event.target.value)} onBlur={() => {
    if (!draft.trim()) { onChange(null); setInvalid(false); return }
    try { onChange(JSON.parse(draft)); setInvalid(false) } catch { setInvalid(true) }
  }} />{invalid && <small>Enter valid JSON.</small>}</label>
}

function PanelHeading({ index, title, subtitle, trailing }: { index: string; title: string; subtitle: string; trailing?: React.ReactNode }) {
  return <div className="panel-heading"><div className="panel-heading-main"><span className="panel-index">{index}</span><div><h2>{title}</h2><p>{subtitle}</p></div></div>{trailing}</div>
}

const NeighborPreview = memo(function NeighborPreview({ item }: { item?: Item }) {
  if (!item) return <span className="preview-loading">…</span>
  if (item.modality === 'image') return <img className="neighbor-image" src={item.asset_url} alt={`Image ${item.id}`} loading="lazy" />
  if (item.modality === 'graph') return <MiniGraph graph={item.graph_view} label={item.id} />
  return <span className="neighbor-text" title={item.text}>{item.text || 'Empty text'}</span>
})

const MiniGraph = memo(function MiniGraph({ graph, label }: { graph?: Item['graph_view']; label: string }) {
  if (!graph?.nodes.length) return <span className="neighbor-graph-empty">∅</span>
  const nodes = graph.nodes.slice(0, 80).map((node) => ({ ...node, px: 5 + node.x * 90, py: 5 + (1 - node.y) * 90 }))
  const shown = new Set(nodes.map((node) => node.id))
  const positions = new Map(nodes.map((node) => [node.id, node]))
  return <svg className="neighbor-graph" viewBox="0 0 100 100" role="img" aria-label={`Graph preview ${label}`}>
    {graph.edges.map((edge, index) => {
      if (!shown.has(edge.source) || !shown.has(edge.target)) return null
      const a = positions.get(edge.source)!; const b = positions.get(edge.target)!
      return <line key={index} x1={a.px} y1={a.py} x2={b.px} y2={b.py} />
    })}
    {nodes.map((node) => <circle key={node.id} cx={node.px} cy={node.py} r="2.8" />)}
  </svg>
})

export default App
