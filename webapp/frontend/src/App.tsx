import { PathOverlay } from './PathOverlay'
import { pickVisibleMarker } from './mapPicking'
import { pathBands, type PathRange } from './pathOverview'
import { pathBounds, pathMatches, pathProgress, type MapPath, type PathShape } from './mapPath'
import { rangeStyle } from './rangeStyle'
import { nearestVisiblePoints } from './visibleNeighbors'
import { formatDuration } from './formatDuration'
import { datasetChoices } from './datasetPicker'
import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Plot from 'react-plotly.js'
import Plotly from 'plotly.js/dist/plotly'
import { easeViewport, fitViewportAspect, viewportTargets, viewportHasMotion, resizeMilestones, interpolateBounds, VIEWPORT_TRANSITION_MS } from './viewportTransition'
import type { Data, Layout } from 'plotly.js'
import { VectorDetail, VectorThumbnail } from './VectorDetail'
import { ServerCard } from './ServerCard'
import { MapAppearanceSlider } from './MapAppearanceSlider'
import { findSavedFit } from './fitReuse'
import { ClassLegend } from './ClassLegend'
import { StudioProgress, RunQualitySummary, type RunQuality } from './StudioProgress'
import { GraphvizDetail } from './GraphViewport'
import { ForceGraphDetail } from './ForceGraphDetail'
import { ForceLayoutSettings, useForceLayoutOptions } from './ForceLayoutSettings'
import { EXPLORER_PALETTE as CLASS_PALETTE, PALETTES, AGREEMENT_PALETTES, loadAppearance, saveAppearance, markerLine, paletteColor, contrastMarkerDiameter, agreementMarkerDiameter, labelAgreementColor, labelAgreementColors, labelAgreementMode, labelAgreementColumn, resolveLabelAgreementColumn, agreementHover, SIZE_REFERENCE } from './plotlyAppearance'
import type { Outline, PaletteId, AgreementPaletteId } from './plotlyAppearance'
import { graphLabelColor } from './graphLabelColor'
import { isRetiredFitOption, loadExplorerSession, saveExplorerSession, withoutRetiredFitOptions } from './explorerSession'
import { version as explorerVersion } from '../package.json'

type Dataset = { id: string; name: string; modality: 'text' | 'image' | 'graph' | 'tabular'; item_count: number; metadata_columns: string[]; created_at: string; picker_hidden?: boolean }
type DatasetSummary = { total: number; labeled: number; class_column: string; name_column: string | null; classes: { value: string; name: string; count: number }[] }
type Run = { id: string; dataset_id: string; name?: string | null; status: string; progress: number; stage: string; error?: string; feature_path?: string | null; created_at: string; updated_at?: string; settings: { embedding_transitions?: number; local_refinement_result?: { applied: boolean; seconds: number }; bridge_cluster_count?: number; multilevel_level_sizes?: number[]; viewport_refit?: { source_run_id: string; bounds: Bounds; count: number; depth?: number; root_run_id?: string; root_bounds?: Bounds }; vectorizer: Record<string, unknown>; estimator: Record<string, unknown>; target_column?: string | null; preprocess_id?: string | null; tuning?: { task: 'classification' | 'regression'; n_samples: number; n_initial_points: number; coverage_weight: number; scoring: string }; tuning_progress?: { completed: number; total: number; best_score: number; best_objective: number; best_params: Record<string, unknown> }; tuning_results?: { task: 'classification' | 'regression'; scoring: string; best_score: number; best_accuracy?: number; best_r2?: number; best_mae?: number; best_rmse?: number; best_spearman?: number; best_coverage: number; best_objective: number; best_params: Record<string, unknown> } } }
type Preprocess = { id: string; dataset_id: string; status: string; progress: number; stage: string; error?: string; created_at: string; updated_at?: string; settings: Record<string, unknown> }
type Parameter = { name: string; default: unknown; kind: string }
type FitEmphasis = { value: number; label: string; estimator: Record<string, unknown> }
type Point = { id: string; row?: number; x: number; y: number; metadata: Record<string, unknown>; cluster?: number; distance?: number; word_count?: number; item_size?: number }
type OutlierPoint = Point & { lof: number; rank: number; mutual_neighbors: number }
type OutlierResponse = { visible_count: number; k: number; outliers: OutlierPoint[] }
type AgreementCategory = 'shared' | 'false' | 'missing'
type AgreementPoint = Point & { category: AgreementCategory; source_rank: number | null; map_rank: number | null; source_distance: number; map_distance: number }
type AgreementResponse = { k: number; shared: number; total: number; metric: string; item_id: string; neighbors: AgreementPoint[] }
const SELECTED_INSTANCE_BLUE = '#2874c6'
const AGREEMENT_GROUPS: { category: AgreementCategory; label: string; color: string; description: string }[] = [
  { category: 'shared', label: 'Shared', color: '#00b83c', description: 'Close in both spaces' },
  { category: 'false', label: 'False neighbors', color: '#f00028', description: 'Close only on the map' },
  { category: 'missing', label: 'Missing neighbors', color: '#ff7900', description: 'Close only in input space' },
]
type Bounds = { xmin: number; xmax: number; ymin: number; ymax: number }
type View = { visible_count: number; bounds: Bounds; points?: Point[] }
type LiveStage = "optimization" | "refinement" | "resizing"
type LiveView = View & { generation: string; epoch: number; total_epochs: number; sequence: number; stage: LiveStage; step: number; stage_steps: number }
type LiveFrame = Pick<LiveView, "generation" | "epoch" | "total_epochs" | "sequence" | "stage" | "step" | "stage_steps"> & { runId: string }
function liveFrameFor(runId: string, frame: LiveView): LiveFrame {
  return { runId, generation: frame.generation, epoch: frame.epoch, total_epochs: frame.total_epochs,
    sequence: frame.sequence, stage: frame.stage, step: frame.step, stage_steps: frame.stage_steps }
}
type Item = { id: string; modality: string; text?: string; vector?: number[]; feature_names?: string[]; metadata?: Record<string, unknown>; asset_url?: string; graph_svg_url?: string; force_graph?: { directed?: boolean; nodes: { id: string; label?: string; node_type?: string; focal?: boolean }[]; edges: { source: string; target: string; label?: string }[] }; graph_view?: { directed?: boolean; nodes: { id: string; x: number; y: number; label?: string; metadata?: Record<string, unknown> }[]; edges: { source: string; target: string; label?: string }[] } }
type Cell = { row: number; col: number; point?: Point; center?: boolean }
type NeighborResponse = { center: { id: string; x: number; y: number; metadata?: Record<string, unknown>; cluster?: number; word_count?: number; item_size?: number }; neighbors: Point[]; legend_filtered?: boolean }

const api = async <T,>(url: string, init?: RequestInit): Promise<T> => {
  const response = await fetch(url, init)
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`
    try { message = (await response.json()).detail || message } catch { /* keep status */ }
    throw new Error(message)
  }
  return response.json() as Promise<T>
}

const CLUSTER_COLUMN = '@imste/cluster'
const AGREEMENT_COLUMN = '@imste/agreement'
type AgreementColorResponse = { status: 'running' | 'ready' | 'error'; k: number; metric: string; values?: number[]; progress?: number; message?: string; started_at?: string }
function clusterLabel(cluster?: number) {
  return cluster === undefined ? '' : `Cluster ${cluster}`
}
function pointCategory(point: Point, colorColumn: string) {
  return colorColumn === CLUSTER_COLUMN ? clusterLabel(point.cluster) : String(point.metadata?.[colorColumn] ?? '')
}

const PRIMARY_IMSTE_PARAMETERS = [
  'n_msts', 'n_epochs',
] as const

const PARAMETER_LABELS: Record<string, string> = {
  n_msts: 'Minimum spanning trees',
  n_epochs: 'Fit epochs',
  group_pca_init: 'One-time PCA group placement',
  coarse_landmark_layout: 'MST landmark layout',
  coarse_landmark_power: 'Landmark distance power',
  coarse_landmark_fade: 'Landmark fade fraction',
  coarse_landmark_patch_scale: 'Local chart scale',
  point_false_neighbor_repair: 'Repair false neighbours after fitting',
  point_false_neighbor_min_distance: 'Point repair distance floor',
  point_false_neighbor_max_samples: 'Point repair row limit',
  negative_ratio: 'Negatives per positive',
  learning_rate: 'Learning rate',
  lambda_rep: 'Repulsion weight',
  coarse_antifold_weight: 'Legacy anti-fold weight',
  neighbor_repair: 'Centroid neighbour repair',
  neighbor_repair_neighbors: 'Repair neighbours (k)',
  neighbor_repair_min_mutual: 'Minimum original mutual neighbours',
  use_mst_sampling: 'Sample later tree edges',
  mst_sampling_mode: 'Sampling unit (edges or trees)',
  mst_later_edge_budget: 'Later-edge budget (first-tree equivalents)',
  mst_sampling_threshold: 'Sample above this tree count',
  sampled_msts_per_epoch: 'Trees per epoch (tree mode only)',
  label_strength: 'classification_target_strength',
  target_strength: 'regression_target_strength',
}

function savedFitOptions(values: Record<string, unknown> = {}): Record<string, unknown> {
  // Runs predating the landmark recipe did not record these old implicit defaults.
  const recorded = { local_refinement: false, ...values }
  return Object.hasOwn(values, 'coarse_landmark_layout') ? recorded : {
    coarse_landmark_layout: false, coarse_landmark_patch_scale: 0,
    point_false_neighbor_repair: false, coarse_false_neighbor_weight: 0,
    n_epochs: 999, negative_ratio: 5, learning_rate: .05, lambda_rep: .5,
    ...recorded,
  }
}

function displayedFitValue(values: Record<string, unknown>, parameter: Parameter) {
  const value = values[parameter.name]
  if ((parameter.name === 'random_state' || parameter.name === 'n_levels') && value === null) return null
  if (parameter.name === 'n_levels' && value === undefined && values.multilevel_init === false) return 0
  return values[parameter.name] ?? parameter.default
}

function remember<K, V>(cache: Map<K, V>, key: K, value: V, limit: number) {
  cache.delete(key)
  cache.set(key, value)
  while (cache.size > limit) cache.delete(cache.keys().next().value as K)
}

type TextFolder = { name: string; documents: { file: File; path: string }[] }
type SavedMapEntry = { id: string; dataset_id: string; dataset_name: string; modality: Dataset['modality']; name: string; count: number; created_at: string; input_details?: string; fit_details?: string }
type IntakePreview = { modality: Dataset['modality'] | 'layout'; count: number; counts?: Record<string, number>; columns: string[]; files?: string[]; thumbnails?: string[]; samples?: Record<string, string>[]; text_column?: string; id_column?: string; label_column?: string; ambiguous: string[]; alternatives: string[] }
const DATA_TYPES = { text: 'Text', image: 'Images', graph: 'Graphs', tabular: 'Tabular', layout: 'Saved 2D layout' } as const
const IMAGE_FILE = /\.(png|jpe?g|webp|gif|bmp|tiff?)$/i
const TEXT_FILE = /\.(txt|md|tex)$/i

function conventionalLabelColumn(columns: string[]) {
  const normalized = (column: string) => column.toLowerCase().replace(/[^a-z0-9]/g, '')
  const names = new Map(columns.map((column) => [normalized(column), column]))
  for (const name of ['label', 'labels', 'class', 'classes', 'target', 'category', 'categories', 'groundtruth', 'gt', 'digit', 'y']) {
    if (names.has(name)) return names.get(name)!
  }
  return columns.find((column) => /^(label|class|target|category)/.test(normalized(column))) || ''
}

function hexCellStyle(row: number, col: number, diameter: number): React.CSSProperties {
  const radius = Math.floor(diameter / 2)
  const validCols = Array.from({ length: diameter }, (_, index) => index)
    .filter((candidate) => Math.abs((candidate - radius) + (row - radius)) <= radius)
  const cellUnit = 100 / diameter
  const positionInRow = validCols.indexOf(col)
  const rowStart = ((diameter - validCols.length) / 2) * cellUnit
  const left = rowStart + positionInRow * cellUnit
  return {
    position: 'absolute',
    left: `calc(${left}% + 1.5px)`,
    top: `calc(${row * cellUnit}% + 1.5px)`,
    width: `calc(${cellUnit}% - 3px)`,
    height: `calc(${cellUnit}% - 3px)`,
  }
}

type CardId = 'sidebar' | 'data' | 'dataset' | 'embedding' | 'imste' | 'display' | 'map' | 'neighborhood' | 'item' | 'tuning'
const COLLAPSED_CARDS_KEY = 'imste-explorer-collapsed-cards'

function CardCaret({ title, collapsed, onToggle, compactIcon }: {
  title: string; collapsed: boolean; onToggle: () => void; compactIcon?: React.ReactNode
}) {
  const label = `${collapsed ? 'Expand' : 'Collapse'} ${title}`
  return <button className="card-caret" type="button" onClick={onToggle} aria-expanded={!collapsed} aria-label={label} title={label}>
    {collapsed && compactIcon ? compactIcon : <svg className="card-chevron" aria-hidden="true" viewBox="0 0 12 8"><path d="m2 2 4 4 4-4" /></svg>}
  </button>
}

function App() {
  const [collapsedCards, setCollapsedCards] = useState<ReadonlySet<CardId>>(() => {
    try {
      const saved: unknown = JSON.parse(sessionStorage.getItem(COLLAPSED_CARDS_KEY) ?? '[]')
      return new Set(Array.isArray(saved) ? saved : [])
    } catch { return new Set() }
  })
  useEffect(() => {
    try { sessionStorage.setItem(COLLAPSED_CARDS_KEY, JSON.stringify([...collapsedCards])) } catch { /* Storage is optional. */ }
  }, [collapsedCards])
  const toggleCard = (id: CardId) => {
    setCollapsedCards((current) => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }
  const cardCaret = (id: CardId, title: string) => <CardCaret title={title} collapsed={collapsedCards.has(id)}
    compactIcon={id === 'neighborhood' ? <StudioIcon name="grid" /> : id === 'map' ? <StudioIcon name="map2d" /> : id === 'item' ? <StudioIcon name="file" /> : undefined}
    onToggle={() => toggleCard(id)} />
  const [initialSession] = useState(loadExplorerSession)
  const [datasetsLoaded, setDatasetsLoaded] = useState(false)
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [datasetId, setDatasetId] = useState(initialSession.datasetId)
  const dataset = datasets.find((entry) => entry.id === datasetId)
  const uniqueDatasetChoices = useMemo(() => datasetChoices(datasets, datasetId), [datasets, datasetId])
  const [runs, setRuns] = useState<Run[]>([])
  const [runId, setRunId] = useState(initialSession.runId)
  const [startMode, setStartMode] = useState<'pipeline' | 'existing'>(initialSession.startMode)
  const [setupMode, setSetupMode] = useState<'open' | 'create' | 'closed'>(initialSession.runId ? 'closed' : initialSession.datasetId ? 'create' : 'open')
  const [mapCatalog, setMapCatalog] = useState<SavedMapEntry[]>([])
  const [mapSearch, setMapSearch] = useState('')
  const [expandedMapGroups, setExpandedMapGroups] = useState<Record<string, boolean>>({})
  const savedMapGroups = useMemo(() => {
    const query = mapSearch.trim().toLowerCase()
    const groups = new Map<string, { entry: SavedMapEntry; total: number; maps: SavedMapEntry[] }>()
    for (const entry of mapCatalog) {
      let group = groups.get(entry.dataset_id)
      if (!group) { group = { entry, total: 0, maps: [] }; groups.set(entry.dataset_id, group) }
      group.total++
      if ([entry.dataset_name, entry.name, DATA_TYPES[entry.modality], entry.count, entry.created_at,
        new Date(entry.created_at).toLocaleDateString(), entry.input_details, entry.fit_details].join(' ').toLowerCase().includes(query)) group.maps.push(entry)
    }
    return [...groups.values()].filter(group => group.maps.length > 0)
  }, [mapCatalog, mapSearch])
  const [catalogLoading, setCatalogLoading] = useState(false)
  const [openingMap, setOpeningMap] = useState(false)
  const [deletingMapId, setDeletingMapId] = useState<string | null>(null)
  const [datasetSample, setDatasetSample] = useState<{ id: string; items: Item[] } | null>(null)
  const [intakePreview, setIntakePreview] = useState<IntakePreview | null>(null)
  const [intakeLoading, setIntakeLoading] = useState(false)
  const [intakeWarning, setIntakeWarning] = useState('')
  const [labelColumn, setLabelColumn] = useState('')
  const intakeSequence = useRef(0)
  const createRunId = useRef('')
  const [workspaceRevision, refreshWorkspace] = useState(0)
  const [savedInputs, setSavedInputs] = useState<{ datasetId: string; entries: Preprocess[] } | null>(null)
  const [preprocess, setPreprocess] = useState<Preprocess | null>(null)
  const [representationSource, setRepresentationSource] = useState<'saved' | 'new'>('new')
  const [pendingPreprocessId, setPendingPreprocessId] = useState(initialSession.preprocessId)
  const [preprocessing, setPreprocessing] = useState(false)
  const [restoringPipelineConfiguration, setRestoringPipelineConfiguration] = useState(false)
  const run = runs.find((entry) => entry.id === runId)
  const [generalParameters, setGeneralParameters] = useState<Parameter[]>([])
  const [imageParameters, setImageParameters] = useState<Parameter[]>([])
  const [fitEmphasis, setFitEmphasis] = useState<FitEmphasis[]>([])
  const parameters = dataset?.modality === 'image' ? imageParameters : generalParameters
  const [estimator, setEstimator] = useState<Record<string, unknown>>(initialSession.estimator)
  const [vectorizer, setVectorizer] = useState<Record<string, unknown>>(initialSession.vectorizer)
  const [targetColumn, setTargetColumn] = useState(initialSession.targetColumn)
  const [showTargetLabels, setShowTargetLabels] = useState(initialSession.showTargetLabels)
  const [savedColorColumn, setColorColumn] = useState(initialSession.colorColumn)
  const [clusterColorsAvailable, setClusterColorsAvailable] = useState(false)
  const clusterCount = clusterColorsAvailable && run?.status === 'succeeded' ? run.settings.bridge_cluster_count ?? 0 : 0
  const agreementColorAvailable = run?.status === 'succeeded' && !!run.feature_path
  const columns = dataset?.metadata_columns ?? []
  const combinedColumn = labelAgreementColumn(savedColorColumn)
  const combinedValid = !!combinedColumn && columns.includes(combinedColumn)
  const coloringLabelAgreement = combinedValid && agreementColorAvailable
  const colorColumn = combinedColumn ? (combinedValid ? combinedColumn : '')
    : (savedColorColumn === CLUSTER_COLUMN && !clusterCount) || (savedColorColumn === AGREEMENT_COLUMN && !agreementColorAvailable) ? '' : savedColorColumn
  const combinedOptionColumn = resolveLabelAgreementColumn(savedColorColumn, columns, targetColumn, conventionalLabelColumn(columns))
  const colorSelection = coloringLabelAgreement ? savedColorColumn : colorColumn
  const coloringAgreement = colorColumn === AGREEMENT_COLUMN
  const agreementColorCache = useRef(new Map<string, AgreementColorResponse>())
  const [agreementColorState, setAgreementColorState] = useState<{ runId: string; response: AgreementColorResponse } | null>(null)
  const coloringClusters = colorColumn === CLUSTER_COLUMN
  const [metadataCategories, setCategoryValues] = useState<string[]>([])
  const categoryValues = useMemo(() => coloringClusters
    ? Array.from({ length: clusterCount }, (_, i) => clusterLabel(i + 1))
    : metadataCategories, [coloringClusters, clusterCount, metadataCategories])
  const groupedColors = !coloringAgreement && !!colorColumn && categoryValues.length > 0
    && (coloringClusters || categoryValues.length <= CLASS_PALETTE.length)
  const neighborhoodLabelColumn = [colorColumn, targetColumn, conventionalLabelColumn(columns)].find((column) => column && columns.includes(column)) ?? ''
  const qualityColumn = columns.includes(colorColumn) ? colorColumn : ''
  const qualityUrl = run?.status === 'succeeded'
    ? `/api/runs/${encodeURIComponent(run.id)}/quality${qualityColumn ? `?column=${encodeURIComponent(qualityColumn)}` : ''}`
    : ''
  const [quality, setQuality] = useState<{ url: string; data?: RunQuality } | null>(null)
  useEffect(() => {
    if (!qualityUrl) return
    let live = true
    api<RunQuality>(qualityUrl)
      .then((data) => { if (live) setQuality({ url: qualityUrl, data }) })
      .catch(() => { if (live) setQuality({ url: qualityUrl }) })
    return () => { live = false }
  }, [qualityUrl])

  const neighborhoodLabelKey = JSON.stringify([dataset?.id, neighborhoodLabelColumn])
  const [fallbackLabels, setFallbackLabels] = useState<{ key: string; categories: string[] } | null>(null)
  const neighborhoodCategories = neighborhoodLabelColumn === colorColumn ? categoryValues
    : fallbackLabels?.key === neighborhoodLabelKey ? fallbackLabels.categories : []
  const labelsAvailable = !!neighborhoodLabelColumn
  const labelsChecked = labelsAvailable && showTargetLabels
  const [largestClass, setLargestClass] = useState<string | null>(null)
  const [datasetSummary, setDatasetSummary] = useState<DatasetSummary | null>(null)
  const [showDatasetStats, setShowDatasetStats] = useState(initialSession.showDatasetStats)
  const [hiddenCategories, setHiddenCategories] = useState<string[]>(initialSession.hiddenCategories)
  const [selectedCategories, setSelectedCategories] = useState<string[] | null>(initialSession.selectedCategories)
  const [refitStarting, setRefitStarting] = useState(false)
  const [pendingRefitId, setPendingRefitId] = useState<string | null>(null)
  const [mapMotion, setMapMotion] = useState<'loading' | 'animating' | null>(null)
  const pendingRefitRun = runs.find((entry) => entry.id === pendingRefitId)
  const progressRun = pendingRefitRun ?? run
  const [liveFrame, setLiveFrame] = useState<LiveFrame | null>(null)
  const liveFrameRef = useRef<LiveFrame | null>(null)
  const previewActive = !!run && ["queued", "running", "paused", "stopping"].includes(run.status) && !run.settings.tuning && (run.settings.embedding_transitions ?? 4) > 0
  const previewMorphing = useRef(false)
  const previewActiveRef = useRef(previewActive)
  previewActiveRef.current = previewActive
  // Only replay a fit that this view actually observed running; reopening an
  // ordinary saved map must never replay its transient optimization history.
  const previewSession = useRef<string | null>(null)
  if (previewActive && run) previewSession.current = run.id
  else if (previewSession.current !== run?.id) previewSession.current = null
  const finalizingPreview = run?.status === 'succeeded' && previewSession.current === run.id
  const viewportBusy = refitStarting || !!pendingRefitId || !!mapMotion || finalizingPreview
  const activeRunRef = useRef(runId)
  activeRunRef.current = runId
  const transitionSequence = useRef(0)
  const localRefit = run?.settings.viewport_refit
  const globalRefitSource = localRefit?.root_run_id ?? localRefit?.source_run_id
  const nestedRefit = !!localRefit && globalRefitSource !== localRefit.source_run_id
  // Remember the exact last visited child (including nested refits reached
  // directly from the root). Saved direct children provide a refresh fallback.
  const forwardRefits = useRef(new Map<string, string>())
  const visitedViewports = useRef(new Map<string, Bounds>())
  const rememberedChildId = forwardRefits.current.get(runId)
  const savedForward = runs.find(entry => entry.id === rememberedChildId && entry.status === 'succeeded'
    && entry.settings.viewport_refit && (entry.settings.viewport_refit.source_run_id === runId || entry.settings.viewport_refit.root_run_id === runId))
    ?? runs.find(entry => entry.status === 'succeeded' && entry.settings.viewport_refit?.source_run_id === runId)
  const [forceOptions, setForceOptions] = useForceLayoutOptions()
  const [plotAppearance, setPlotAppearance] = useState(loadAppearance)
  const agreementPalette = AGREEMENT_PALETTES[plotAppearance.agreementPalette].colors
  const agreementColorscale = useMemo(() => agreementPalette.map((color, i) => [i/(agreementPalette.length-1), color] as [number, string]), [agreementPalette])
  const sizingAgreement = !!agreementColorAvailable && plotAppearance.sizeByAgreement
  const needsAgreement = coloringAgreement || (coloringLabelAgreement && groupedColors) || sizingAgreement
  const activeAgreementColors = needsAgreement && agreementColorState?.runId === run?.id ? agreementColorState?.response : undefined
  const agreementProgressRunning = needsAgreement && (!activeAgreementColors || activeAgreementColors.status === 'running')
  const agreementColorValues = activeAgreementColors?.status === 'ready' ? activeAgreementColors.values : undefined
  const mapPalette = useMemo(() => {
    const colors = PALETTES[plotAppearance.palette].colors
    if (!coloringClusters || clusterCount <= colors.length) return colors
    return [...colors, ...Array.from({ length: clusterCount - colors.length }, (_, i) =>
      `hsl(${(i * 137.508 + 21) % 360} 55% ${42 + 12 * (i % 2)}%)`)]
  }, [plotAppearance.palette, coloringClusters, clusterCount])
  useEffect(() => { saveAppearance(plotAppearance) }, [plotAppearance])
  const [modality, setModality] = useState<'text' | 'image' | 'graph' | 'tabular'>(initialSession.modality)
  const [textColumn, setTextColumn] = useState(initialSession.textColumn)
  const [idColumn, setIdColumn] = useState(initialSession.idColumn)
  const [datasetSource, setDatasetSource] = useState<'existing' | 'import'>('existing')
  const [intakeModality, setIntakeModality] = useState<Dataset['modality']>('text')
  const [upload, setUpload] = useState<File | null>(null)
  const [textFolder, setTextFolder] = useState<TextFolder | null>(null)
  const [textMetadata, setTextMetadata] = useState<File | null>(null)
  const [folderLabels, setFolderLabels] = useState(false)
  const [importNotice, setImportNotice] = useState('')
  const [layoutUpload, setLayoutUpload] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const [fitting, setFitting] = useState(false)
  const [fitMode, setFitMode] = useState<'fit' | 'tune'>(initialSession.fitMode)
  const [embeddingTransitions, setEmbeddingTransitions] = useState(initialSession.embeddingTransitions)
  const [tuningTask, setTuningTask] = useState<'classification' | 'regression'>(initialSession.tuningTask)
  const [tuningScoring, setTuningScoring] = useState(initialSession.tuningScoring)
  const [tuningSamples, setTuningSamples] = useState(initialSession.tuningSamples)
  const [tuningInitialPoints, setTuningInitialPoints] = useState(initialSession.tuningInitialPoints)
  const [tuningCoverageWeight, setTuningCoverageWeight] = useState(initialSession.tuningCoverageWeight)
  const [error, setError] = useState('')
  const [selectedId, setSelectedId] = useState(initialSession.selectedId)
  const [selectedPoint, setSelectedPoint] = useState<{ x: number; y: number } | null>(initialSession.selectedPoint)
  const [detail, setDetail] = useState<Item | null>(null)
  const [imageNaturalSize, setImageNaturalSize] = useState(initialSession.imageNaturalSize)
  const [graphLayout, setGraphLayout] = useState<'dot' | 'force'>(initialSession.graphLayout ?? 'force')
  const [fullGraph, setFullGraph] = useState<{ key: string; view?: Item['force_graph']; error?: string } | null>(null)
  const [availableGraphLayouts, setAvailableGraphLayouts] = useState<('dot' | 'force')[]>(['force'])
  const [imsteVersion, setImsteVersion] = useState('')
  const [tuningAvailable, setTuningAvailable] = useState(false)
  const [gridSize, setGridSize] = useState(initialSession.gridSize)
  const [neighborTextFontSize, setNeighborTextFontSize] = useState(initialSession.neighborTextFontSize)
  const [selectedTextFontSize, setSelectedTextFontSize] = useState(initialSession.selectedTextFontSize)
  const [gridShape, setGridShape] = useState<'square' | 'hex'>(initialSession.gridShape)
  const [neighbors, setNeighbors] = useState<Point[]>([])
  const [inspectionMode, setInspectionMode] = useState<'neighbors' | 'outliers' | 'agreement' | 'path'>('neighbors')
  const [pathShape, setPathShape] = useState<PathShape>('line')
  const [mapPath, setMapPath] = useState<MapPath | null>(null)
  const [pathDrawing, setPathDrawing] = useState(false)
  const [pathWidth, setPathWidth] = useState(2)
  const [pathFocus, setPathFocus] = useState<{ key: string; history: PathRange[] } | null>(null)
  const [pathCapacity, setPathCapacity] = useState({ columns: 6, rows: 4 })
  const pathResultsRef = useRef<HTMLDivElement | null>(null)
  const [pathCandidates, setPathCandidates] = useState<{ key: string; points: Point[] } | null>(null)
  const [pathError, setPathError] = useState<{ key: string; message: string } | null>(null)
  const [pathPreviews, setPathPreviews] = useState<Record<string, Item>>({})
  const [agreementK, setAgreementK] = useState(15)
  const [agreementResult, setAgreementResult] = useState<{ key: string; context: string; result: AgreementResponse } | null>(null)
  const [agreementError, setAgreementError] = useState<{ key: string; message: string } | null>(null)
  const [agreementPreviews, setAgreementPreviews] = useState<Record<string, Item>>({})
  const [agreementFocus, setAgreementFocus] = useState<{ key: string; id: string } | null>(null)
  const [outlierK, setOutlierK] = useState(15)
  const [outlierCount, setOutlierCount] = useState(24)
  const [outlierResult, setOutlierResult] = useState<{ key: string; result: OutlierResponse } | null>(null)
  const [outlierError, setOutlierError] = useState<{ key: string; message: string } | null>(null)
  const [outlierPreviews, setOutlierPreviews] = useState<Record<string, Item>>({})
  const [sourcePreviews, setSourcePreviews] = useState<Record<string, Item>>({})
  const [neighborCenter, setNeighborCenter] = useState<NeighborResponse['center'] | null>(null)
  const [view, setView] = useState<View | null>(null)
  const [viewBounds, setViewBounds] = useState<Bounds | null>(initialSession.viewBounds)
  const [displayedBounds, setDisplayedBounds] = useState<{ runId: string; bounds: Bounds } | null>(null)
  const [pickedCount, setPickedCount] = useState(0)
  const [loading, setLoading] = useState(false)
  const [clockNow, setClockNow] = useState(Date.now())
  const [detailOpen, setDetailOpen] = useState(initialSession.detailOpen)
  const [headerHeight, setHeaderHeight] = useState(0)
  const headerRef = useRef<HTMLElement | null>(null)
  const plotRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!headerRef.current) return
    const observer = new ResizeObserver(([entry]) => {
      setHeaderHeight(Math.ceil(entry.target.getBoundingClientRect().height))
    })
    observer.observe(headerRef.current)
    return () => observer.disconnect()
  }, [])
  const runLoadSequence = useRef(0)
  const configurationRestoreSequence = useRef(0)
  const reopenedDetailKey = useRef(JSON.stringify([datasetId, runId, startMode]))
  const previousStatsDataset = useRef(datasetId)
  const previousImageId = useRef(selectedId)
  const previousCategoryKey = useRef(JSON.stringify([datasetId, colorColumn]))
  const fullViewCache = useRef(new Map<string, View>())
  const previewCache = useRef(new Map<string, Item>())
  const detailCache = useRef(new Map<string, Item>())
  const neighborsCache = useRef(new Map<string, NeighborResponse>())

  useEffect(() => {
    const key = JSON.stringify([datasetId, runId, startMode])
    if (reopenedDetailKey.current !== key) setDetailOpen(false)
    reopenedDetailKey.current = key
  }, [datasetId, runId, startMode])

  useEffect(() => {
    if (previousStatsDataset.current !== datasetId) setShowDatasetStats(false)
    previousStatsDataset.current = datasetId
  }, [datasetId])

  useEffect(() => {
    if (previousImageId.current !== selectedId) setImageNaturalSize(false)
    previousImageId.current = selectedId
  }, [selectedId])

  const loadDatasets = useCallback(async () => {
    try {
      setDatasets(await api<Dataset[]>('/api/datasets'))
      setDatasetsLoaded(true)
    } catch (e) { setError((e as Error).message) }
  }, [])

  useEffect(() => {
    if (!datasetsLoaded || !datasetId) return
    if (!dataset || dataset.picker_hidden) {
      setDatasetId(''); setRuns([]); setRunId(''); setPreprocess(null); setSelectedId(''); setSelectedPoint(null); setSetupMode('open')
      setViewBounds(null); setColorColumn(''); setTargetColumn(''); setDetailOpen(false)
      return
    }
    setModality(dataset.modality)
    if (savedColorColumn && savedColorColumn !== CLUSTER_COLUMN && savedColorColumn !== AGREEMENT_COLUMN && !dataset.metadata_columns.includes(labelAgreementColumn(savedColorColumn) || savedColorColumn)) setColorColumn('')
    if (targetColumn && !dataset.metadata_columns.includes(targetColumn)) setTargetColumn('')
  }, [datasetsLoaded, dataset, datasetId, savedColorColumn, targetColumn])

  useEffect(() => {
    // Wait for the database to validate a reopened dataset before replacing storage.
    if (!datasetsLoaded || (datasetId && !dataset)) return
    saveExplorerSession({
      datasetId, runId, startMode, modality,
      preprocessId: preprocess?.dataset_id === datasetId ? preprocess?.id || '' : datasetId === initialSession.datasetId ? pendingPreprocessId : '',
      estimator, vectorizer, targetColumn, colorColumn: savedColorColumn, hiddenCategories, selectedCategories, showTargetLabels, showDatasetStats,
      textColumn, idColumn, fitMode, embeddingTransitions, tuningTask, tuningScoring, tuningSamples, tuningInitialPoints, tuningCoverageWeight,
      selectedId, selectedPoint, imageNaturalSize, graphLayout, gridSize, neighborTextFontSize, selectedTextFontSize, gridShape, viewBounds, detailOpen,
    })
  }, [datasetsLoaded, dataset, datasetId, runId, startMode, modality, preprocess, estimator, vectorizer, targetColumn, savedColorColumn,
    hiddenCategories, selectedCategories, showTargetLabels, showDatasetStats, textColumn, idColumn, fitMode, embeddingTransitions, tuningTask,
    tuningScoring, tuningSamples, tuningInitialPoints, tuningCoverageWeight, selectedId, selectedPoint, imageNaturalSize, graphLayout,
    gridSize, neighborTextFontSize, selectedTextFontSize, gridShape, viewBounds, detailOpen, initialSession.datasetId, pendingPreprocessId])

  useEffect(() => {
    if (!pendingPreprocessId || !dataset || dataset.id !== initialSession.datasetId) return
    let live = true
    const sequence = configurationRestoreSequence.current
    setRestoringPipelineConfiguration(true)
    api<Preprocess>(`/api/preprocesses/${encodeURIComponent(pendingPreprocessId)}`).then((record) => {
      if (live && sequence === configurationRestoreSequence.current) {
        setPreprocess((current) => current || (record.dataset_id === dataset.id ? record : null))
      }
    }).catch(() => { /* The saved cache may have been deleted. */ }).finally(() => {
      if (!live) return
      setPendingPreprocessId('')
      if (sequence === configurationRestoreSequence.current) setRestoringPipelineConfiguration(false)
    })
    return () => {
      live = false
      if (sequence === configurationRestoreSequence.current) setRestoringPipelineConfiguration(false)
    }
  }, [dataset, initialSession.datasetId, pendingPreprocessId])

  useEffect(() => {
    void loadDatasets()
    api<{ imste_version: string; tuning_available?: string; cluster_colors_available?: string }>('/api/health').then((result) => { setImsteVersion(result.imste_version); setTuningAvailable(result.tuning_available === 'true'); setClusterColorsAvailable(result.cluster_colors_available === 'true') }).catch(() => {})
    const loadParameters = (url: string, set: (items: Parameter[]) => void) =>
      api<Parameter[]>(url).then((items) => set(items.filter((item) => !isRetiredFitOption(item.name))))
        .catch((e) => setError(e.message))
    void loadParameters('/api/estimator-parameters', setGeneralParameters)
    void loadParameters('/api/estimator-parameters?modality=image', setImageParameters)
    api<FitEmphasis[]>('/api/fit-emphasis').then(setFitEmphasis).catch(() => {})
  }, [loadDatasets])

  useEffect(() => {
    api<{ available: string[] }>('/api/graph-layouts').then(({ available }) => {
      setAvailableGraphLayouts(available.includes('dot') ? ['dot', 'force'] : ['force'])
      setGraphLayout(available.includes('dot') ? initialSession.graphLayout || 'dot' : 'force')
    }).catch(() => {})
  }, [initialSession.graphLayout])

  useEffect(() => {
    if (setupMode !== 'open') return
    let live = true
    setCatalogLoading(true)
    api<SavedMapEntry[]>('/api/maps').then(entries => { if (live) setMapCatalog(entries) })
      .catch(error => { if (live) setError(error.message) })
      .finally(() => { if (live) setCatalogLoading(false) })
    return () => { live = false }
  }, [setupMode, workspaceRevision, datasetsLoaded])

  useEffect(() => {
    if (setupMode !== 'create' || !datasetId) return
    let live = true
    api<Item[]>(`/api/datasets/${datasetId}/sample`).then(items => { if (live) setDatasetSample({ id: datasetId, items }) }).catch(() => {})
    return () => { live = false }
  }, [setupMode, datasetId])

  useEffect(() => {
    if (run?.status === 'succeeded' && (run.id === createRunId.current || setupMode === 'closed' && startMode === 'pipeline')) {
      createRunId.current = ''
      setStartMode('existing'); setSetupMode('closed')
    }
    if (run?.status === 'failed' || run?.status === 'cancelled') {
      if (run.id === createRunId.current) { createRunId.current = ''; setSetupMode('create') }
    }
  }, [run?.id, run?.status])

  const loadRuns = useCallback(async (id: string) => {
    const requestSequence = ++runLoadSequence.current
    if (!id) { setRuns([]); setRunId(''); return }
    try {
      const items = await api<Run[]>(`/api/datasets/${id}/runs`)
      if (requestSequence !== runLoadSequence.current) return
      setRuns(items)
      if (!items.some((item) => item.id === runId)) {
        setRunId(items.find((item) => ['queued', 'running', 'paused', 'stopping'].includes(item.status))?.id || '')
        if (runId) { setSelectedId(''); setSelectedPoint(null); setViewBounds(null); setDetailOpen(false) }
      }
    } catch (e) { setError((e as Error).message) }
  }, [runId])

  const runName = (entry: Run) => entry.name || `${dataset?.name || 'Dataset'} · ${new Date(entry.created_at).toLocaleString()}`

  const restoreRunConfiguration = useCallback(async (entry: Run | undefined) => {
    if (!entry) return
    const sequence = ++configurationRestoreSequence.current
    setRestoringPipelineConfiguration(true)
    const vectorizer = entry.settings.vectorizer || {}
    setVectorizer(!vectorizer.method && vectorizer.model_name ? { ...vectorizer, method: 'embeddinggemma' } : vectorizer)
    const settings = savedFitOptions(withoutRetiredFitOptions(entry.settings.estimator || {}))
    setEstimator({ n_levels: settings.multilevel_init === false ? 0 : null, ...settings })
    setTargetColumn(entry.settings.target_column || '')
    setEmbeddingTransitions(entry.settings.embedding_transitions ?? 4)
    if (!entry.settings.preprocess_id) { setPreprocess(null); setRestoringPipelineConfiguration(false); return }
    try {
      const cached = await api<Preprocess>(`/api/preprocesses/${entry.settings.preprocess_id}`)
      if (sequence !== configurationRestoreSequence.current) return
      if (cached.status === 'succeeded' && cached.dataset_id === entry.dataset_id) setPreprocess(cached)
      else setPreprocess(null)
    } catch (e) { if (sequence === configurationRestoreSequence.current) { setPreprocess(null); setError((e as Error).message) } }
    finally { if (sequence === configurationRestoreSequence.current) setRestoringPipelineConfiguration(false) }
  }, [])

  const deleteEmbedding = async () => {
    if (!run || !window.confirm(`Delete the saved embedding “${runName(run)}”? This cannot be undone.`)) return
    try {
      await api<{ deleted: boolean }>(`/api/runs/${run.id}`, { method: 'DELETE' })
      fullViewCache.current.delete(run.id)
      const remaining = runs.filter((entry) => entry.id !== run.id)
      setRuns(remaining)
      setRunId(remaining.find((entry) => entry.status === 'succeeded')?.id || '')
      if (!remaining.some(entry => entry.status === 'succeeded')) setSetupMode('open')
      setSelectedId(''); setSelectedPoint(null); setViewBounds(null); setNeighborCenter(null)
    } catch (e) { setError((e as Error).message) }
  }

  const deleteDataset = async () => {
    if (!dataset || !window.confirm(`Delete “${dataset.name}” and all of its saved embeddings and cached preprocessing? This cannot be undone.`)) return
    try {
      await api<{ deleted: boolean }>(`/api/datasets/${dataset.id}`, { method: 'DELETE' })
      setDatasets((all) => all.filter((entry) => entry.id !== dataset.id))
      runLoadSequence.current += 1
      setDatasetId(''); setRuns([]); setRunId(''); setPreprocess(null); setSetupMode('open')
      setSelectedId(''); setSelectedPoint(null); setDetail(null); setNeighbors([]); setNeighborCenter(null); setSourcePreviews({})
      setView(null); setViewBounds(null); setPickedCount(0); setCategoryValues([])
      setColorColumn(''); setTargetColumn(''); setVectorizer({}); setDetailOpen(false); setError('')
      fullViewCache.current.clear(); previewCache.current.clear(); detailCache.current.clear(); neighborsCache.current.clear()
    } catch (e) { setError((e as Error).message) }
  }

  useEffect(() => {
    if (datasetsLoaded && (!datasetId || dataset)) void loadRuns(datasetId)
  }, [datasetsLoaded, dataset, datasetId, loadRuns, workspaceRevision])

  useEffect(() => {
    if (!dataset) return
    let current = true
    api<Preprocess[]>(`/api/datasets/${dataset.id}/preprocesses`)
      .then((entries) => {
        if (!current) return
        setSavedInputs({ datasetId: dataset.id, entries })
        if (workspaceRevision > 0) setPreprocess((existing) => existing?.status === 'succeeded' && !entries.some((entry) => entry.id === existing.id) ? null : existing)
      })
      .catch((e) => { if (current) { setSavedInputs({ datasetId: dataset.id, entries: [] }); setError((e as Error).message) } })
    return () => { current = false }
  }, [dataset?.id, preprocess?.id, preprocess?.status, workspaceRevision])

  useEffect(() => {
    setLargestClass(null)
    if (!dataset || !colorColumn || colorColumn === CLUSTER_COLUMN || colorColumn === AGREEMENT_COLUMN) { setCategoryValues([]); return }
    let live = true
    api<{ categories: string[]; largest_class: string | null }>(`/api/datasets/${dataset.id}/categories?column=${encodeURIComponent(colorColumn)}`)
      .then((result) => { if (live) { setCategoryValues(result.categories); setLargestClass(result.largest_class ?? null) } })
      .catch((e) => { if (live) { setCategoryValues([]); setError((e as Error).message) } })
    return () => { live = false }
  }, [dataset?.id, colorColumn])

  useEffect(() => {
    if (!dataset || !neighborhoodLabelColumn || neighborhoodLabelColumn === colorColumn) return
    let live = true
    api<{ categories: string[] }>(`/api/datasets/${dataset.id}/categories?column=${encodeURIComponent(neighborhoodLabelColumn)}`)
      .then((result) => { if (live) setFallbackLabels({ key: neighborhoodLabelKey, categories: result.categories }) })
      .catch(() => { if (live) setFallbackLabels(null) })
    return () => { live = false }
  }, [dataset?.id, neighborhoodLabelColumn, neighborhoodLabelKey, colorColumn])

  useEffect(() => {
    if (!dataset || !colorColumn || !dataset.metadata_columns.includes(colorColumn)) { setDatasetSummary(null); return }
    let live = true
    setDatasetSummary(null)
    api<DatasetSummary>(`/api/datasets/${dataset.id}/summary?column=${encodeURIComponent(colorColumn)}`)
      .then((summary) => { if (live) setDatasetSummary(summary) })
      .catch((e) => { if (live) { setDatasetSummary(null); setError((e as Error).message) } })
    return () => { live = false }
  }, [dataset?.id, colorColumn])

  useEffect(() => {
    const key = JSON.stringify([datasetId, colorColumn, coloringClusters ? run?.id : null])
    if (previousCategoryKey.current !== key) { setHiddenCategories([]); setSelectedCategories(null) }
    previousCategoryKey.current = key
  }, [datasetId, colorColumn, coloringClusters, run?.id])

  const isCategoryVisible = (category: string) => selectedCategories === null
    ? !hiddenCategories.includes(category) : selectedCategories.includes(category)
  const legendFilterKey = groupedColors && (selectedCategories !== null || hiddenCategories.length)
    ? JSON.stringify({ column: colorColumn, mode: selectedCategories !== null ? 'include' : 'exclude',
        categories: [...(selectedCategories ?? hiddenCategories)].sort() }) : ''
  const visibleNeighbor = (point: Point) => !legendFilterKey || isCategoryVisible(pointCategory(point, colorColumn))
  const toggleCategory = (category: string) => {
    const toggle = (categories: string[]) => categories.includes(category)
      ? categories.filter((item) => item !== category) : [...categories, category]
    if (selectedCategories === null) {
      setHiddenCategories([])
      setSelectedCategories([category])
    } else {
      setSelectedCategories(toggle(selectedCategories))
    }
  }
  const showAllCategories = () => { setSelectedCategories(null); setHiddenCategories([]) }

  useEffect(() => {
    if (!run || !['queued', 'running', 'stopping'].includes(run.status)) return
    const timer = window.setInterval(async () => {
      try {
        const latest = await api<Run>(`/api/runs/${run.id}`)
        setRuns((all) => all.map((item) => item.id === latest.id ? latest : item))
      } catch (e) { setError((e as Error).message) }
    }, 1200)
    return () => window.clearInterval(timer)
  }, [run?.id, run?.status])

  useEffect(() => {
    if (!preprocess || !['queued', 'running', 'stopping'].includes(preprocess.status)) return
    const timer = window.setInterval(async () => {
      try {
        const latest = await api<Preprocess>(`/api/preprocesses/${preprocess.id}`)
        setPreprocess((current) => current?.id === latest.id ? latest : current)
      }
      catch (e) { setError((e as Error).message) }
    }, 1200)
    return () => window.clearInterval(timer)
  }, [preprocess?.id, preprocess?.status])

  useEffect(() => {
    if (!progressRun || !['queued', 'running', 'paused', 'stopping'].includes(progressRun.status)) return
    const timer = window.setInterval(() => setClockNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [progressRun?.id, progressRun?.status])

  useEffect(() => {
    if (!preprocess || !['queued', 'running', 'paused', 'stopping'].includes(preprocess.status)) return
    const timer = window.setInterval(() => setClockNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [preprocess?.id, preprocess?.status])

  useEffect(() => {
    if (!agreementProgressRunning) return
    setClockNow(Date.now())
    const timer = window.setInterval(() => setClockNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [agreementProgressRunning, run?.id])

  const chooseUploadFile = async (file: File | null) => {
    const sequence = ++intakeSequence.current
    setUpload(file); setTextFolder(null); setTextMetadata(null); setImportNotice(''); setIntakeWarning(''); setIntakePreview(null); setLabelColumn('')
    if (!file) { setIntakeLoading(false); return }
    setTextColumn('text'); setIdColumn('id')
    setIntakeLoading(true)
    try {
      const body = new FormData(); body.append('file', file)
      const result = await api<IntakePreview>('/api/intake/preview', { method: 'POST', body })
      if (sequence !== intakeSequence.current) return
      setIntakePreview(result)
      setIntakeModality(result.modality === 'layout' ? 'graph' : result.modality)
      setTextColumn(result.text_column ?? 'text'); setIdColumn(result.id_column ?? 'id'); setLabelColumn(result.label_column ?? '')
    } catch (error) {
      if (sequence !== intakeSequence.current) return
      setIntakeWarning((error as Error).message + ' Choose the data type manually below.')
      const lower = file.name.toLowerCase()
      setIntakeModality(TEXT_FILE.test(lower) || /\.(tgz|tar.gz)$/.test(lower) ? 'text' : lower.endsWith('.csv') ? 'tabular' : lower.endsWith('.zip') ? 'image' : 'graph')
    } finally { if (sequence === intakeSequence.current) setIntakeLoading(false) }
  }

  const pickDatasetFolder = (files: { file: File; path: string }[], name: string) => {
    const documents = files.filter(({ path }) => !path.split('/').some(part => part.startsWith('.') || part === '__MACOSX')
      && (path === 'metadata.csv' || TEXT_FILE.test(path) || IMAGE_FILE.test(path)))
    const counts = { image: documents.filter(({ path }) => IMAGE_FILE.test(path)).length, text: documents.filter(({ path }) => TEXT_FILE.test(path)).length }
    if (!counts.image && !counts.text) { setError('Choose a folder of supported text documents or images.'); return }
    if (documents.length > 25000 || documents.reduce((sum, { file }) => sum + file.size, 0) > 120 * 1024 ** 2) {
      setError('Choose a folder with at most 25,000 files and 120 MB of data.'); return
    }
    ++intakeSequence.current
    const kind = counts.image > counts.text ? 'image' : 'text'
    setIntakeModality(kind); setUpload(null); setTextFolder({ name, documents }); setTextMetadata(null); setError(''); setImportNotice(''); setIntakeWarning(''); setIntakeLoading(false)
    setIntakePreview({ modality: kind, count: counts[kind], counts, columns: [], files: documents.filter(({ path }) => kind === 'image' ? IMAGE_FILE.test(path) : TEXT_FILE.test(path)).slice(0,4).map(({ path }) => path), alternatives: ['text', 'image'].filter(k => counts[k as 'text'|'image']), ambiguous: counts.image && counts.text ? ['modality'] : [] })
  }
  const pickTextFolder = (files: FileList) => {
    const name = files[0]?.webkitRelativePath.split('/')[0]
    if (!name) return
    pickDatasetFolder(Array.from(files, file => ({ file, path: file.webkitRelativePath.split('/').slice(1).join('/') })), name)
  }
  const dropDataset = async (event: React.DragEvent) => {
    event.preventDefault()
    if (workflowBusy || intakeLoading) return
    const entry = event.dataTransfer.items[0]?.webkitGetAsEntry?.() as any
    if (entry?.isDirectory) {
      const all: { file: File; path: string }[] = []
      const walk = async (node: any, prefix: string): Promise<void> => {
        if (node.name.startsWith('.') || node.name === '__MACOSX') return
        if (node.isFile) {
          const file = await new Promise<File>((resolve, reject) => node.file(resolve, reject))
          all.push({ file, path: prefix + node.name })
          if (all.length > 25000) throw new Error('Folder exceeds the 25,000-file limit.')
        } else {
          const reader = node.createReader()
          for (;;) {
            const batch = await new Promise<any[]>((resolve, reject) => reader.readEntries(resolve, reject))
            if (!batch.length) break
            for (const child of batch) await walk(child, prefix + (node === entry ? '' : node.name + '/'))
          }
        }
      }
      try { await walk(entry, ''); pickDatasetFolder(all, entry.name) }
      catch (error) { setError((error as Error).message) }
      return
    }
    if (event.dataTransfer.files.length === 1) void chooseUploadFile(event.dataTransfer.files[0])
    else if (event.dataTransfer.files.length > 1) setError('Choose one file, or drop a folder of documents or images.')
  }

  const uploadDataset = async (event: React.FormEvent) => {
    event.preventDefault()
    if ((!upload && !textFolder) || intakeLoading) return
    if (intakePreview?.modality === 'layout' && upload) { await importLayout(upload); return }
    if (intakeModality === 'text' && intakePreview?.columns.length && !textColumn) { setError('Choose the text column.'); return }
    setError(''); setImportNotice(''); setUploading(true)
    try {
      const body = new FormData()
      if (textFolder) {
        body.append('name', textFolder.name)
        for (const { file, path } of textFolder.documents.filter(item => intakeModality === 'image' ? IMAGE_FILE.test(item.path) : item.path === 'metadata.csv' || TEXT_FILE.test(item.path))) body.append('files', file, path)
      } else if (upload) {
        body.append('modality', intakeModality); body.append('file', upload)
        body.append('text_column', textColumn); body.append('id_column', idColumn || '__imste_generated_id__'); body.append('label_column', labelColumn)
      }
      if (intakeModality === 'text' || textFolder && intakeModality === 'image') {
        body.append('folder_labels', String(folderLabels))
        if (textMetadata) body.append('metadata', textMetadata)
      }
      const created = await api<Dataset & { warnings?: string[]; warning_count?: number }>(
        textFolder ? intakeModality === 'image' ? '/api/datasets/image-folder' : '/api/datasets/text-folder' : '/api/datasets', { method: 'POST', body })
      const next = await api<Dataset[]>('/api/datasets')
      const selectedLabelName = labelColumn.startsWith('meta:') ? labelColumn.slice(5) : labelColumn
      const selectedLabel = created.metadata_columns.includes(selectedLabelName) ? selectedLabelName : conventionalLabelColumn(created.metadata_columns)
      invalidateWorkflow(); setDatasets(next); setDatasetId(created.id); setRunId(''); setRuns([]); setViewBounds(null); setPreprocess(null); setSelectedId(''); setSelectedPoint(null); setUpload(null); setTextFolder(null); setTextMetadata(null)
      setColorColumn(selectedLabel); setTargetColumn(''); setIntakePreview(null); setIntakeWarning(''); setModality(created.modality); setDatasetSource('existing'); setSetupMode('create')
      if (created.warnings?.length) {
        const extra = (created.warning_count ?? 0) - created.warnings.length
        setImportNotice([ ...created.warnings, extra > 0 ? `Plus ${extra} more import warnings.` : '' ].filter(Boolean).join(' · '))
      }
    } catch (e) { setError((e as Error).message) } finally { setUploading(false) }
  }

  const importLayout = async (file = layoutUpload) => {
    if (!file) return
    setError(''); setUploading(true)
    try {
      const body = new FormData(); body.append('file', file)
      const imported = await api<{ dataset: Dataset; run: Run }>('/api/layouts/import', { method: 'POST', body })
      const next = await api<Dataset[]>('/api/datasets')
      invalidateWorkflow(); setDatasets(next); setDatasetId(imported.dataset.id); setModality('graph')
      setRuns([imported.run]); setRunId(imported.run.id); setSelectedId(''); setSelectedPoint(null)
      setViewBounds(null); setNeighborCenter(null); setPreprocess(null); setLayoutUpload(null)
      const labelColumn = conventionalLabelColumn(imported.dataset.metadata_columns)
      setColorColumn(labelColumn); setTargetColumn(labelColumn); setStartMode('existing'); setSetupMode('closed'); setDatasetSource('existing'); setUpload(null); setIntakePreview(null)
    } catch (e) { setError((e as Error).message) } finally { setUploading(false) }
  }

  type PlotRoot = HTMLDivElement & {
    data?: { x?: ArrayLike<number>; y?: ArrayLike<number>; customdata?: ArrayLike<unknown> }[];
    _fullLayout?: { xaxis?: { range?: number[] }; yaxis?: { range?: number[] }; _size?: { w?: number; h?: number } }
  }
  const actualViewport = (root: PlotRoot | null): Bounds | null => {
    const x = root?._fullLayout?.xaxis?.range, y = root?._fullLayout?.yaxis?.range
    if (!x || !y || x.length !== 2 || y.length !== 2 || [...x, ...y].some(n => !Number.isFinite(n))) return null
    return { xmin: Math.min(...x), xmax: Math.max(...x), ymin: Math.min(...y), ymax: Math.max(...y) }
  }

  const recordPlotViewport = (_figure: unknown, root: PlotRoot) => {
    if (run?.status !== "succeeded" || viewportBusy || previewMorphing.current) return
    const bounds = actualViewport(root)
    if (!bounds) return
    setDisplayedBounds(previous => previous?.runId === run.id &&
      (Object.keys(bounds) as (keyof Bounds)[]).every(key =>
        Math.abs(previous.bounds[key] - bounds[key]) <= 1e-9 * Math.max(1, Math.abs(bounds[key])))
      ? previous : { runId: run.id, bounds })
  }

  const animateMapView = async (target: View, bounds: Bounds | null, current: () => boolean, onAnimate?: () => void): Promise<Bounds> => {
    const root = plotRef.current as PlotRoot | null
    const sourceBounds = actualViewport(root)
    const size = root?._fullLayout?._size
    const destBounds = fitViewportAspect(bounds ?? target.bounds, size?.w ?? root?.clientWidth ?? 1, size?.h ?? root?.clientHeight ?? 1)
    if (root && sourceBounds && root.data?.length && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      const frames = viewportTargets(root.data, target.points ?? [], sourceBounds, destBounds)
      const indices = frames.flatMap((frame, index) => frame.found ? [index] : [])
      if (indices.length && viewportHasMotion(frames, sourceBounds)) {
        onAnimate?.()
        const started = performance.now()
        try {
          await new Promise<void>((resolve, reject) => {
            const tick = async (now: number) => {
              if (!current() || plotRef.current !== root) { resolve(); return }
              const progress = Math.min(1, (now - started) / VIEWPORT_TRANSITION_MS)
              const eased = easeViewport(progress)
              const x = indices.map(i => frames[i].x.map((value, j) => value + (frames[i].tx[j] - value) * eased))
              const y = indices.map(i => frames[i].y.map((value, j) => value + (frames[i].ty[j] - value) * eased))
              try {
                await Plotly.restyle(root, { x, y }, indices)
                if (progress >= 1) resolve(); else requestAnimationFrame(tick)
              } catch (error) { reject(error) }
            }
            requestAnimationFrame(tick)
          })
        } catch (error) {
          // In case the animation fails, put back the still-selected source map.
          if (current()) await Plotly.restyle(root, {
            x: indices.map(i => frames[i].x), y: indices.map(i => frames[i].y),
          }, indices).catch(() => {})
          throw error
        }
      }
    }
    return destBounds
  }

  // Final fit-to-view uses the real axes, not temporary point coordinates.
  // This is much cheaper than restyling every point for an ordinary zoom.
  const animateMapResize = async (target: Bounds, current: () => boolean) => {
    const root = plotRef.current as PlotRoot | null
    const source = actualViewport(root)
    if (!root || !source) return
    const apply = (bounds: Bounds) => Plotly.relayout(root, {
      'xaxis.range': [bounds.xmin, bounds.xmax], 'yaxis.range': [bounds.ymin, bounds.ymax],
    })
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      if (current()) await apply(target)
      return
    }
    const started = performance.now()
    await new Promise<void>((resolve, reject) => {
      const tick = async (now: number) => {
        if (!current() || plotRef.current !== root) { resolve(); return }
        const progress = Math.min(1, (now - started) / VIEWPORT_TRANSITION_MS)
        try {
          await apply(interpolateBounds(source, target, easeViewport(progress)))
          if (progress >= 1) resolve(); else requestAnimationFrame(tick)
        } catch (error) { reject(error) }
      }
      requestAnimationFrame(tick)
    })
  }

  const transitionToMap = async (id: string, bounds: Bounds | null, sourceId: string, token: number) => {
    const current = () => transitionSequence.current === token && activeRunRef.current === sourceId
    if (!current()) return
    setMapMotion('loading')
    const params = new URLSearchParams({ limit: '1000000' })
    if (bounds) for (const [key, value] of Object.entries(bounds)) params.set(key, String(value))
    const target = !bounds ? fullViewCache.current.get(id) ?? await api<View>(`/api/runs/${encodeURIComponent(id)}/view?${params}`)
      : await api<View>(`/api/runs/${encodeURIComponent(id)}/view?${params}`)
    if (!current()) return
    if (!bounds && (target.points?.length ?? 0) <= 125000) remember(fullViewCache.current, id, target, 5)
    const sourceBounds = actualViewport(plotRef.current as PlotRoot | null)
    if (sourceBounds) remember(visitedViewports.current, sourceId, sourceBounds, 100)
    const destBounds = await animateMapView(target, bounds, current, () => setMapMotion('animating'))
    if (!current()) return
    // All of these state updates commit together. Never unmount the plot between maps.
    setStartMode('existing'); setRunId(id); setView(target); setViewBounds(destBounds)
    setPickedCount(target.visible_count); setSelectedId(''); setSelectedPoint(null); setNeighborCenter(null)
    setLoading(false)
  }

  const backToMap = async (id: string, bounds: Bounds | null) => {
    if (!run || viewportBusy) return
    remember(forwardRefits.current, id, run.id, 100)
    await navigateSavedMap(id, visitedViewports.current.get(id) ?? bounds)
  }

  const openSavedRefit = async () => {
    if (!savedForward || viewportBusy) return
    await navigateSavedMap(savedForward.id, visitedViewports.current.get(savedForward.id) ?? null)
  }

  const navigateSavedMap = async (id: string, bounds: Bounds | null) => {
    if (!run || viewportBusy) return
    const token = ++transitionSequence.current
    setError(''); setMapMotion('loading')
    try { await transitionToMap(id, bounds, run.id, token) }
    catch (error) { setError((error as Error).message) }
    finally { if (transitionSequence.current === token) setMapMotion(null) }
  }

  const refitViewport = async () => {
    if (!run || run.status !== 'succeeded' || !run.feature_path || viewportBusy) return
    // Read the actual Plotly axes, including equal-scale expansion.
    const bounds = actualViewport(plotRef.current as PlotRoot | null)
    if (!bounds) return
    const sourceId = run.id, token = ++transitionSequence.current
    const current = () => transitionSequence.current === token && activeRunRef.current === sourceId
    const hidden = groupedColors
      ? categoryValues.filter((category) => !isCategoryVisible(category)) : []
    setError(''); setRefitStarting(true)
    try {
      let result = await api<Run>(`/api/runs/${encodeURIComponent(sourceId)}/viewport-refit`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ bounds, color_column: colorColumn, hidden_categories: hidden, align_to_source: true }),
      })
      if (!current()) return
      setRuns((existing) => [result, ...existing.filter((entry) => entry.id !== result.id)])
      setPendingRefitId(result.id)
      setRefitStarting(false)
      // Keep the parent selected and visible while polling the separate child run.
      while (runningStatus(result.status)) {
        await new Promise(resolve => window.setTimeout(resolve, 1200))
        if (!current()) return
        const next = await api<Run>(`/api/runs/${encodeURIComponent(result.id)}`)
        if (!current()) return
        result = next
        setRuns((all) => all.map((entry) => entry.id === next.id ? next : entry))
      }
      if (result.status === 'succeeded') {
        remember(forwardRefits.current, sourceId, result.id, 100)
        await transitionToMap(result.id, null, sourceId, token)
      }
      else if (result.status !== 'cancelled') setError(result.error || 'Viewport refit did not finish.')
    } catch (e) { if (current()) setError((e as Error).message) }
    finally {
      if (transitionSequence.current === token) {
        setRefitStarting(false); setPendingRefitId(null); setMapMotion(null)
      }
    }
  }

  const effectiveFitOptions = (settings: Record<string, unknown>) => {
    const options = withoutRetiredFitOptions(settings)
    for (const parameter of parameters) options[parameter.name] = displayedFitValue(settings, parameter)
    return options
  }

  const startFit = async () => {
    if (!dataset) return
    setError(''); setFitting(true)
    const fitParameters = effectiveFitOptions(estimator)
    try {
      let input = featuresReady ? preprocess! : await api<Preprocess>(`/api/datasets/${dataset.id}/preprocess`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ vectorizer: vectorizerSettings() }),
      })
      setPreprocess(input)
      while (runningStatus(input.status)) {
        await new Promise(resolve => window.setTimeout(resolve, 1200))
        input = await api<Preprocess>(`/api/preprocesses/${input.id}`)
        setPreprocess(input)
      }
      if (input.status === 'cancelled') return
      if (input.status !== 'succeeded') throw new Error(input.error || 'Feature preparation failed.')
      if (fitMode === 'fit') {
        const saved = findSavedFit(runs, dataset.id, input.id, targetColumn, fitParameters, (savedOptions) => effectiveFitOptions(savedFitOptions(savedOptions)))
        if (saved) {
          setRunId(saved.id); setViewBounds(null); setView(fullViewCache.current.get(saved.id) ?? null)
          setSelectedId(''); setSelectedPoint(null); setNeighborCenter(null); setStartMode('existing'); setSetupMode('closed')
          return
        }
      }
      const created = await api<Run>(`/api/datasets/${dataset.id}/runs`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ vectorizer: input.settings, estimator: fitParameters, target_column: targetColumn || null, preprocess_id: input.id, embedding_transitions: embeddingTransitions, tuning: fitMode === 'tune' ? { task: tuningTask, scoring: tuningTask === 'regression' ? 'r2' : tuningScoring, n_samples: tuningSamples, n_initial_points: Math.min(tuningInitialPoints, tuningSamples), coverage_weight: tuningCoverageWeight } : null }),
      })
      createRunId.current = created.id
      setRuns((all) => [created, ...all]); setRunId(created.id); setSelectedId(''); setSelectedPoint(null)
      setViewBounds(null); setNeighborCenter(null)
    } catch (e) { setError((e as Error).message) } finally { setFitting(false) }
  }

  const vectorizerSettings = () => {
    if (!dataset) return {}
    if (dataset.modality === 'tabular') {
      const normalization = vectorizer.normalization ?? 'none'
      const pca_dimensions = Number(vectorizer.pca_dimensions ?? 0)
      return { ...(normalization !== 'none' ? { normalization } : {}), ...(pca_dimensions ? { pca_dimensions } : {}) }
    }
    const defaultImageMethod = 'none'
    const imageMethod = String(vectorizer.method || defaultImageMethod)
    return dataset.modality === 'graph'
      ? { method: 'nsppk', radius: vectorizer.radius ?? 2, distance: vectorizer.distance ?? 3,
          connector: vectorizer.connector ?? 0, nbits: vectorizer.nbits ?? 12, parallel: vectorizer.parallel ?? true,
          use_simplex_features: vectorizer.use_simplex_features ?? false,
          ...(vectorizer.use_simplex_features ? { simplex_feature_order: vectorizer.simplex_feature_order ?? 2 } : {}) }
      : dataset.modality === 'image'
        ? { pca_dimensions: Number(vectorizer.pca_dimensions ?? (imageMethod === 'embeddinggemma' ? 50 : 0)), ...(['none', 'pixels'].includes(imageMethod)
          ? { method: 'none', pixel_size: Number(vectorizer.pixel_size ?? 28), pixel_color: String(vectorizer.pixel_color || 'grayscale') }
          : { method: imageMethod, model_name: vectorizer.model_name || 'google/embeddinggemma-2', batch_size: vectorizer.batch_size ?? 32, device: vectorizer.device || 'auto' }) }
        : vectorizer.method !== 'embeddinggemma'
          ? { method: 'tfidf', ngram_max: Number(vectorizer.ngram_max ?? 2), max_features: Number(vectorizer.max_features ?? 60000), pca_dimensions: Number(vectorizer.pca_dimensions ?? 50) }
          : { model_name: vectorizer.model_name || 'google/embeddinggemma-2', batch_size: vectorizer.batch_size ?? 32, device: vectorizer.device || 'auto', ...(vectorizer.max_seq_length != null ? { max_seq_length: vectorizer.max_seq_length } : {}) }
  }
  const featuresReady = !!dataset && preprocess?.dataset_id === dataset.id && preprocess.status === 'succeeded'
  useEffect(() => { if (featuresReady) setRepresentationSource('saved') }, [featuresReady, preprocess?.id])
  const startPreprocess = async () => {
    if (!dataset) return
    setError(''); setPreprocessing(true)
    try {
      const created = await api<Preprocess>(`/api/datasets/${dataset.id}/preprocess`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ vectorizer: vectorizerSettings() }) })
      setPreprocess(created)
    } catch (e) { setError((e as Error).message) } finally { setPreprocessing(false) }
  }

  const controlPreprocess = async (action: 'pause' | 'resume' | 'stop') => {
    if (!preprocess) return
    try { setPreprocess(await api<Preprocess>(`/api/preprocesses/${preprocess.id}/${action}`, { method: 'POST' })) }
    catch (e) { setError((e as Error).message) }
  }

  const controlRun = async (action: 'pause' | 'resume' | 'stop') => {
    if (!progressRun) return
    try {
      const updated = await api<Run>(`/api/runs/${progressRun.id}/${action}`, { method: 'POST' })
      setRuns((all) => all.map((item) => item.id === updated.id ? updated : item))
    } catch (e) { setError((e as Error).message) }
  }

  useEffect(() => {
    if (liveFrameRef.current && liveFrameRef.current.runId !== run?.id) {
      liveFrameRef.current = null; setLiveFrame(null)
    }
  }, [run?.id])

  useEffect(() => {
    if (!run || !previewActive) return
    const id = run.id
    let live = true, timer: number | undefined
    const current = () => live && previewActiveRef.current && activeRunRef.current === id
    const poll = async () => {
      try {
        const previous = liveFrameRef.current?.runId === id ? liveFrameRef.current : null
        const params = new URLSearchParams({ after_frame: String(previous?.sequence ?? 0) })
        if (previous) params.set('generation', previous.generation)
        const target = await api<LiveView | null>(`/api/runs/${encodeURIComponent(id)}/preview?${params}`)
        if (!current()) return
        if (target?.points?.length) {
          let bounds = target.bounds
          if (previous && plotRef.current) {
            previewMorphing.current = true
            // Leave the last scientific checkpoint in the previous actual
            // viewport so fit-to-view resizing can follow as its own stage.
            const lastScientific = target.step === target.stage_steps &&
              (target.stage === 'refinement' || run.settings.estimator.local_refinement !== true)
            const preserved = lastScientific ? actualViewport(plotRef.current as PlotRoot) : null
            try { bounds = await animateMapView(target, preserved, current) }
            finally { if (current()) previewMorphing.current = false }
          }
          if (!current()) return
          const frame = liveFrameFor(id, target)
          liveFrameRef.current = frame; setLiveFrame(frame); setView(target); setViewBounds(bounds)
          setPickedCount(target.visible_count); setLoading(false); setSelectedId(''); setSelectedPoint(null)
        }
      } catch { /* A transient preview failure must not interrupt the fit. */ }
      finally { if (current()) timer = window.setTimeout(poll, 500) }
    }
    void poll()
    return () => { live = false; previewMorphing.current = false; if (timer !== undefined) window.clearTimeout(timer) }
  }, [run?.id, previewActive])

  useEffect(() => {
    if (!run || run.status !== 'succeeded' || previewSession.current !== run.id) return
    // The optimizer never waits for animation. Drain any bounded, retained
    // checkpoints in order, even if the fit finished before the next poll.
    const id = run.id
    let live = true
    const current = () => live && activeRunRef.current === id
    setLoading(true); previewMorphing.current = true
    const finish = async () => {
      try {
        while (current()) {
          const previous = liveFrameRef.current?.runId === id ? liveFrameRef.current : null
          const params = new URLSearchParams({ after_frame: String(previous?.sequence ?? 0), replay: 'true' })
          if (previous) params.set('generation', previous.generation)
          const frame = await api<LiveView | null>(`/api/runs/${encodeURIComponent(id)}/preview?${params}`)
          if (!current()) return
          if (!frame?.points?.length) break
          const lastScientific = frame.step === frame.stage_steps &&
            (frame.stage === 'refinement' || run.settings.estimator.local_refinement !== true)
          const preserved = lastScientific ? actualViewport(plotRef.current as PlotRoot | null) : null
          const bounds = previous && plotRef.current ? await animateMapView(frame, preserved, current) : frame.bounds
          if (!current()) return
          const shown = liveFrameFor(id, frame)
          liveFrameRef.current = shown; setLiveFrame(shown); setView(frame); setViewBounds(bounds)
          setPickedCount(frame.visible_count)
          // Allow the Plotly React wrapper to install the exact checkpoint
          // before starting another morph (including for a first live frame).
          await new Promise(resolve => window.setTimeout(resolve, 200))
        }
      } catch { /* A lost transient checkpoint may not block the saved map. */ }
      if (!current()) return
      const target = await api<View>(`/api/runs/${encodeURIComponent(id)}/view?limit=1000000`)
      if (!current()) return
      // Any post-optimizer repair is rendered at the current zoom first.
      // Resize then interpolates the real current axes to the fitted final
      // viewport, holding the authoritative coordinates constant throughout.
      const previous = liveFrameRef.current?.runId === id ? liveFrameRef.current : null
      const root = plotRef.current as PlotRoot | null
      const source = previous ? actualViewport(root) : null
      const size = root?._fullLayout?._size
      const fitted = fitViewportAspect(target.bounds, size?.w ?? root?.clientWidth ?? 1, size?.h ?? root?.clientHeight ?? 1)
      let bounds = source && root ? await animateMapView(target, source, current) : fitted
      if (!current()) return
      if (source && previous && root) {
        setView(target); setViewBounds(bounds); setPickedCount(target.visible_count)
        await new Promise(resolve => window.setTimeout(resolve, 200))
        const milestones = resizeMilestones(bounds, fitted, run.settings.embedding_transitions ?? 4)
        for (let i = 0; i < milestones.length; i++) {
          if (!current()) return
          const shown: LiveFrame = { ...previous, stage: 'resizing', step: i + 1, stage_steps: milestones.length }
          liveFrameRef.current = shown; setLiveFrame(shown)
          // Point data are fixed during resize; update only the real axes.
          bounds = milestones[i]
          try { await animateMapResize(bounds, current) }
          catch { /* Still install the exact fitted bounds below. */ }
          if (!current()) return
          setViewBounds(bounds)
          await new Promise(resolve => window.setTimeout(resolve, 200))
        }
      }
      bounds = fitted
      if (!current()) return
      if ((target.points?.length ?? 0) <= 125000) remember(fullViewCache.current, id, target, 5)
      previewSession.current = null; previewMorphing.current = false
      liveFrameRef.current = null; setLiveFrame(null); setView(target); setViewBounds(bounds)
      setPickedCount(target.visible_count); setLoading(false)
    }
    void finish().catch(e => {
      if (!current()) return
      previewSession.current = null; previewMorphing.current = false
      liveFrameRef.current = null; setLiveFrame(null); setView(null); setViewBounds(null)
      setError(e.message); setLoading(false)
    })
    return () => { live = false; previewMorphing.current = false }
  }, [run?.id, run?.status])

  useEffect(() => {
    if (!run || run.status !== 'succeeded') {
      if (!previewActive || liveFrameRef.current?.runId !== run?.id) {
        liveFrameRef.current = null; setLiveFrame(null); setView(null); setNeighbors([])
      }
      return
    }
    // The retained-checkpoint replay owns the map until the final result.
    if (previewSession.current === run.id) return
    const cached = fullViewCache.current.get(run.id)
    const wholeMap = !viewBounds || !!cached && (
      viewBounds.xmin === cached.bounds.xmin && viewBounds.xmax === cached.bounds.xmax &&
      viewBounds.ymin === cached.bounds.ymin && viewBounds.ymax === cached.bounds.ymax)
    if (wholeMap && cached) {
      remember(fullViewCache.current, run.id, cached, 5)
      setView(cached); setPickedCount(cached.visible_count); setLoading(false)
      if (!viewBounds) setViewBounds(cached.bounds)
      return
    }
    let live = true
    setLoading(true)
    const params = new URLSearchParams()
    if (viewBounds) Object.entries(viewBounds).forEach(([key, value]) => params.set(key, String(value)))
    params.set('limit', '1000000')
    api<View>(`/api/runs/${run.id}/view?${params}`)
      .then((result) => {
        if (!live) return
        if (!viewBounds && (result.points?.length ?? 0) <= 125000) {
          remember(fullViewCache.current, run.id, result, 5)
        }
        setView(result); setPickedCount(result.visible_count)
        if (!viewBounds) setViewBounds(result.bounds)
      })
      .catch((e) => { if (live) setError(e.message) })
      .finally(() => { if (live) setLoading(false) })
    return () => { live = false }
  }, [run?.id, run?.status, viewBounds])

  // Deselect an anchor when the legend hides it, even outside the viewport.
  useEffect(() => {
    if (!legendFilterKey || !selectedId) return
    const point = view?.points?.find(point => point.id === selectedId) ??
      (neighborCenter?.id === selectedId && neighborCenter.metadata ? { ...neighborCenter, metadata: neighborCenter.metadata } : undefined)
    const category = point ? pointCategory(point, colorColumn)
      : !coloringClusters && detail?.id === selectedId ? String(detail.metadata?.[colorColumn] ?? '') : undefined
    if (category !== undefined && !isCategoryVisible(category)) {
      setSelectedId(''); setSelectedPoint(null); setDetailOpen(false)
    }
  }, [legendFilterKey, selectedId, view, neighborCenter, detail])

  useEffect(() => {
    if (!run || !dataset || !selectedId || run.status !== 'succeeded') { setDetail(null); setNeighbors([]); setNeighborCenter(null); setSourcePreviews({}); return }
    let live = true
    setDetail(null); setNeighbors([]); setNeighborCenter(null); setSourcePreviews({})
    const layoutParam = dataset.modality === 'graph' ? '&graph_layout=preview' : ''
    const detailKey = `${dataset.id}|${selectedId}|preview`
    const itemPromise = detailCache.current.get(detailKey)
      ? Promise.resolve(detailCache.current.get(detailKey)!)
      : api<Item>(`/api/datasets/${dataset.id}/item?item_id=${encodeURIComponent(selectedId)}${layoutParam}`).then((item) => {
        remember(detailCache.current, detailKey, item, 120)
        return item
      })
    const radius = Math.floor(gridSize / 2)
    const capacity = gridShape === 'hex' ? 3 * radius * (radius + 1) : gridSize * gridSize - 1
    const neighborKey = JSON.stringify([run.id, selectedId, capacity, legendFilterKey])
    const getNeighbors = async (): Promise<NeighborResponse> => {
      if (legendFilterKey) {
        const cached = fullViewCache.current.get(run.id)
        if (cached?.points && cached.points.length === cached.visible_count) {
          const result = nearestVisiblePoints(cached.points, selectedId, capacity, visibleNeighbor)
          if (result) return result
        }
      }
      const params = new URLSearchParams({ item_id: selectedId, count: String(capacity) })
      if (legendFilterKey) params.set('legend_filter', legendFilterKey)
      const local = await api<NeighborResponse>(`/api/runs/${run.id}/neighbors?${params}`)
      if (!legendFilterKey || local.legend_filtered) return local
      // A running server may predate the filtered-neighbor endpoint. Use the
      // complete map (not the viewport) without interrupting its active fits.
      const full = await api<View>(`/api/runs/${run.id}/view?limit=1000000`)
      if (!full.points || full.points.length !== full.visible_count) throw new Error('Filtered neighbors require the current server version or a map of at most 1,000,000 points.')
      if (full.points.length <= 125000) remember(fullViewCache.current, run.id, full, 5)
      const result = nearestVisiblePoints(full.points, selectedId, capacity, visibleNeighbor)
      if (!result) throw new Error('Selected point not found in the current map.')
      return result
    }
    const neighborPromise = neighborsCache.current.get(neighborKey)
      ? Promise.resolve(neighborsCache.current.get(neighborKey)!)
      : getNeighbors().then((local) => {
        remember(neighborsCache.current, neighborKey, local, 300)
        return local
      })
    const displayItem = itemPromise.then((item) => { if (live) setDetail(item) })
    Promise.all([displayItem, neighborPromise]).then(async ([, local]) => {
      if (!live) return
      setNeighbors(local.neighbors); setNeighborCenter(local.center)
      const previewIds = local.neighbors.slice(0, capacity).map((neighbor) => neighbor.id)
      const missingIds = previewIds.filter((id) => !previewCache.current.has(`${dataset.id}|${id}`))
      for (let offset = 0; offset < missingIds.length && live; offset += 120) {
        const previews = await api<Item[]>(`/api/datasets/${dataset.id}/previews`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ item_ids: missingIds.slice(offset, offset + 120) }),
        })
        if (!live) return
        previews.forEach((preview) => remember(previewCache.current, `${dataset.id}|${preview.id}`, preview, 500))
      }
      if (live) setSourcePreviews(Object.fromEntries(previewIds.flatMap((id) => {
        const preview = previewCache.current.get(`${dataset.id}|${id}`)
        return preview ? [[id, preview]] : []
      })))
    }).catch((e) => { if (live) setError((e as Error).message) })
    return () => { live = false }
  }, [run?.id, run?.status, dataset?.id, dataset?.modality, selectedId, gridSize, gridShape, legendFilterKey])

  // Use the same viewport/legend selection as refitting, but score the existing
  // two-dimensional coordinates. Results never mutate or replace the map.
  const outlierHidden = groupedColors ? categoryValues.filter(category => !isCategoryVisible(category)) : []
  const currentAxes = displayedBounds?.runId === run?.id ? displayedBounds?.bounds : null
  const selectionBounds = viewBounds && currentAxes ? {
    xmin: Math.max(viewBounds.xmin, currentAxes.xmin), xmax: Math.min(viewBounds.xmax, currentAxes.xmax),
    ymin: Math.max(viewBounds.ymin, currentAxes.ymin), ymax: Math.min(viewBounds.ymax, currentAxes.ymax),
  } : viewBounds ?? currentAxes
  const outlierKey = JSON.stringify([run?.id, selectionBounds, colorColumn, outlierHidden, outlierK, outlierCount])
  const activeOutliers = inspectionMode === 'outliers' && outlierResult?.key === outlierKey ? outlierResult.result : null
  const activeOutlierError = outlierError?.key === outlierKey ? outlierError.message : null
  useEffect(() => {
    if (inspectionMode !== 'outliers' || !run || run.status !== 'succeeded' || !selectionBounds || viewportBusy) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      const bounds = selectionBounds
      if (bounds.xmin >= bounds.xmax || bounds.ymin >= bounds.ymax) return
      api<OutlierResponse>(`/api/runs/${run.id}/outliers`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: controller.signal,
        body: JSON.stringify({ bounds, color_column: colorColumn, hidden_categories: outlierHidden, k: outlierK, count: outlierCount }),
      }).then(result => {
        if (!controller.signal.aborted) { setOutlierResult({ key: outlierKey, result }); setOutlierError(null) }
      }).catch((error: Error) => {
        if (!controller.signal.aborted) setOutlierError({ key: outlierKey, message: error.message })
      })
    }, 180)
    return () => { window.clearTimeout(timer); controller.abort() }
  }, [inspectionMode, outlierKey, run?.status, viewportBusy])

  useEffect(() => {
    if (!dataset || !activeOutliers?.outliers.length) { setOutlierPreviews({}); return }
    const controller = new AbortController()
    const ids = activeOutliers.outliers.map(point => point.id)
    setOutlierPreviews({})
    const missing = ids.filter(id => !previewCache.current.has(`${dataset.id}|${id}`))
    const request = missing.length ? api<Item[]>(`/api/datasets/${dataset.id}/previews`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: controller.signal,
      body: JSON.stringify({ item_ids: missing }),
    }) : Promise.resolve([])
    request.then(previews => {
      if (controller.signal.aborted) return
      previews.forEach(preview => remember(previewCache.current, `${dataset.id}|${preview.id}`, preview, 500))
      setOutlierPreviews(Object.fromEntries(ids.flatMap(id => {
        const preview = previewCache.current.get(`${dataset.id}|${id}`)
        return preview ? [[id, preview]] : []
      })))
    }).catch(() => { /* The ranked IDs remain inspectable if previews fail. */ })
    return () => controller.abort()
  }, [dataset?.id, activeOutliers])

  const agreementContextKey = JSON.stringify([run?.id, selectedId])
  const agreementKey = JSON.stringify([run?.id, selectedId, agreementK])
  // Keep the last completed result for the same map and anchor during a
  // change of k. Do not blank the score, previews, or map highlights.
  const activeAgreement = inspectionMode === 'agreement' && selectedId && agreementResult?.context === agreementContextKey ? agreementResult.result : null
  const activeAgreementError = agreementError?.key === agreementKey ? agreementError.message : null
  const agreementUpdating = !!(inspectionMode === 'agreement' && selectedId && run?.feature_path && !activeAgreementError && agreementResult?.key !== agreementKey)
  const focusedAgreementId = agreementFocus?.key === agreementContextKey ? agreementFocus.id : null
  useEffect(() => {
    if (inspectionMode !== 'agreement' || !run || run.status !== 'succeeded' || !selectedId || !run.feature_path || viewportBusy) return
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      api<AgreementResponse>(`/api/runs/${run.id}/agreement?item_id=${encodeURIComponent(selectedId)}&k=${agreementK}`, { signal: controller.signal })
        .then(result => {
          if (!controller.signal.aborted) { setAgreementResult({ key: agreementKey, context: agreementContextKey, result }); setAgreementError(null) }
        }).catch((error: Error) => {
          if (!controller.signal.aborted) setAgreementError({ key: agreementKey, message: error.message })
        })
    }, 120)
    return () => { window.clearTimeout(timer); controller.abort() }
  }, [inspectionMode, agreementKey, run?.status, run?.feature_path, viewportBusy])

  useEffect(() => {
    if (!dataset || !activeAgreement?.neighbors.length) { setAgreementPreviews({}); return }
    const controller = new AbortController()
    const ids = activeAgreement.neighbors.map(point => point.id)
    const readCachedPreviews = () => Object.fromEntries(ids.flatMap(id => {
      const preview = previewCache.current.get(`${dataset.id}|${id}`)
      return preview ? [[id, preview]] : []
    }))
    // Reuse visible previews immediately; only new neighbors are fetched.
    setAgreementPreviews(readCachedPreviews())
    const missing = ids.filter(id => !previewCache.current.has(`${dataset.id}|${id}`))
    void (async () => {
      try {
        for (let offset = 0; offset < missing.length && !controller.signal.aborted; offset += 120) {
          const previews = await api<Item[]>(`/api/datasets/${dataset.id}/previews`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: controller.signal,
            body: JSON.stringify({ item_ids: missing.slice(offset, offset + 120) }),
          })
          if (controller.signal.aborted) return
          previews.forEach(preview => remember(previewCache.current, `${dataset.id}|${preview.id}`, preview, 500))
        }
        if (!controller.signal.aborted) setAgreementPreviews(readCachedPreviews())
      } catch { /* IDs and ranks remain available without previews. */ }
    })()
    return () => controller.abort()
  }, [dataset?.id, activeAgreement])

  const focusAgreementPoint = (point: AgreementPoint) => {
    setAgreementFocus({ key: agreementContextKey, id: point.id })
    const bounds = actualViewport(plotRef.current as PlotRoot | null) ?? viewBounds
    if (!bounds || (groupedColors && !isCategoryVisible(pointCategory(point, colorColumn)))) return
    if (point.x < bounds.xmin || point.x > bounds.xmax || point.y < bounds.ymin || point.y > bounds.ymax) {
      const w = bounds.xmax - bounds.xmin, h = bounds.ymax - bounds.ymin
      setViewBounds({ xmin: point.x - w / 2, xmax: point.x + w / 2, ymin: point.y - h / 2, ymax: point.y + h / 2 })
    }
  }

  const fullGraphKey = `${dataset?.id}|${selectedId}|force`
  useEffect(() => {
    if (!detailOpen || run?.status !== 'succeeded' || dataset?.modality !== 'graph' || !selectedId || graphLayout !== 'force') return
    const cached = detailCache.current.get(fullGraphKey)
    if (cached) { setFullGraph({ key: fullGraphKey, view: cached.force_graph }); return }
    let live = true
    api<Item>(`/api/datasets/${dataset.id}/item?item_id=${encodeURIComponent(selectedId)}&graph_layout=force`)
      .then((item) => {
        remember(detailCache.current, fullGraphKey, item, 120)
        if (live) setFullGraph({ key: fullGraphKey, view: item.force_graph })
      })
      .catch((e: Error) => { if (live) setFullGraph({ key: fullGraphKey, error: e.message }) })
    return () => { live = false }
  }, [detailOpen, run?.status, dataset?.id, dataset?.modality, selectedId, graphLayout, fullGraphKey])

  // Path queries are tied to the map and the drawn world coordinates, not the
  // current pan/zoom. Expanding the corridor includes points outside the viewport.
  const activePath = inspectionMode === 'path' && mapPath?.runId === run?.id ? mapPath : null
  const pathRadius = activePath ? activePath.span * pathWidth / 200 : 0
  const pathKey = activePath ? JSON.stringify([activePath, pathRadius]) : ''
  const pathPoints = pathCandidates?.key === pathKey ? pathCandidates.points : null
  useEffect(() => {
    if (inspectionMode === 'path' && mapPath?.runId !== run?.id) setPathDrawing(true)
  }, [run?.id, inspectionMode])
  useEffect(() => {
    if (!activePath || viewportBusy) return
    const controller = new AbortController()
    const cached = fullViewCache.current.get(activePath.runId)
    if (cached?.points && cached.points.length === cached.visible_count) {
      setPathCandidates({ key: pathKey, points: cached.points })
      return
    }
    const timer = window.setTimeout(() => {
      const bounds = pathBounds(activePath.points, pathRadius)
      const params = new URLSearchParams({ limit: '1000000', ...Object.fromEntries(Object.entries(bounds).map(([k,v]) => [k, String(v)])) })
      api<View>(`/api/runs/${activePath.runId}/view?${params}`, { signal: controller.signal })
        .then(result => { if (!controller.signal.aborted) setPathCandidates({ key: pathKey, points: result.points ?? [] }) })
        .catch((error: Error) => { if (!controller.signal.aborted) setPathError({ key: pathKey, message: error.message }) })
    }, 120)
    return () => { window.clearTimeout(timer); controller.abort() }
  }, [pathKey, viewportBusy])
  const matchedPath = useMemo(() => activePath && pathPoints
    ? pathMatches(pathPoints.filter(p => !groupedColors || isCategoryVisible(pointCategory(p, colorColumn))), activePath.points, pathRadius)
    : [], [activePath, pathPoints, pathRadius, groupedColors, colorColumn, hiddenCategories, selectedCategories])
  const pathFocusKey = JSON.stringify([pathKey, groupedColors, colorColumn, hiddenCategories, selectedCategories])
  const pathHistory = pathFocus?.key === pathFocusKey ? pathFocus.history : []
  const focusedRange = pathHistory.at(-1)
  const pathLayout = useMemo(() => pathBands(matchedPath.length, pathCapacity.columns, pathCapacity.rows, focusedRange),
    [matchedPath.length, pathCapacity, focusedRange])
  const pathTiles = useMemo(() => pathLayout.flatMap(band => band.buckets.map(bucket => matchedPath[bucket.representative])), [pathLayout, matchedPath])
  useEffect(() => {
    const element = pathResultsRef.current
    if (!element) return
    const measure = () => {
      if (element.clientWidth <= 0 || element.clientHeight <= 0) return
      const columns = Math.min(12, Math.max(1, Math.floor((element.clientWidth - 16 + 3) / 81)))
      const rows = Math.min(5, Math.max(3, Math.floor(element.clientHeight / 82)))
      setPathCapacity(previous => previous.columns === columns && previous.rows === rows ? previous : { columns, rows })
    }
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    measure()
    return () => observer.disconnect()
  }, [inspectionMode, matchedPath.length, detailOpen, collapsedCards])
  const focusPathRange = (range: PathRange) => {
    setPathFocus({ key: pathFocusKey, history: [...pathHistory.slice(-49), range] })
    if (pathResultsRef.current) pathResultsRef.current.scrollTop = 0
  }
  const backPathRange = () => {
    setPathFocus({ key: pathFocusKey, history: pathHistory.slice(0, -1) })
    if (pathResultsRef.current) pathResultsRef.current.scrollTop = 0
  }
  const resetPathRange = () => {
    setPathFocus(null)
    if (pathResultsRef.current) pathResultsRef.current.scrollTop = 0
  }
  const pathRangeText = (range: PathRange) => {
    const start = pathProgress(matchedPath, range.start), end = pathProgress(matchedPath, range.end - 1)
    return start === end ? `${start}%` : `${start}–${end}%`
  }
  useEffect(() => {
    if (!dataset || !pathTiles.length) { setPathPreviews({}); return }
    const controller = new AbortController()
    const ids = pathTiles.map(match => match.point.id)
    // Show a complete contact sheet for typical paths; fetch previews in
    // bounded batches so larger paths remain responsive.
    const previewsById: Record<string, Item> = {}
    for (const id of ids) {
      const cached = previewCache.current.get(`${dataset.id}|${id}`)
      if (cached) previewsById[id] = cached
    }
    setPathPreviews({ ...previewsById })
    const missing = ids.filter(id => !previewsById[id])
    void (async () => {
      try {
        for (let offset = 0; offset < missing.length; offset += 120) {
          const previews = await api<Item[]>(`/api/datasets/${dataset.id}/previews`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: controller.signal,
            body: JSON.stringify({ item_ids: missing.slice(offset, offset + 120) }),
          })
          if (controller.signal.aborted) return
          previews.forEach(preview => {
            remember(previewCache.current, `${dataset.id}|${preview.id}`, preview, 500)
            previewsById[preview.id] = preview
          })
          setPathPreviews({ ...previewsById })
        }
      } catch { /* IDs and path positions remain inspectable if previews fail. */ }
    })()
    return () => controller.abort()
  }, [dataset?.id, pathTiles])

  useEffect(() => {
    if (!needsAgreement || !run?.id || !agreementColorAvailable) return
    const runId = run.id
    const cached = agreementColorCache.current.get(runId)
    if (cached) { setAgreementColorState({ runId, response: cached }); return }
    const controller = new AbortController()
    let timer: number | undefined, first = true
    const requestedAt = new Date().toISOString()
    const poll = async () => {
      try {
        const response = await api<AgreementColorResponse>(`/api/runs/${runId}/agreement-colors${first ? '?retry=true' : ''}`, { signal: controller.signal })
        first = false
        if (controller.signal.aborted) return
        setAgreementColorState({ runId, response: response.status === 'running' ? { ...response, started_at: response.started_at ?? requestedAt } : response })
        if (response.status === 'ready') remember(agreementColorCache.current, runId, response, 5)
        else if (response.status === 'running') timer = window.setTimeout(poll, 650)
      } catch (error) {
        if (!controller.signal.aborted) setAgreementColorState({ runId, response: { status: 'error', k: 15, metric: '', message: (error as Error).message } })
      }
    }
    setAgreementColorState({ runId, response: { status: 'running', progress: 0, k: 15, metric: '', started_at: requestedAt } })
    void poll()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [needsAgreement, run?.id, agreementColorAvailable])

  const plotGroups = useMemo(() => {
    const points = view?.points || []
    const grouped = groupedColors
    const categories = grouped ? categoryValues : ['']
    const positions = new Map(categories.map((name, index) => [name, index]))
    const groups = categories.map((name) => ({ name, x: [] as number[], y: [] as number[], ids: [] as string[], rows: [] as (number | undefined)[], sizes: [] as (number | undefined)[] }))
    for (const point of points) {
      const index = grouped ? positions.get(pointCategory(point, colorColumn)) : 0
      if (index === undefined) continue
      const group = groups[index]
      group.x.push(point.x); group.y.push(point.y); group.ids.push(point.id); group.rows.push(point.row); group.sizes.push(point.word_count ?? point.item_size)
    }
    return { groups, grouped, count: points.length }
  }, [view, colorColumn, categoryValues, groupedColors])

  const visiblePointCount = useMemo(() => {
    if (!view?.points) return view?.visible_count ?? 0
    const bounds = currentAxes ?? viewBounds
    return view.points.reduce((count, point) => count + (
      (!bounds || (point.x >= bounds.xmin && point.x <= bounds.xmax && point.y >= bounds.ymin && point.y <= bounds.ymax)) &&
      (!groupedColors || isCategoryVisible(pointCategory(point, colorColumn))) ? 1 : 0
    ), 0)
  }, [view, currentAxes, viewBounds, groupedColors, colorColumn, hiddenCategories, selectedCategories])

  const gridCells = useMemo<Cell[]>(() => {
    const half = Math.floor(gridSize / 2)
    const cells: Cell[] = []
    for (let row = 0; row < gridSize; row++) for (let col = 0; col < gridSize; col++) {
      const q = col - half; const r = row - half
      if (gridShape === 'hex' && Math.abs(q + r) > half) continue
      if (row === half && col === half) cells.push({ row, col, center: true })
      else cells.push({ row, col })
    }
    if (!selectedId || !view || neighborCenter?.id !== selectedId) return cells
    const available = cells.filter((cell) => !cell.center)
    const sorted = neighbors.filter((point) => point.id !== selectedId && visibleNeighbor(point)).sort((a, b) => (a.distance ?? 0) - (b.distance ?? 0))
    const maxDistance = sorted.at(-1)?.distance || 1
    const placed = new Map<string, Point>()
    for (const point of sorted) {
      const angle = Math.atan2(point.y - (neighborCenter?.y || 0), point.x - (neighborCenter?.x || 0))
      const radius = Math.min(1, (point.distance || 0) / maxDistance)
      let best: Cell | undefined; let bestScore = Infinity
      for (const cell of available) {
        if (placed.has(`${cell.row}-${cell.col}`)) continue
        const q = cell.col - half; const r = cell.row - half
        const dx = gridShape === 'hex' ? Math.sqrt(3) * (q + r / 2) : q
        const dy = gridShape === 'hex' ? -1.5 * r : -r
        const cellAngle = Math.atan2(dy, dx)
        let angleDiff = Math.abs(angle - cellAngle); angleDiff = Math.min(angleDiff, Math.PI * 2 - angleDiff)
        const cellRadius = Math.hypot(dx, dy) / (gridShape === 'hex' ? Math.max(Math.sqrt(3) * half, 1) : Math.hypot(half, half))
        const score = angleDiff + Math.abs(radius - cellRadius) * 0.65
        if (score < bestScore) { best = cell; bestScore = score }
      }
      if (best) placed.set(`${best.row}-${best.col}`, point)
    }
    return cells.map((cell) => cell.center ? cell : { ...cell, point: placed.get(`${cell.row}-${cell.col}`) })
  }, [gridSize, gridShape, selectedId, neighbors, view, neighborCenter, legendFilterKey])

  const visibleNeighborhood = useMemo(() => gridCells.flatMap((cell) => cell.point ? [cell.point] : []), [gridCells])

  const plotGeometry = useMemo<Data[]>(() => {
    const { groups, grouped, count } = plotGroups
    const scale = plotAppearance.dotSize / 100
    const size = (count > 3000 ? 5 : 8) * scale
    const originallySized = !!dataset && dataset.modality !== 'tabular'
    const sizedMarkers = sizingAgreement || originallySized
    const reference = dataset && dataset.modality !== 'tabular' ? SIZE_REFERENCE[dataset.modality] : 200
    const rowById = sizingAgreement ? new Map((view?.points ?? []).map(point => [point.id, point.row])) : null
    const agreementAt = (id: string, row?: number) => {
      const index = row ?? rowById?.get(id)
      return index === undefined ? undefined : agreementColorValues?.[index]
    }
    const pointSize = (value: number | undefined, id: string, row?: number) => sizingAgreement
      ? agreementMarkerDiameter(agreementAt(id, row), plotAppearance.sizeContrast, scale, originallySized ? 8 : count > 3000 ? 5 : 8)
      : originallySized ? contrastMarkerDiameter(value, reference, plotAppearance.sizeContrast, scale) : size
    const pointMarkerSize = (point: { id: string; row?: number; word_count?: number; item_size?: number }) => pointSize(point.word_count ?? point.item_size, point.id, point.row)
    const line = markerLine(plotAppearance.outline)
    const traces: Data[] = (grouped || count ? groups : []).map((group, index) => ({
      type: 'scattergl', mode: 'markers', x: group.x, y: group.y, customdata: group.ids,
      marker: { size: sizedMarkers ? group.sizes.map((value, i) => pointSize(value, group.ids[i], group.rows[i])) : size, line,
        ...(coloringAgreement && agreementColorValues
          ? { color: group.rows.map(row => row === undefined ? 0 : agreementColorValues[row] ?? 0), cmin: 0, cmax: 1, colorscale: agreementColorscale, showscale: false }
          : coloringLabelAgreement && grouped && agreementColorValues
            ? { color: labelAgreementColors(paletteColor(mapPalette, index), group.rows, agreementColorValues) }
            : { color: grouped || plotAppearance.palette !== 'explorer' ? paletteColor(mapPalette, index) : '#315486' }) },
      visible: !grouped || isCategoryVisible(group.name),
      ...((coloringLabelAgreement || sizingAgreement && !coloringAgreement) ? { text: group.ids.map((id,i) => agreementHover(agreementAt(id,group.rows[i]))) } : {}),
      hovertemplate: coloringAgreement && agreementColorValues ? `Agreement (k=${activeAgreementColors?.k ?? 15}): %{marker.color:.0%}<br>ID: %{customdata}<extra></extra>` : grouped ? `${coloringClusters ? '' : `${colorColumn}: `}${group.name}<br>ID: %{customdata}${coloringLabelAgreement ? '<br>Agreement (color intensity): %{text}' : sizingAgreement && agreementColorValues ? '<br>Agreement: %{text}' : ''}<extra></extra>` : `ID: %{customdata}${sizingAgreement && agreementColorValues ? '<br>Agreement: %{text}' : ''}<extra></extra>`,
      name: grouped ? group.name : 'Items', showlegend: false,
    }))
    // Move the largest class behind the others without changing its palette slot.
    const backgroundIndex = grouped && largestClass !== null ? groups.findIndex((group) => group.name === largestClass) : -1
    if (backgroundIndex > 0) traces.unshift(...traces.splice(backgroundIndex, 1))
    // Draw highlights in the same WebGL scene as the point layer. Mixing SVG
    // scatter with scattergl lets the two renderers diverge during viewport moves,
    // particularly in WebKit. Keep the markers transparent inside their red rings.
    const highlighted = inspectionMode === 'outliers' ? activeOutliers?.outliers ?? [] : inspectionMode === 'neighbors' ? visibleNeighborhood : []
    const outlined = highlighted.filter(point => point.id !== selectedId && (!grouped || isCategoryVisible(pointCategory(point, colorColumn))))
    if (outlined.length) traces.push({
      type: 'scattergl', mode: 'markers', meta: 'map-highlight', x: outlined.map((point) => point.x), y: outlined.map((point) => point.y),
      customdata: outlined.map((point) => point.id),
      marker: { size: sizedMarkers ? outlined.map((point) => pointMarkerSize(point) + line.width + 5) : size + line.width + 5, color: 'rgba(0, 0, 0, 0)', line: { color: '#f00028', width: 2.8 } },
      hoverinfo: 'skip', name: inspectionMode === 'outliers' ? 'Outlier candidates' : 'Neighborhood items', showlegend: false,
    })
    if (inspectionMode === 'agreement' && activeAgreement) {
      for (const group of AGREEMENT_GROUPS) {
        const matching = activeAgreement.neighbors.filter(point => point.id !== selectedId && point.category === group.category &&
          (!grouped || isCategoryVisible(pointCategory(point, colorColumn))))
        if (matching.length) traces.push({
          type: 'scattergl', mode: 'markers', meta: 'map-highlight',
          x: matching.map(point => point.x), y: matching.map(point => point.y), customdata: matching.map(point => point.id),
          marker: { size: matching.map(point => pointMarkerSize(point) + line.width + (point.id === focusedAgreementId ? 10 : 5)),
            color: 'rgba(0, 0, 0, 0)', line: { color: group.color, width: 2.8 } },
          hoverinfo: 'skip', name: `Agreement: ${group.label}`, showlegend: false,
        })
      }
    }
    if (inspectionMode === 'path' && matchedPath.some(match => match.point.id !== selectedId)) {
      const matches = matchedPath.map(match => match.point).filter(point => point.id !== selectedId)
      traces.push({
        type: 'scattergl', mode: 'markers', meta: 'map-highlight',
        x: matches.map(p => p.x), y: matches.map(p => p.y), customdata: matches.map(p => p.id),
        marker: { size: sizedMarkers ? matches.map(p => pointMarkerSize(p) + line.width + 4) : size + line.width + 4,
          color: 'rgba(0,0,0,0)', line: { color: '#247f9b', width: 2 } },
        hoverinfo: 'skip', name: 'Path instances', showlegend: false,
      })
    }
    // A single blue ring marks the selected instance in every inspection mode.
    // Prefer the displayed coordinates so the ring appears immediately on click.
    const selectedViewPoint = selectedId ? view?.points?.find(point => point.id === selectedId) : undefined
    const selectedMapPoint = selectedViewPoint ?? (neighborCenter?.id === selectedId ? neighborCenter : undefined)
    const selectionFiltered = selectedCategories !== null || hiddenCategories.length > 0
    const selectedCategory = grouped && selectionFiltered && selectedMapPoint
      ? coloringClusters ? clusterLabel(selectedMapPoint.cluster)
        : String((selectedViewPoint?.metadata ?? (detail?.id === selectedId ? detail.metadata : undefined))?.[colorColumn] ?? '')
      : null
    if (selectedMapPoint && (selectedCategory === null || isCategoryVisible(selectedCategory))) traces.push({
      type: 'scattergl', mode: 'markers', meta: 'map-highlight', x: [selectedMapPoint.x], y: [selectedMapPoint.y], customdata: [selectedId],
      marker: { size: pointMarkerSize(selectedMapPoint) + line.width + 8, color: 'rgba(0, 0, 0, 0)', line: { color: SELECTED_INSTANCE_BLUE, width: 3.5 } },
      hoverinfo: 'skip', name: 'Selected item', showlegend: false,
    })
    return traces
  }, [plotGroups, coloringAgreement, coloringLabelAgreement, sizingAgreement, agreementColorscale, agreementColorValues, activeAgreementColors?.k, visibleNeighborhood, inspectionMode, matchedPath, activeOutliers, activeAgreement, focusedAgreementId, neighborCenter, selectedId, detail, view?.points, colorColumn, coloringClusters, hiddenCategories, selectedCategories,
    plotAppearance.dotSize, plotAppearance.outline, plotAppearance.palette, plotAppearance.sizeContrast, mapPalette, dataset?.modality, largestClass])
  // Apply only to the point layer: selected-item and neighborhood rings stay crisp.
  const plotData = useMemo<Data[]>(() => plotGeometry.map((trace) => trace.type === 'scattergl' && trace.meta !== 'map-highlight'
    ? { ...trace, marker: { ...trace.marker, opacity: (100 - plotAppearance.transparency) / 100 } }
    : trace), [plotGeometry, plotAppearance.transparency])

  const plotLayout = useMemo<Partial<Layout>>(() => {
    if (!view) return {}
    const b = viewBounds || view.bounds
    return {
      autosize: true, showlegend: false, dragmode: 'pan', uirevision: run?.id,
      margin: { l: 0, r: 0, t: 0, b: 0 },
      paper_bgcolor: '#ffffff', plot_bgcolor: '#ffffff',
      // Keep the current viewport fixed as legend selections change the visible traces.
      xaxis: { range: [b.xmin, b.xmax], autorange: false, visible: false, showgrid: false, zeroline: false },
      yaxis: { range: [b.ymin, b.ymax], autorange: false, visible: false, showgrid: false, zeroline: false, scaleanchor: 'x', scaleratio: 1 },
      shapes: [],
    }
  }, [view, viewBounds, run?.id])

  const resetViewport = () => {
    // The server returns the full embedding bounds even for a viewport-limited request.
    if (view) setViewBounds({ ...view.bounds })
  }

  const resetViewportRef = useRef(resetViewport)
  resetViewportRef.current = resetViewport
  const plotConfig = useMemo(() => ({
    responsive: true, displaylogo: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d', 'resetScale2d'],
    modeBarButtonsToAdd: [{
      name: 'Reset axes', title: 'Reset axes', click: () => resetViewportRef.current(),
      icon: { width: 24, height: 24, path: 'M2 11l10-9 10 9-2 2-2-2v10h-5v-6h-2v6H6V11l-2 2z' },
    }],
  }), [])

  const refreshViewport = (event: Record<string, unknown>) => {
    if (viewportBusy || previewMorphing.current) return
    if (event['xaxis.autorange'] === true || event['yaxis.autorange'] === true) {
      resetViewport()
      return
    }
    const xRange = event['xaxis.range']
    const yRange = event['yaxis.range']
    const left = Array.isArray(xRange) ? xRange[0] : event['xaxis.range[0]']
    const right = Array.isArray(xRange) ? xRange[1] : event['xaxis.range[1]']
    const bottom = Array.isArray(yRange) ? yRange[0] : event['yaxis.range[0]']
    const top = Array.isArray(yRange) ? yRange[1] : event['yaxis.range[1]']
    if ([left, right, bottom, top].every((value) => typeof value === 'number' && Number.isFinite(value))) {
      const next = { xmin: left as number, xmax: right as number, ymin: bottom as number, ymax: top as number }
      // Compare actual axes so aspect-ratio expansion does not look like a zoom.
      // Both zoom directions center the selected point, while translations remain free.
      const old = currentAxes ?? viewBounds ?? view?.bounds
      const widthRatio = old ? (next.xmax - next.xmin) / (old.xmax - old.xmin) : 1
      const heightRatio = old ? (next.ymax - next.ymin) / (old.ymax - old.ymin) : 1
      const zooming = (widthRatio < .99999 && heightRatio < .99999) || (widthRatio > 1.00001 && heightRatio > 1.00001)
      if (zooming && selectedPoint) {
        const width = next.xmax - next.xmin; const height = next.ymax - next.ymin
        next.xmin = selectedPoint.x - width / 2; next.xmax = selectedPoint.x + width / 2
        next.ymin = selectedPoint.y - height / 2; next.ymax = selectedPoint.y + height / 2
      }
      // relayout is emitted at the end of the gesture. Commit the axes before
      // another React render can send their old ranges back to Plotly.
      setViewBounds(next)
    }
  }

  const mapGesture = useRef<{ id: number; x: number; y: number; active: boolean; moved: boolean; touch: boolean } | null>(null)
  useEffect(() => {
    const root = plotRef.current as (HTMLDivElement & { _fullLayout?: any; data?: any[] }) | null
    if (!root || run?.status !== 'succeeded' || !view) return
    const down = (event: PointerEvent) => {
      if (event.button !== 0) return
      if (mapGesture.current?.active && mapGesture.current.id !== event.pointerId) {
        mapGesture.current.moved = true
        return
      }
      mapGesture.current = { id: event.pointerId, x: event.clientX, y: event.clientY, active: true, moved: false, touch: event.pointerType === 'touch' }
    }
    const move = (event: PointerEvent) => {
      const gesture = mapGesture.current
      if (gesture?.active && event.pointerId === gesture.id &&
          Math.hypot(event.clientX - gesture.x, event.clientY - gesture.y) > 6) gesture.moved = true
    }
    const up = (event: PointerEvent) => {
      move(event)
      const gesture = mapGesture.current
      if (gesture?.id === event.pointerId) {
        gesture.active = false
        // Plotly may consume the synthetic click from a touch gesture; handle a
        // stationary finger release directly before the chart's own handlers.
        if (gesture.touch && !gesture.moved && root.contains(event.target as Node)) selectAt(event, true)
      }
    }
    const cancel = (event: PointerEvent) => {
      if (mapGesture.current?.id === event.pointerId) { mapGesture.current.active = false; mapGesture.current.moved = true }
    }
    const selectAt = (click: MouseEvent | PointerEvent, touch: boolean) => {
      const full = root._fullLayout
      if (!full || viewportBusy || click.button !== 0 || (click.target as HTMLElement)?.closest('.modebar')) return
      const rect = root.getBoundingClientRect()
      const px = click.clientX - rect.left - full._size.l
      const py = click.clientY - rect.top - full._size.t
      if (px < 0 || py < 0 || px > full._size.w || py > full._size.h) return
      const picked = pickVisibleMarker(root.data ?? [], full.xaxis, full.yaxis, px, py, touch ? 8 : 4)
      if (picked) {
        // Keep the current inspection mode or selected item panel.
        setSelectedId(picked.id); setSelectedPoint(picked)
      } else {
        setSelectedId(''); setSelectedPoint(null); setDetailOpen(false); setAgreementFocus(null)
      }
    }
    const handleMapClick = (click: MouseEvent) => {
      const gesture = mapGesture.current
      if (gesture?.touch || gesture?.moved) return
      selectAt(click, false)
    }
    root.addEventListener('pointerdown', down, true)
    window.addEventListener('pointermove', move, true)
    window.addEventListener('pointerup', up, true)
    window.addEventListener('pointercancel', cancel, true)
    root.addEventListener('click', handleMapClick)
    return () => {
      root.removeEventListener('pointerdown', down, true)
      window.removeEventListener('pointermove', move, true)
      window.removeEventListener('pointerup', up, true)
      window.removeEventListener('pointercancel', cancel, true)
      root.removeEventListener('click', handleMapClick)
    }
  }, [run?.id, run?.status, view, viewportBusy])

  const invalidHierarchyLevels = estimator.n_levels != null &&
    (!Number.isSafeInteger(estimator.n_levels) || Number(estimator.n_levels) < 0)
  const falseNeighborFields = ['coarse_false_neighbor_weight', 'coarse_false_neighbor_radius_multiplier'] as const
  const invalidFalseNeighborValue = (name: typeof falseNeighborFields[number]) => {
    const v = estimator[name]
    return v != null && (typeof v !== 'number' || !Number.isFinite(v) || v < 0)
  }
  const invalidFalseNeighborSettings = falseNeighborFields.some(invalidFalseNeighborValue)
  const fitValueFor = (name: string) => {
    const parameter = parameters.find((entry) => entry.name === name)
    return parameter ? displayedFitValue(estimator, parameter) : estimator[name]
  }
  const currentEmphasis = fitEmphasis.find((profile) =>
    Object.entries(profile.estimator).every(([name, value]) => fitValueFor(name) === value))
  const applyFitSettings = (next: Record<string, unknown>) => setEstimator(next)
  const applyFitEmphasis = (value: number) => {
    const profile = fitEmphasis.find((entry) => entry.value === value)
    if (profile) applyFitSettings({ ...estimator, ...profile.estimator })
  }
  const renderEstimatorField = (parameter: Parameter) => {
    if (parameter.name === 'coarse_false_neighbor_weight' || parameter.name === 'coarse_false_neighbor_radius_multiplier') {
      const name = parameter.name
      const weight = name === 'coarse_false_neighbor_weight'
      const invalid = invalidFalseNeighborValue(name)
      return <label className="field" key={name}>
        <span>{weight ? 'Coarse false-neighbour weight' : 'False-neighbour radius multiplier'}</span>
        <input type="number" min={0} step={weight ? 0.01 : 0.1}
          value={String(displayedFitValue(estimator, parameter) ?? '')}
          aria-invalid={invalid} aria-describedby={name + '-hint'}
          onChange={(event) => {
            const raw = event.target.value
            setEstimator((current) => ({ ...current, [name]: raw === '' ? null : Number(raw) }))
          }} />
        <small className="intake-hint" id={name + '-hint'}>{invalid ? 'Enter a non-negative number.'
          : weight ? 'Pushes apart false neighbours on coarse levels. 0 turns it off.'
          : 'How many local source radii apart groups must be before the loss applies.'}</small>
      </label>
    }

    if (parameter.name === 'n_levels') return (
      <label className="field" key={parameter.name}>
        <span>Hierarchy levels</span>
        <input type="number" min={0} step={1} placeholder="Auto" aria-invalid={invalidHierarchyLevels}
          aria-describedby="hierarchy-levels-hint" value={String(displayedFitValue(estimator, parameter) ?? '')}
          onChange={(event) => {
            const raw = event.target.value
            setEstimator(({ multilevel_init, multilevel_base_size, multilevel_reduction_ratio, ...current }) =>
              ({ ...current, n_levels: raw === '' ? null : Number(raw) }))
          }} />
        <small id="hierarchy-levels-hint" className="intake-hint">{invalidHierarchyLevels
          ? 'Enter a non-negative whole number.'
          : 'Blank uses Auto. 0 skips coarsening.'}</small>
      </label>
    )
    if (parameter.name.startsWith('neighbor_repair_') && fitValueFor('neighbor_repair') === false) return null
    if (parameter.name === 'group_pca_init' && fitValueFor('coarse_landmark_layout') !== false) return null
    if ((parameter.name.startsWith('coarse_landmark_') && parameter.name !== 'coarse_landmark_layout')
        && fitValueFor('coarse_landmark_layout') === false) return null
    if (parameter.name.startsWith('point_false_neighbor_') && parameter.name !== 'point_false_neighbor_repair'
        && fitValueFor('point_false_neighbor_repair') === false) return null
    return (
      <Field key={parameter.name} label={PARAMETER_LABELS[parameter.name] || parameter.name}
        value={displayedFitValue(estimator, parameter)} kind={parameter.kind}
        onChange={(value) => setEstimator((current) => ({ ...current, [parameter.name]: value }))} />
    )
  }

  const renderGraph = () => {
    if (graphLayout === 'dot' && detail?.graph_svg_url) {
      return <GraphvizDetail key={detail.graph_svg_url} url={detail.graph_svg_url} id={detail.id} />
    }
    const result = fullGraph?.key === fullGraphKey ? fullGraph : null
    if (result?.error) return <div className="empty-detail">{result.error}</div>
    if (!result?.view) return <div className="empty-detail">Loading graph layout…</div>
    return <ForceGraphDetail key={fullGraphKey} sessionKey={fullGraphKey} graph={result.view} options={forceOptions} fullViewSource={dataset ? `/api/datasets/${encodeURIComponent(dataset.id)}/item?item_id=${encodeURIComponent(selectedId)}&graph_layout=force` : undefined} />
  }

  const runningStatus = (status?: string): status is 'queued' | 'running' | 'paused' | 'stopping' =>
    status === 'queued' || status === 'running' || status === 'paused' || status === 'stopping'
  const busy = !!run && runningStatus(run.status)
  const imageUsesPixels = dataset?.modality === 'image' && vectorizer.method !== 'embeddinggemma'
  const ready = run?.status === 'succeeded'
  const shownLiveFrame = (previewActive || ready) && liveFrame?.runId === run?.id ? liveFrame : null
  const showMap = ready || !!shownLiveFrame
  const sidebarRail = collapsedCards.has('sidebar')
  const mapRail = collapsedCards.has('map')
  const neighborhoodRail = collapsedCards.has(ready && detailOpen ? 'item' : 'neighborhood')
  useEffect(() => {
    // Plotly's resize handler needs a notification when only its grid cell changes.
    const frame = requestAnimationFrame(() => window.dispatchEvent(new Event('resize')))
    return () => cancelAnimationFrame(frame)
  }, [sidebarRail, mapRail, neighborhoodRail])
  const pcaInput = String(vectorizer.pca_dimensions ?? (modality === 'tabular' || imageUsesPixels ? 0 : 50))
  const invalidPca = (modality === 'tabular' || modality === 'image' || modality === 'text' && vectorizer.method !== 'embeddinggemma') &&
    (!pcaInput.trim() || !Number.isSafeInteger(Number(pcaInput)) || Number(pcaInput) < 0)
  const pcaField = <label className="field preprocess-pca-field"><span>PCA dimensions</span>
      <input type="number" min={0} step={1} value={pcaInput} aria-describedby="preprocess-pca-hint" aria-invalid={invalidPca} onChange={(event) => {
        const pca_dimensions = event.target.value
        setVectorizer((current) => ({ ...current, pca_dimensions }))
      }} />
      <span className="intake-hint" id="preprocess-pca-hint">{invalidPca ? 'Enter a non-negative whole number.' : `0 keeps ${modality === 'image' ? (imageUsesPixels ? 'the full pixel vectors' : 'the full model embeddings') : modality === 'tabular' ? 'all numeric features' : 'raw TF-IDF'}. The number of samples and features determines the actual maximum.`}</span>
    </label>
  const textCorpus = intakeModality === 'text' && (textFolder !== null || /\.(txt|md|tex|zip|tgz|tar\.gz)$/i.test(upload?.name ?? ''))
  const prepActive = !!preprocess && runningStatus(preprocess.status)
  const fitUsesCurrentFeatures = ready && featuresReady && run?.settings.preprocess_id === preprocess?.id
  const fitWasTuned = !!run?.settings.tuning
  const fitUsesCurrentSettings = !!run && parameters.every((parameter) =>
    (fitWasTuned && Object.hasOwn(run.settings.tuning_results?.best_params || {}, parameter.name))
      || JSON.stringify(displayedFitValue(estimator, parameter)) === JSON.stringify(displayedFitValue(savedFitOptions(run.settings.estimator), parameter)))
  const fitMatches = fitUsesCurrentFeatures && fitUsesCurrentSettings && (run?.settings.target_column || '') === targetColumn
  const activeStage = !dataset ? 0 : busy || fitting ? 2 : !featuresReady ? 1 : fitMatches ? 3 : 2
  const dataUnit = modality === 'image' ? 'images' : modality === 'graph' ? 'graphs' : modality === 'tabular' ? 'rows' : 'documents'
  const intakeDataUnit = intakeModality === 'image' ? 'images' : intakeModality === 'graph' ? 'graphs' : intakeModality === 'tabular' ? 'rows' : 'documents'
  const inspectHint = 'Select a point, then double-click a neighborhood tile to inspect it.'
  const savedFeatures = savedInputs?.datasetId === datasetId ? savedInputs.entries : []
  const featureOptions = featuresReady && preprocess && !savedFeatures.some((entry) => entry.id === preprocess.id)
    ? [preprocess, ...savedFeatures] : savedFeatures
  const showingSavedMap = startMode === 'existing' && ready && setupMode !== 'create'
  const embeddingChoice = featuresReady ? `input:${preprocess?.id}` : ''
  const workflowBusy = busy || fitting || prepActive || preprocessing || uploading || viewportBusy
  const inputName = (entry: Preprocess) => {
    const settings = entry.settings
    const pca = settings.pca_dimensions ? ` + PCA (up to ${settings.pca_dimensions}D)` : ''
    const description = modality === 'tabular' ? `Numeric columns${settings.normalization === 'standard' ? ' · standardized' : settings.normalization === 'l2' ? ' · L2-normalized' : ''}${pca}` : modality === 'graph' ? `NSPPK · radius ${settings.radius ?? 2} · distance ${settings.distance ?? 3} · connector ${settings.connector ?? 0}${settings.use_simplex_features ? ` · simplex ≤ ${settings.simplex_feature_order ?? 2}` : ''} · ${settings.nbits ?? 12} bits`
      : modality === 'image' && (!settings.method || settings.method === 'none' || settings.method === 'pixels')
        ? `Pixels${pca} · ${settings.pixel_size ?? 28} px · ${settings.pixel_color ?? 'grayscale'}`
        : settings.method === 'tfidf'
          ? `TF-IDF${pca} · ${settings.ngram_max === 1 ? 'words' : 'words + pairs'} · up to ${Number(settings.max_features ?? 60000).toLocaleString()} terms`
          : `${settings.model_name || 'google/embeddinggemma-2'}${pca}`
    return `${description} · ${new Date(entry.created_at).toLocaleString()}`
  }
  const invalidateWorkflow = () => {
    configurationRestoreSequence.current += 1; runLoadSequence.current += 1
    setRestoringPipelineConfiguration(false); setPendingPreprocessId('')
    setStartMode('pipeline'); setSavedInputs(null); setPreprocess(null); setRepresentationSource('new')
    setRuns([]); setRunId(''); setSelectedId(''); setSelectedPoint(null)
    setNeighborCenter(null); setViewBounds(null); setVectorizer({})
    setEstimator({})
  }
  const chooseDataset = (id: string) => {
    setDatasetSource('existing'); invalidateWorkflow()
    ++intakeSequence.current; setUpload(null); setTextFolder(null); setTextMetadata(null); setIntakePreview(null); setIntakeWarning(''); setIntakeLoading(false)
    setDatasetId(id); setError('')
    const label = conventionalLabelColumn(datasets.find((entry) => entry.id === id)?.metadata_columns || [])
    setTargetColumn(''); setColorColumn(label)
  }
  const openSavedMap = async (entry: SavedMapEntry) => {
    setOpeningMap(true); setError('')
    try {
      const selected = await api<Run>(`/api/runs/${entry.id}`)
      if (selected.status !== 'succeeded') throw new Error('The saved map is no longer available.')
      const chosen = datasets.find(item => item.id === entry.dataset_id)
      ++intakeSequence.current; setIntakeLoading(false); setIntakePreview(null); setIntakeWarning(''); setUpload(null); setTextFolder(null); setTextMetadata(null)
      invalidateWorkflow()
      setDatasetId(entry.dataset_id); setModality(entry.modality)
      setColorColumn(conventionalLabelColumn(chosen?.metadata_columns ?? []))
      setTargetColumn(selected.settings.target_column || '')
      setRuns([selected]); setRunId(selected.id); setView(fullViewCache.current.get(selected.id) ?? null)
      setStartMode('existing'); setSetupMode('closed'); setDatasetSource('existing'); setMapSearch('')
    } catch (error) { setError((error as Error).message) } finally { setOpeningMap(false) }
  }
  const deleteCatalogMap = async (entry: SavedMapEntry) => {
    if (workflowBusy || openingMap || deletingMapId) return
    if (!window.confirm(`Delete “${entry.name}” from ${entry.dataset_name} (${entry.count.toLocaleString()} points)? This permanently deletes this map only. Its dataset and other saved maps are kept.`)) return
    setDeletingMapId(entry.id); setError('')
    try {
      await api<{ deleted: boolean }>(`/api/runs/${encodeURIComponent(entry.id)}`, { method: 'DELETE' })
      runLoadSequence.current += 1
      fullViewCache.current.delete(entry.id)
      setMapCatalog(current => current.filter(item => item.id !== entry.id))
      setRuns(current => current.filter(item => item.id !== entry.id))
      if (entry.id === runId) {
        setRunId(''); setView(null); setViewBounds(null); setSelectedId(''); setSelectedPoint(null)
        setNeighborCenter(null); setDetailOpen(false); setSetupMode('open')
      }
      refreshWorkspace(value => value + 1)
    } catch (error) { setError((error as Error).message) }
    finally { setDeletingMapId(null) }
  }
  const reuseMapSettings = async () => {
    if (!run || run.status !== 'succeeded') return
    // Keep the active run, plot, selection and viewport intact while editing a new fit.
    setError(''); setPendingPreprocessId(''); setPreprocess(null); setRepresentationSource('new')
    setFitMode('fit'); setDatasetSource('existing'); setSetupMode('create')
    setCollapsedCards(current => {
      const next = new Set(current)
      for (const id of ['data', 'dataset', 'embedding', 'imste'] as const) next.delete(id)
      return next
    })
    await restoreRunConfiguration(run)
  }
  const beginCreateMap = () => {
    if (run?.status === 'succeeded') { void reuseMapSettings(); return }
    chooseDataset(datasetId); setDatasetSource(uniqueDatasetChoices.length ? 'existing' : 'import'); setSetupMode('create')
  }
  const closeCreationSettings = () => {
    configurationRestoreSequence.current += 1
    setRestoringPipelineConfiguration(false); setError('')
    setStartMode('existing'); setSetupMode('closed')
  }
  const listedDatasets = datasets.filter((item) => item.modality === modality && !item.picker_hidden)
  const hiddenDatasets = datasets.filter((item) => item.picker_hidden)
  const setDatasetPickerHidden = async (items: Dataset[], hidden: boolean) => {
    try {
      const next = await api<Dataset[]>('/api/datasets/picker-visibility', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset_ids: items.map(({ id }) => id), hidden }),
      })
      if (hidden && items.some(({ id }) => id === datasetId)) chooseDataset('')
      setDatasets(next); refreshWorkspace(value => value + 1)
    } catch (e) { setError((e as Error).message) }
  }
  const chooseEmbedding = (choice: string) => {
    configurationRestoreSequence.current += 1
    setRestoringPipelineConfiguration(false); setPendingPreprocessId(''); setError('')
    if (choice.startsWith('map:')) {
      setStartMode('existing'); setSetupMode('closed'); setRunId(choice.slice(4))
      setSelectedId(''); setSelectedPoint(null); setViewBounds(null); setNeighborCenter(null)
      return
    }
    if (!ready) setStartMode('pipeline')
    const saved = featureOptions.find((entry) => `input:${entry.id}` === choice)
    setRepresentationSource(choice === 'new' ? 'new' : 'saved')
    setPreprocess(saved || null)
    if (saved) setVectorizer(!saved.settings.method && saved.settings.model_name ? { ...saved.settings, method: 'embeddinggemma' } : saved.settings)
  }
  const mapStatus = localRefit && !ready ? busy ? 'Refitting the selected viewport in Plotly…' : run?.error || 'Viewport refit did not finish.' : ready ? (loading ? 'Loading map…' : 'Waiting for map data…') : busy ? run?.settings.tuning ? 'The map will appear when tuning finishes.' : (run.settings.embedding_transitions ?? 4) === 0 ? 'The map will appear when fitting and refinement finish.' : 'The live map will update during optimization, refinement and final resizing.'
      : !dataset ? 'Open a saved map or create a new one.'
      : !featuresReady ? 'Choose a feature representation and create your map.'
      : 'Fit IMSTE to create the 2D map.'

  const terminal = ready || run?.status === 'failed' || run?.status === 'cancelled'
  const progress = (() => {
    if (progressRun && runningStatus(progressRun.status)) {
      const elapsed = Math.max(0, (clockNow - Date.parse(progressRun.created_at)) / 1000)
      const trials = progressRun.settings.tuning_progress
      return {
        title: pendingRefitId ? 'Refitting viewport' : progressRun.settings.tuning ? 'Tuning embedding' : 'Building embedding',
        label: 'Overall fit',
        description: trials && Number.isFinite(trials.best_score) ? `${progressRun.stage} · Best score ${trials.best_score.toFixed(3)}` : progressRun.stage,
        status: progressRun.status,
        fraction: progressRun.progress,
        elapsed: formatDuration(elapsed),
        eta: progressRun.progress > .05 ? formatDuration(elapsed * (1 / progressRun.progress - 1)) : undefined,
        subprogress: trials && trials.total > 0 ? { label: `Trials · ${trials.completed} of ${trials.total}`, fraction: trials.completed / trials.total } : undefined,
        onPause: () => void controlRun('pause'),
        onResume: () => void controlRun('resume'),
        onStop: () => void controlRun('stop'),
      }
    }
    if (preprocess && runningStatus(preprocess.status)) {
      const elapsed = Math.max(0, (clockNow - Date.parse(preprocess.created_at)) / 1000)
      return {
        title: 'Generating input embedding', label: 'Feature preparation', description: preprocess.stage, status: preprocess.status,
        fraction: preprocess.progress, elapsed: formatDuration(elapsed),
        eta: preprocess.progress > .05 ? formatDuration(elapsed * (1 / preprocess.progress - 1)) : undefined,
        onPause: () => void controlPreprocess('pause'),
        onResume: () => void controlPreprocess('resume'),
        onStop: () => void controlPreprocess('stop'),
      }
    }
    if (agreementProgressRunning) {
      const fraction = activeAgreementColors?.progress ?? 0
      const started = Date.parse(activeAgreementColors?.started_at ?? '')
      const elapsed = Number.isFinite(started) ? Math.max(0, (clockNow - started) / 1000) : 0
      return {
        title: 'Calculating neighborhood agreement',
        label: 'Agreement progress',
        description: `Comparing input-space and map neighbors · k=${activeAgreementColors?.k ?? 15}`,
        status: 'running' as const,
        fraction,
        elapsed: formatDuration(elapsed),
        eta: fraction > .05 ? formatDuration(elapsed * (1 / fraction - 1)) : undefined,
        quality: ready && qualityUrl ? <RunQualitySummary
          loading={quality?.url !== qualityUrl}
          data={quality?.url === qualityUrl ? quality.data : undefined}
        /> : undefined,
      }
    }
    if (run && terminal) {
      const elapsed = run.updated_at && run.stage !== 'imported' ? (Date.parse(run.updated_at) - Date.parse(run.created_at)) / 1000 : NaN
      const refinement = run.settings.local_refinement_result
      const refinementNote = refinement?.applied
        ? `Local refinement: ${refinement.seconds < 10 ? `${refinement.seconds.toFixed(1)}s` : formatDuration(refinement.seconds)}. `
        : refinement ? 'Local refinement skipped: not enough distinct 2D structure. ' : ''
      return {
        title: ready ? run.stage === 'imported' ? 'Layout ready' : run.stage === 'single point' ? 'Single point ready' : `Embedding complete${Number.isFinite(elapsed) ? ` · ${formatDuration(elapsed)}` : ''}` : run.status === 'cancelled' ? 'Embedding stopped' : 'Embedding failed',
        label: run.stage === 'imported' ? 'Layout' : 'Overall fit',
        description: ready ? `${startMode === 'pipeline' && !fitMatches ? 'Previous embedding. ' : ''}${refinementNote}${inspectHint}` : run.error || run.stage,
        status: ready ? 'succeeded' as const : run.status === 'cancelled' ? 'cancelled' as const : 'failed' as const,
        fraction: run.progress,
        elapsed: Number.isFinite(elapsed) ? formatDuration(elapsed) : undefined,
        quality: ready && qualityUrl ? <RunQualitySummary
          loading={quality?.url !== qualityUrl}
          data={quality?.url === qualityUrl ? quality.data : undefined}
        /> : undefined,
      }
    }
  })()

  return <main className="app-shell explorer-shell" style={headerHeight ? { '--header-offset': `${headerHeight}px` } as React.CSSProperties : undefined}>
    <header className="topbar" ref={headerRef}>
      <h1 className="brand-title">IMSTE <span>Explorer</span><small className="brand-version" title={imsteVersion ? `IMSTE package v${imsteVersion}` : 'Explorer version'}>v{explorerVersion}</small></h1>
      <div className="studio-progress-slot">{progress && <StudioProgress {...progress} />}</div>
    </header>

    <div className={`explorer-workspace${sidebarRail ? ' has-sidebar-rail' : ''}`}>
      <aside className="parameters-sidebar" aria-label="Parameters" data-rail={sidebarRail}>
        <button type="button" className="sidebar-rail-button" title="Expand parameters column" aria-label="Expand parameters column" aria-expanded={false} onClick={() => toggleCard('sidebar')}><StudioIcon name="database" /></button>
        <section className="map-entry-card" aria-labelledby="data-heading" data-collapsed={collapsedCards.has('data')}>
          <StudioHeading icon="database" id="data-heading" onIconClick={() => toggleCard('sidebar')} iconLabel="Collapse parameters column" caret={cardCaret('data', 'Data')}>Data</StudioHeading>
          <div className="data-entry-body">
          <div className="map-entry-actions">
            <button type="button" className={setupMode === 'open' ? 'active' : ''} disabled={workflowBusy || openingMap}
              onClick={() => { setSetupMode('open'); setMapSearch(''); setExpandedMapGroups({}); setError('') }}><StudioIcon name="folder" />Open saved map</button>
            <button type="button" className={setupMode === 'create' ? 'active' : ''} disabled={workflowBusy || openingMap}
              onClick={() => { if (setupMode !== 'create') beginCreateMap() }}><StudioIcon name="plus" />Create new map</button>
          </div>
          {setupMode === 'open' && <div className="saved-map-picker">
            <label className="field"><span>Search saved maps</span><input type="search" autoFocus value={mapSearch} placeholder="Dataset, map name or date" onChange={event => { setMapSearch(event.target.value); setExpandedMapGroups({}) }} /></label>
            {catalogLoading ? <p className="intake-hint" role="status">Loading saved maps…</p> : <div className="saved-map-results" aria-label="Saved maps">
              {savedMapGroups.map(group => {
                const { entry, total, maps } = group
                const nested = total > 1
                const expanded = expandedMapGroups[entry.dataset_id] ?? !!mapSearch.trim()
                const active = maps.some(item => item.id === runId)
                const rows = maps.map(item => <div key={item.id} className={`saved-map-entry-row${runId === item.id ? ' active' : ''}`}>
                  <button type="button" disabled={openingMap || workflowBusy || !!deletingMapId} className="saved-map-row"
                    onClick={() => void openSavedMap(item)} title={item.name}>
                    {!nested && <strong>{item.dataset_name}</strong>}
                    <span className="saved-map-name">{nested && item.name.startsWith(item.dataset_name + ' · ') ? item.name.slice(item.dataset_name.length + 3) : item.name}</span>
                    {item.input_details && <span className="saved-map-detail">{item.input_details}</span>}
                    {item.fit_details && <span className="saved-map-detail">{item.fit_details}</span>}
                    <span className="saved-map-meta">{!nested && `${item.count.toLocaleString()} points · ${DATA_TYPES[item.modality]} · `}{new Date(item.created_at).toLocaleString()}</span>
                  </button>
                  <button type="button" className="saved-map-delete" disabled={openingMap || workflowBusy || !!deletingMapId}
                    aria-label={`Delete saved map ${item.name}`} title={`Delete ${item.name}`}
                    onClick={() => void deleteCatalogMap(item)}><StudioIcon name="trash" /></button>
                </div>)
                return nested ? <div className="saved-map-group" key={entry.dataset_id}>
                  <button type="button" className={`saved-map-group-toggle${active ? ' active' : ''}`} aria-expanded={expanded}
                    onClick={() => setExpandedMapGroups(current => ({ ...current, [entry.dataset_id]: !expanded }))}>
                    <StudioIcon name="database" />
                    <span className="saved-map-group-label"><strong>{entry.dataset_name}</strong><span className="saved-map-meta">{entry.count.toLocaleString()} points · {DATA_TYPES[entry.modality]}</span></span>
                    <span className="saved-map-group-count">{maps.length === total ? total : `${maps.length}/${total}`} maps</span>
                    <span className="saved-map-group-caret" aria-hidden="true"/>
                  </button>
                  {expanded && <div className="saved-map-group-entries">{rows}</div>}
                </div> : <div className="saved-map-single" key={entry.dataset_id}>{rows}</div>
              })}
              {savedMapGroups.length === 0 && <p className="intake-hint">No matching saved maps.</p>}
            </div>}
            {hiddenDatasets.length > 0 && <button type="button" className="secondary-button" disabled={workflowBusy} onClick={() => void setDatasetPickerHidden(hiddenDatasets, false)}>Show hidden datasets ({hiddenDatasets.length})</button>}
          </div>}
          {setupMode !== 'create' && dataset && run && <div className="active-map-summary">
            <span className="active-map-label">Current dataset</span>
            <strong title={dataset.name}>{dataset.name}</strong>
            <span className="active-map-name" title={runName(run)}>{runName(run)}</span>
            <small>{(localRefit?.count ?? dataset.item_count).toLocaleString()} points · {DATA_TYPES[dataset.modality]}</small>
            {setupMode === 'closed' && ready && <button type="button" className="map-edit-settings" disabled={workflowBusy || restoringPipelineConfiguration} onClick={() => void reuseMapSettings()}><StudioIcon name="settings" />Edit map settings</button>}
            {setupMode === 'closed' && <details className="settings-disclosure active-map-details">
              <summary>Map details and management</summary>
              {datasetSummary && <div className="map-summary-statistics"><span className="intake-hint">{datasetSummary.classes.length} classes · {datasetSummary.labeled.toLocaleString()} labeled</span><div className="dataset-class-list">{datasetSummary.classes.map(item => <div className="dataset-class-row" key={item.value}><span className="dataset-class-name">{item.name}</span><b>{item.count.toLocaleString()}</b></div>)}</div></div>}
              {run.status === 'succeeded' && <button type="button" className="delete-button" disabled={workflowBusy} onClick={() => void deleteEmbedding()}><StudioIcon name="trash"/>Delete map</button>}
              <button type="button" className="delete-button" disabled={workflowBusy} onClick={() => void deleteDataset()}><StudioIcon name="trash"/>Delete dataset</button>
            </details>}
          </div>}
        {setupMode === 'create' && <div className="data-workflow">
          {ready && <div className="map-edit-notice"><span className="intake-hint">{restoringPipelineConfiguration ? 'Loading map settings…' : localRefit ? 'The current refit stays visible. A new map uses the full dataset.' : 'The current map stays visible. Changes create a separate map.'}</span><button type="button" className="map-edit-settings" disabled={workflowBusy} onClick={closeCreationSettings}><StudioIcon name="back" />Back to current map</button></div>}
    <section id="workflow-dataset" tabIndex={-1} className="pipeline-step dataset-intake" data-collapsed={collapsedCards.has('dataset')}>
      <StudioHeading icon="database" caret={cardCaret('dataset', '1. Dataset')}>1. Dataset</StudioHeading>
      <div className="map-entry-actions dataset-source-actions" role="group" aria-label="Dataset source">
        <button type="button" className={datasetSource === 'existing' ? 'active' : ''} aria-pressed={datasetSource === 'existing'} disabled={workflowBusy || restoringPipelineConfiguration}
          onClick={() => { setDatasetSource('existing'); setError('') }}><StudioIcon name="database" />Existing dataset</button>
        <button type="button" className={datasetSource === 'import' ? 'active' : ''} aria-pressed={datasetSource === 'import'} disabled={workflowBusy || restoringPipelineConfiguration}
          onClick={() => { setDatasetSource('import'); setError('') }}><StudioIcon name="upload" />Import dataset</button>
      </div>
      {datasetSource === 'existing' && <>
      <div className="dataset-fields">
        <label className="field" htmlFor="dataset-select"><span>Existing dataset</span><select id="dataset-select" value={datasetId} disabled={workflowBusy} onChange={(e) => chooseDataset(e.target.value)}>
          <option value="">Choose a dataset</option>
          {(['text','image','graph','tabular'] as const).map(kind => {
            const options = uniqueDatasetChoices.filter(({ dataset: item }) => item.modality === kind)
            return options.length > 0 && <optgroup key={kind} label={DATA_TYPES[kind]}>{options.map(({ dataset: item, label }) => <option key={item.id} value={item.id}>{label} · {item.item_count.toLocaleString()}</option>)}</optgroup>
          })}
        </select></label>
        {dataset && <p className="dataset-loaded intake-hint" role="status"><strong>{dataset.item_count.toLocaleString()} {dataset.item_count === 1 ? dataUnit.slice(0, -1) : dataUnit} loaded</strong></p>}
      </div>
      {dataset && datasetSample?.id === dataset.id && <div className="dataset-sample" aria-label="Dataset preview">
        {datasetSample.items.map(item => <div className="dataset-sample-item" key={item.id} title={item.id}><NeighborPreview item={item} fontSize={10} /></div>)}
      </div>}
      {dataset && datasetSummary && <div className="existing-dataset-breakdown">
          <button className="dataset-stats-toggle" type="button" aria-expanded={showDatasetStats} onClick={() => setShowDatasetStats((open) => !open)}><span>Data and label statistics</span><span className="dataset-stats-chevron" aria-hidden="true">{showDatasetStats ? '−' : '+'}</span></button>
          {showDatasetStats && <div className="dataset-stats-content">
            <div className="dataset-breakdown-heading"><strong>{datasetSummary.total.toLocaleString()} data points</strong><span><b>{datasetSummary.class_column}</b>{datasetSummary.name_column && datasetSummary.name_column !== datasetSummary.class_column && <> → <b>{datasetSummary.name_column}</b></>} · {datasetSummary.classes.length} classes</span></div>
            <div className="dataset-class-list">{datasetSummary.classes.map((item, index) => <div className="dataset-class-row" key={item.value} title={`${item.value !== item.name ? item.value + " → " : ""}${item.name}: ${item.count.toLocaleString()} items`}>
              <i style={{ backgroundColor: paletteColor(mapPalette, categoryValues.includes(item.value) ? categoryValues.indexOf(item.value) : index) }} />
              <span className="dataset-class-name">{item.value !== item.name && <><code>{item.value}</code> <span className="dataset-class-arrow" aria-hidden="true">→</span> </>}{item.name}</span>
              <b>{item.count.toLocaleString()}</b>
            </div>)}</div>
          </div>}
        </div>}
      </>}
      {datasetSource === 'import' && <>
      <form className="dataset-upload dataset-import-panel" onSubmit={uploadDataset}>
        <div className="dataset-dropzone" onDragOver={event => event.preventDefault()} onDrop={event => void dropDataset(event)}>
          <StudioIcon name="upload" /><strong>Drop a file or folder here</strong>
          <span className="intake-hint">CSV, JSON, text, image ZIP or text/image folder</span>
          <FileIntake file={upload} accept=".csv,.json,.txt,.md,.tex,.zip,.tgz,.tar.gz" fileLabel="data file"
            onChange={file => void chooseUploadFile(file)} folderName={textFolder?.name}
            onFolder={pickTextFolder} pending={workflowBusy || intakeLoading} hideAction action="Use dataset" />
        </div>
        {intakeLoading && <p className="intake-hint" role="status">Detecting data type and previewing records…</p>}
        {intakeWarning && <p className="intake-hint" role="alert">{intakeWarning}</p>}
        {(intakePreview || intakeWarning) && <>
          {intakePreview?.modality === 'layout' ? <p className="intake-hint"><strong>Saved 2D layout · {intakePreview.count.toLocaleString()} points</strong></p> :
            <label className="field detected-type"><span>{intakePreview ? 'Detected data type' : 'Data type'}</span><select aria-label="Data type" value={intakeModality} onChange={e => { setIntakeModality(e.target.value as Dataset['modality']); if (e.target.value === 'text' && !textColumn && intakePreview?.columns.includes('text')) setTextColumn('text') }}>
              {(textFolder ? (['text','image'] as const) : (['text','image','graph','tabular'] as const)).map(kind => <option key={kind} value={kind}>{DATA_TYPES[kind]}</option>)}
            </select></label>}
          {intakePreview && <div className="intake-preview" aria-label="File preview">
            <strong>{(intakePreview.counts?.[intakeModality] ?? intakePreview.count).toLocaleString()} {intakePreview.modality === 'layout' ? 'points' : intakeDataUnit}</strong>
            {intakePreview.thumbnails?.length && intakeModality === 'image' ? <div className="intake-image-sample">{intakePreview.thumbnails.map((url,i) => <img key={i} src={url} alt={intakePreview.files?.[i] ?? 'Image preview'} />)}</div> :
              textFolder && intakeModality === 'image' ? <FolderImagePreview files={textFolder.documents.filter(({path}) => IMAGE_FILE.test(path)).slice(0,4).map(({file}) => file)} /> :
              intakePreview.samples?.length ? <div className="intake-preview-table"><table><thead><tr>{Object.keys(intakePreview.samples[0]).map(key => <th key={key}>{key}</th>)}</tr></thead><tbody>{intakePreview.samples.map((row, i) => <tr key={i}>{Object.keys(intakePreview.samples![0]).map(key => <td key={key} title={row[key]}>{row[key]}</td>)}</tr>)}</tbody></table></div> :
              intakePreview.files?.length ? <ul>{intakePreview.files.map((file, i) => <li key={i} title={file}>{file}</li>)}</ul> : null}
          </div>}
          {(intakeModality === 'text' || intakeModality === 'tabular') && (intakePreview?.columns.length || intakeWarning) && !textCorpus && <details className="settings-disclosure intake-columns" open={intakePreview?.ambiguous.some(key => key !== 'modality') || undefined}>
            <summary>{intakePreview?.ambiguous.length ? 'Confirm columns' : 'Column roles'}{intakePreview?.columns.length && <small> · {idColumn || 'generated ID'}{labelColumn ? ` · ${labelColumn}` : ''}{intakeModality === 'text' ? ` · ${textColumn || 'choose text'}` : ''}</small>}</summary>
            {intakePreview?.columns.length ? <>
              {intakeModality === 'text' && <label className="field"><span>Text column</span><select value={textColumn} onChange={e => setTextColumn(e.target.value)}><option value="">Choose text</option>{intakePreview.columns.map(col => <option key={col}>{col}</option>)}</select></label>}
              <label className="field"><span>ID column</span><select value={idColumn} onChange={e => setIdColumn(e.target.value)}><option value="">Generate IDs</option>{intakePreview.columns.map(col => <option key={col}>{col}</option>)}</select></label>
              <label className="field"><span>Label column (optional)</span><select value={labelColumn} onChange={e => setLabelColumn(e.target.value)}><option value="">None</option>{intakePreview.columns.filter(col => col !== idColumn && (intakeModality !== 'text' || col !== textColumn)).map(col => <option key={col}>{col}</option>)}</select></label>
            </> : <>{intakeModality === 'text' && <label className="field"><span>Text column</span><input value={textColumn} onChange={e => setTextColumn(e.target.value)} /></label>}<label className="field"><span>ID column (optional)</span><input value={idColumn} onChange={e => setIdColumn(e.target.value)} /></label></>}
          </details>}
        </>}
        {textCorpus && <details className="settings-disclosure">
          <summary>Text dataset metadata</summary>
          <p className="intake-hint">A root <code>metadata.csv</code> is detected automatically. Use a <code>path</code> column relative to the dataset root.</p>
          <label className="field"><span>Separate metadata CSV (optional)</span><input aria-label="Separate metadata CSV" type="file" accept=".csv,text/csv" disabled={uploading} onChange={event => { setTextMetadata(event.currentTarget.files?.[0] ?? null); event.currentTarget.value = '' }} /></label>
          {textMetadata && <p className="intake-hint">Using {textMetadata.name}. <button type="button" disabled={uploading} onClick={() => setTextMetadata(null)}>Clear</button></p>}
          <BooleanSwitch label="Use category folders for missing labels" checked={folderLabels} disabled={uploading} onChange={setFolderLabels} />
        </details>}
        {textFolder && intakeModality === 'image' && <BooleanSwitch label="Use subfolder names as labels" checked={folderLabels} disabled={uploading} onChange={setFolderLabels} />}
        {(upload || textFolder) && <button type="submit" className="primary-button intake-confirm" disabled={workflowBusy || intakeLoading || (intakeModality === 'text' && !!intakePreview?.columns.length && !textColumn)}><StudioIcon name="upload" />{uploading ? 'Importing…' : intakePreview?.modality === 'layout' ? 'Open layout' : 'Use dataset'}</button>}
      </form>
      <details className="settings-disclosure saved-layout-intake" open={layoutUpload ? true : undefined}>
          <summary><StudioIcon name="upload" />Import a 2D layout</summary>
          <p className="intake-hint">Open a saved layout JSON using its existing coordinates.</p>
          <FileIntake file={layoutUpload} accept=".json,application/json" fileLabel="2D layout JSON" onChange={setLayoutUpload} pending={workflowBusy} onImport={() => void importLayout()} action="Import layout" />
        </details>
      </>}
      {datasetSource === 'existing' && <>
      {importNotice && <p role="status" className="intake-hint">{importNotice}</p>}
      {(dataset || listedDatasets.length > 0 || hiddenDatasets.length > 0) && <details className="settings-disclosure manage-saved">
          <summary>Manage saved items</summary>
          <div className="manage-actions">
        {listedDatasets.length > 0 && <button type="button" className="secondary-button" disabled={workflowBusy}
          onClick={() => void setDatasetPickerHidden(listedDatasets, true)}>Hide listed datasets</button>}
        {hiddenDatasets.length > 0 && <button type="button" className="secondary-button" disabled={workflowBusy}
          onClick={() => void setDatasetPickerHidden(hiddenDatasets, false)}>Show {hiddenDatasets.length} hidden {hiddenDatasets.length === 1 ? 'dataset' : 'datasets'}</button>}
        {dataset && <button className="delete-button" disabled={workflowBusy} onClick={() => void deleteDataset()}><StudioIcon name="trash" />Delete dataset</button>}
        {run?.status === 'succeeded' && <button className="delete-button" disabled={workflowBusy} onClick={() => void deleteEmbedding()}><StudioIcon name="trash" />Delete embedding</button>}
          </div>
        </details>}
      </>}
    </section>

    {datasetSource === 'existing' && <>
    <section id="workflow-prepare" tabIndex={-1} className="pipeline-step workflow-preprocess" data-collapsed={collapsedCards.has('embedding')}>
      <StudioHeading icon="layers" caret={cardCaret('embedding', '2. Representation')}>2. Representation</StudioHeading>
      {dataset ? <>
        <div className="map-entry-actions dataset-source-actions" role="group" aria-label="Representation source">
          <button type="button" className={representationSource === 'saved' ? 'active' : ''} aria-label="Saved representation" aria-pressed={representationSource === 'saved'} disabled={workflowBusy || restoringPipelineConfiguration}
            onClick={() => { if (representationSource !== 'saved') { const first = featureOptions[0]; chooseEmbedding(first ? `input:${first.id}` : '') } }}><StudioIcon name="folder" />Use saved</button>
          <button type="button" className={representationSource === 'new' ? 'active' : ''} aria-label="New representation" aria-pressed={representationSource === 'new'} disabled={workflowBusy || restoringPipelineConfiguration}
            onClick={() => { if (representationSource !== 'new') chooseEmbedding('new') }}><StudioIcon name="plus" />Create new</button>
        </div>
        {representationSource === 'saved' ? <>
          {featureOptions.length > 0 ? <label className="field embedding-choice"><span>Saved representation</span><select value={embeddingChoice} disabled={workflowBusy || restoringPipelineConfiguration} onChange={(event) => chooseEmbedding(event.target.value)}>
            <option value="">Choose a saved representation</option>
            {featureOptions.map((entry) => <option key={entry.id} value={`input:${entry.id}`}>{inputName(entry)}</option>)}
          </select></label> : <p className="intake-hint">No saved representations. Choose Create new to prepare one.</p>}
          {featuresReady && <p className="intake-hint">Input embedding ready. IMSTE will use these features without regenerating them.</p>}
        </> : <fieldset disabled={workflowBusy || restoringPipelineConfiguration} className="embedding-generator">
      <legend>{modality === 'text' ? 'Text embedding' : modality === 'image' ? 'Image embedding' : modality === 'tabular' ? 'Numeric features' : 'Graph embedding'}</legend>
      <p className="intake-hint">{modality === 'image' ? 'Use pixels directly or generate model features.' : modality === 'text' ? vectorizer.method !== 'embeddinggemma' ? 'Compare documents by the terms they share. No model download is needed.' : 'Use a text model to turn documents into vectors.' : modality === 'tabular' ? 'Use the CSV features as-is, or normalize them and optionally apply PCA.' : 'NSPPK turns graph neighborhoods into features for IMSTE.'}</p>
      {modality === 'tabular' && <div className="pipeline-preprocess-fields primary-preprocess">
        <label className="field"><span>Normalization</span><select value={String(vectorizer.normalization ?? 'none')} onChange={event => {
          const normalization = event.target.value
          setVectorizer(current => ({ ...current, normalization }))
        }}><option value="none">None</option><option value="standard">Standardize columns</option><option value="l2">Unit-length rows (L2)</option></select></label>
        {pcaField}
      </div>}
      {modality === 'image' && <div className="pipeline-preprocess-fields primary-preprocess">
        <label className="field"><span>Image representation</span><select value={imageUsesPixels ? 'none' : 'embeddinggemma'} onChange={(event) => {
          const method = event.target.value
          setVectorizer((current) => ({ ...current, method }))
        }}><option value="none">Pixels</option><option value="embeddinggemma">Embedding model</option></select></label>
      </div>}
      {modality === 'text' && <div className="pipeline-preprocess-fields primary-preprocess">
        <label className="field"><span>Text method</span><select value={vectorizer.method !== 'embeddinggemma' ? 'tfidf' : 'embeddinggemma'} onChange={(event) => {
          const method = event.target.value
          setVectorizer((current) => ({ ...current, method }))
        }}><option value="embeddinggemma">EmbeddingGemma 2</option><option value="tfidf">TF-IDF</option></select></label>
      </div>}
      {modality === 'graph' && <div className="pipeline-preprocess-fields primary-preprocess">
        <label className="field"><span>Graph method</span><select defaultValue="nsppk"><option value="nsppk">NSPPK</option></select></label>
      </div>}
      {modality !== 'tabular' && <details className="settings-disclosure advanced-preprocess">
        <summary>{modality === 'graph' ? 'NSPPK settings' : imageUsesPixels ? 'Pixel settings' : vectorizer.method !== 'embeddinggemma' ? 'TF-IDF settings' : 'Model and input settings'}</summary>
        <div className="pipeline-preprocess-fields">
        {modality === 'image' ? <>
          {(imageUsesPixels || !vectorizer.method) && <><Field label="Pixel canvas (px)" value={vectorizer.pixel_size ?? 28} onChange={(value) => { setVectorizer((v) => ({ ...v, pixel_size: value })) }} kind="choice" choices={['28', '56']} /><Field label="Pixel channels" value={vectorizer.pixel_color ?? 'grayscale'} onChange={(value) => { setVectorizer((v) => ({ ...v, pixel_color: value })) }} kind="choice" choices={['grayscale', 'rgb']} /></>}
          {vectorizer.method === 'embeddinggemma' && <><Field label="Model ID" value={vectorizer.model_name ?? 'google/embeddinggemma-2'} onChange={(value) => { setVectorizer((v) => ({ ...v, model_name: value })) }} kind="string" /><Field label="Batch size" value={vectorizer.batch_size ?? 32} onChange={(value) => { setVectorizer((v) => ({ ...v, batch_size: value })) }} kind="number" /><Field label="Device" value={vectorizer.device ?? 'auto'} onChange={(value) => { setVectorizer((v) => ({ ...v, device: value })) }} kind="choice" choices={['auto', 'cpu', 'cuda', 'mps']} /></>}
        </> : modality === 'text' && vectorizer.method !== 'embeddinggemma' ? <>
          <label className="field"><span>Terms</span><select value={String(vectorizer.ngram_max ?? 2)} onChange={(event) => {
            const ngram_max = Number(event.target.value)
            setVectorizer((current) => ({ ...current, ngram_max }))
          }}><option value="1">Single words</option><option value="2">Words + pairs</option></select></label>
          <label className="field"><span>Max terms</span><input type="number" min={1} max={200000} step={1} value={String(vectorizer.max_features ?? 60000)} onChange={(event) => {
            const max_features = event.target.value
            setVectorizer((current) => ({ ...current, max_features }))
          }} /></label>
          {pcaField}
        </> : modality === 'text' ? <><Field label="Model ID" value={vectorizer.model_name ?? 'google/embeddinggemma-2'} onChange={(value) => { setVectorizer((v) => ({ ...v, model_name: value })) }} kind="string" /><Field label="Batch size" value={vectorizer.batch_size ?? 32} onChange={(value) => { setVectorizer((v) => ({ ...v, batch_size: value })) }} kind="number" /><Field label="Device" value={vectorizer.device ?? 'auto'} onChange={(value) => { setVectorizer((v) => ({ ...v, device: value })) }} kind="choice" choices={['auto', 'cpu', 'cuda', 'mps']} /><Field label="Max tokens" value={vectorizer.max_seq_length ?? 2048} onChange={(value) => { setVectorizer((v) => ({ ...v, max_seq_length: value })) }} kind="number" /></> : <>
          <Field label="Radius" value={vectorizer.radius ?? 2} onChange={(value) => setVectorizer((v) => ({ ...v, radius: value }))} kind="number" />
          <Field label="Distance" value={vectorizer.distance ?? 3} onChange={(value) => setVectorizer((v) => ({ ...v, distance: value }))} kind="number" />
          <Field label="Connector" value={vectorizer.connector ?? 0} onChange={(value) => setVectorizer((v) => ({ ...v, connector: value }))} kind="number" />
          <Field label="Bits" value={vectorizer.nbits ?? 12} onChange={(value) => setVectorizer((v) => ({ ...v, nbits: value }))} kind="number" />
          <Field label="Use simplex features" value={vectorizer.use_simplex_features ?? false} onChange={(value) => setVectorizer((v) => ({ ...v, use_simplex_features: value }))} kind="boolean" />
          {vectorizer.use_simplex_features && <Field label="Max simplex order" value={vectorizer.simplex_feature_order ?? 2} onChange={(value) => setVectorizer((v) => ({ ...v, simplex_feature_order: value }))} kind="number" />}
          <Field label="Parallel" value={vectorizer.parallel ?? true} onChange={(value) => setVectorizer((v) => ({ ...v, parallel: value }))} kind="boolean" />
        </>}
      </div>
      </details>}
      {modality === 'image' && <div className="pipeline-preprocess-fields primary-preprocess image-pca-settings">{pcaField}</div>}
      <div className="preprocess-next">
        <span className="intake-hint" role="status">{restoringPipelineConfiguration ? 'Checking saved inputs…' : prepActive ? 'See the progress above.' : 'Create map will prepare these features automatically.'}</span>
        {!prepActive && <button type="button" className="secondary-button optional-prepare" onClick={startPreprocess} disabled={dataset.item_count < 2 || invalidPca}><StudioIcon name="play" />Prepare separately</button>}
      </div>
      {dataset.item_count < 2 && <p className="intake-hint">At least two items are required.</p>}
      {preprocess?.status === 'failed' && <div className="error-banner">Generation failed: {preprocess.error || preprocess.stage}</div>}
      </fieldset>}
      </> : <p className="intake-hint workflow-requirement">Select a dataset first.</p>}
    </section>
    <section id="workflow-fit" tabIndex={-1} className="settings-panel pipeline-step workflow-fit" data-collapsed={collapsedCards.has('imste')}>
      <StudioHeading icon="settings" caret={cardCaret('imste', '3. Create map')}>3. Create map</StudioHeading>
      {run?.status === 'succeeded' && run.settings.multilevel_level_sizes && <p className="intake-hint">
        {run.settings.multilevel_level_sizes.length === 0 ? 'This map used no coarse levels.' :
          'This map used ' + run.settings.multilevel_level_sizes.length + ' coarse ' +
          (run.settings.multilevel_level_sizes.length === 1 ? 'level' : 'levels') +
          ' (' + run.settings.multilevel_level_sizes.map(size => size.toLocaleString()).join(' → ') + ' nodes).'}
        {typeof run.settings.estimator.n_levels === 'number' &&
          run.settings.estimator.n_levels > run.settings.multilevel_level_sizes.length &&
          ' Requested ' + run.settings.estimator.n_levels + '.'}
      </p>}
      {showingSavedMap ? <>
        <p className="intake-hint">Choose a saved input embedding or generate a new one to fit another map.</p>
        {run?.settings.preprocess_id && <button type="button" className="secondary-button" disabled={workflowBusy || restoringPipelineConfiguration} onClick={() => {
          setStartMode('pipeline'); void restoreRunConfiguration(run)
        }}>Reuse this map’s fit settings</button>}
      </> : dataset ? <>
      <p className="intake-hint workflow-requirement">{busy || fitting ? 'See fit progress above.' : fitMatches ? 'Your map is ready to explore.' : 'Use the defaults or open the fit settings below.'}</p>
      {featuresReady && preprocess?.settings.method === 'tfidf' && !preprocess.settings.pca_dimensions && <p className="intake-hint">For large text datasets, use the Prim MST method to keep TF-IDF sparse. FAMST converts the features to a dense matrix.</p>}
      <div className="settings-content">
        {modality === 'image' && <p className="vectorizer-note">New image fits default to 2,000 epochs and 2 MSTs.</p>}
        {fitMode === 'fit' && <div className="fit-emphasis field">
          <div className="fit-emphasis-heading"><label htmlFor="embedding-transitions">Transitions</label>
            <output htmlFor="embedding-transitions" aria-live="polite">{embeddingTransitions}</output></div>
          <input id="embedding-transitions" type="range" min={0} max={8} step={1}
            value={embeddingTransitions} style={rangeStyle(embeddingTransitions, 0, 8)}
            aria-valuetext={embeddingTransitions === 0 ? 'Final map only' : `${embeddingTransitions} milestones per stage`}
            disabled={workflowBusy || restoringPipelineConfiguration}
            onChange={event => setEmbeddingTransitions(event.currentTarget.valueAsNumber)} />
          <div className="fit-emphasis-ends" aria-hidden="true"><span>Final only</span><span>8 per stage</span></div>
        </div>}
        <label className="field target-field"><span>Metadata target</span><select value={targetColumn} onChange={(e) => setTargetColumn(e.target.value)}><option value="">Unsupervised</option>{dataset.metadata_columns.map((column) => <option key={column} value={column}>{column}</option>)}</select></label>
        <details className="settings-disclosure basic-fit" id="imste-default-parameters">
          <summary>Parameters</summary>
          {fitEmphasis.length > 0 && <div className="fit-emphasis field" data-custom={!currentEmphasis}>
            <div className="fit-emphasis-heading"><label htmlFor="fit-emphasis">Fit emphasis</label>
              <output htmlFor="fit-emphasis" aria-live="polite">{currentEmphasis?.label ?? 'Custom'}</output></div>
            <input id="fit-emphasis" type="range" min={0} max={100} step={25}
              value={currentEmphasis?.value ?? 50} style={rangeStyle(currentEmphasis?.value ?? 0, 0, 100)}
              aria-valuetext={currentEmphasis?.label ?? 'Custom settings; no preset selected'}
              aria-describedby="fit-emphasis-note" disabled={workflowBusy || restoringPipelineConfiguration}
              onChange={(event) => applyFitEmphasis(event.currentTarget.valueAsNumber)}
              onPointerUp={(event) => {
                if (!currentEmphasis) applyFitEmphasis(event.currentTarget.valueAsNumber)
              }}
              onKeyDown={(event) => {
                if (event.key === 'Home' || event.key === 'End') {
                  event.preventDefault()
                  applyFitEmphasis(event.key === 'Home' ? 0 : 100)
                }
              }} />
            <div className="fit-emphasis-ends" aria-hidden="true"><span>Hierarchy</span><span>Local neighbors</span></div>
            {!currentEmphasis
              ? <div className="fit-emphasis-custom">
                <small id="fit-emphasis-note" className="intake-hint">No preset selected. Apply one, then refit.</small>
                <button type="button" className="reset-button" disabled={workflowBusy || restoringPipelineConfiguration}
                  onClick={() => applyFitEmphasis(modality === 'image' ? 100 : 0)}>
                  {modality === 'image' ? 'Apply Local neighbors' : 'Apply Hierarchy'}
                </button>
              </div>
              : <small id="fit-emphasis-note" className="intake-hint">Reopens a matching saved map. If none exists, click Fit embedding.</small>}
          </div>}
          {parameters.some((entry) => entry.name === 'local_refinement') && <div className="field">
            <BooleanSwitch label="Local refinement" checked={fitValueFor('local_refinement') === true}
              disabled={workflowBusy || restoringPipelineConfiguration} describedBy="local-refinement-hint"
              onChange={checked => applyFitSettings({ ...estimator, local_refinement: checked })} />
            <small className="intake-hint" id="local-refinement-hint">Refines neighbours with OpenTSNE after IMSTE. Turn off for plain IMSTE.</small>
          </div>}
          <div className="parameter-grid">{PRIMARY_IMSTE_PARAMETERS.flatMap((name) => {
            const parameter = parameters.find((entry) => entry.name === name)
            return parameter ? [renderEstimatorField(parameter)] : []
          })}</div>
        </details>
        <details className="settings-disclosure advanced-fit" id="imste-advanced-parameters">
          <summary>Advanced Parameters</summary>
          <div className="parameter-grid">
            {falseNeighborFields.flatMap((name) => {
              const parameter = parameters.find((entry) => entry.name === name)
              return parameter ? [renderEstimatorField(parameter)] : []
            })}
            {parameters.filter((entry) => entry.name !== 'local_refinement' && entry.name !== 'coarse_false_neighbor_weight' &&
              entry.name !== 'coarse_false_neighbor_radius_multiplier').map(renderEstimatorField)}
          </div>
          <button className="reset-button" type="button" onClick={() => setEstimator({})}>Reset defaults</button>
          <small className="vectorizer-note">Use classification strength for class labels or regression strength for numeric values. Only one can be positive.</small>
        </details>
      </div>
      <div className="pipeline-fit">
        <div className="fit-mode-toggle" role="group" aria-label="IMSTE operation"><button type="button" className={fitMode === 'fit' ? 'active' : ''} aria-pressed={fitMode === 'fit'} onClick={() => setFitMode('fit')}>Fit</button><button type="button" className={fitMode === 'tune' ? 'active' : ''} aria-pressed={fitMode === 'tune'} onClick={() => setFitMode('tune')}>Tune</button></div>
        {fitMode === 'tune' && <div className="tuning-controls">
          <label className="field"><span>Tuning task</span><select value={tuningTask} onChange={(event) => { const task = event.target.value as typeof tuningTask; setTuningTask(task); setTuningScoring(task === 'regression' ? 'r2' : 'accuracy') }}><option value="classification">Classification</option><option value="regression">Regression</option></select></label>
          {tuningTask === 'classification' && <label className="field"><span>Score</span><select value={tuningScoring} onChange={(event) => setTuningScoring(event.target.value)}><option value="accuracy">Accuracy</option><option value="balanced_accuracy">Balanced accuracy</option><option value="f1_weighted">Weighted F1</option><option value="roc">ROC AUC</option><option value="apr">Average precision</option><option value="f-score">Macro F1</option></select></label>}
          <label className="field"><span>Trials</span><input type="number" min={1} max={100} step={1} value={tuningSamples} onChange={(event) => { const value = Math.max(1, Number(event.target.value) || 1); setTuningSamples(value); setTuningInitialPoints((current) => Math.min(current, value)) }} /></label>
          <label className="field"><span>Initial samples</span><input type="number" min={1} max={tuningSamples} step={1} value={tuningInitialPoints} onChange={(event) => setTuningInitialPoints(Math.min(tuningSamples, Math.max(1, Number(event.target.value) || 1)))} /></label>
          <label className="field"><span>Coverage weight</span><input type="number" min={0} max={1} step={0.1} value={tuningCoverageWeight} onChange={(event) => setTuningCoverageWeight(Math.min(1, Math.max(0, Number(event.target.value) || 0)))} /></label>
          <p className="tuning-note">Each trial evaluates a new parameter set. Larger datasets and supervised targets take longer.</p>
          {!tuningAvailable && <small>Install the app dependencies and restart the Explorer to enable tuning.</small>}
        </div>}
        <button type="button" className={`primary-button${activeStage === 2 ? ' workflow-action-next' : ''}`} onClick={startFit} disabled={!dataset || dataset.item_count < 2 || (representationSource === 'saved' && !featuresReady) || (representationSource === 'new' && invalidPca) || workflowBusy || invalidHierarchyLevels || invalidFalseNeighborSettings || restoringPipelineConfiguration || (fitMode === 'tune' && (!tuningAvailable || !targetColumn || tuningSamples < 1 || tuningInitialPoints < 1))}><StudioIcon name="play" />{fitting || busy ? 'Embedding…' : fitMode === 'tune' ? 'Tune and create map' : 'Create map'}</button>{fitMode === 'tune' && !targetColumn && <small>Select a metadata target before tuning.</small>}
      </div>
      </> : <div className="workflow-locked">
        <p className="intake-hint workflow-requirement">Select a dataset first.</p>
        <button type="button" className="primary-button" disabled><StudioIcon name="play" />Create map</button>
      </div>}
    </section>
    </>}
    </div>}
          </div>
        </section>
        {error && <div className="error-banner"><span>{error}</span><button onClick={() => setError('')}>Dismiss</button></div>}

    {run?.status === 'succeeded' && run.settings.tuning_results && <div className="tuning-results" data-collapsed={collapsedCards.has('tuning')}><div className="tuning-results-heading"><strong>Best tuning result</strong>{cardCaret('tuning', 'Best tuning result')}</div><span>{run.settings.tuning_results.task === 'regression' ? `R² ${run.settings.tuning_results.best_r2?.toFixed(3)} · MAE ${run.settings.tuning_results.best_mae?.toFixed(3)}` : `${run.settings.tuning_results.scoring} ${run.settings.tuning_results.best_score.toFixed(3)} · accuracy ${run.settings.tuning_results.best_accuracy?.toFixed(3)}`} · coverage ${run.settings.tuning_results.best_coverage.toFixed(3)} · objective ${run.settings.tuning_results.best_objective.toFixed(3)}</span><span>Best parameters: {Object.entries(run.settings.tuning_results.best_params).map(([key, value]) => `${key}=${String(value)}`).join(' · ')}</span></div>}

        {ready && <section className="pipeline-step view-settings" aria-labelledby="display-heading" data-collapsed={collapsedCards.has('display')}>
          <StudioHeading icon="display" id="display-heading" caret={cardCaret('display', 'Display')}>Display</StudioHeading>
          {dataset?.modality === 'graph' && <div className="display-setting-group">
            <h3>Graph layout</h3>
            <div className="graph-layout-controls">
              <RendererToggle label="Graph layout" value={graphLayout} onChange={setGraphLayout} options={[
                { value: 'dot', label: 'Graphviz dot', disabled: !availableGraphLayouts.includes('dot') },
                { value: 'force', label: 'D3 force' },
              ]} />
            </div>
            <small className="vectorizer-note">Double-click an item to see its full graph.</small>
            {graphLayout === 'force' && <ForceLayoutSettings options={forceOptions} onChange={setForceOptions} icon={<StudioIcon name="settings" />} />}
          </div>}
          <h3>Global view</h3>
          <div className="global-controls">{(columns.length > 0 || clusterCount > 0 || agreementColorAvailable) && <select value={colorSelection} onChange={(e) => setColorColumn(e.target.value)} aria-label="Color by metadata"><option value="">Color: uniform</option>{clusterCount > 0 && <option value={CLUSTER_COLUMN}>Color: cluster</option>}{agreementColorAvailable && <option value={AGREEMENT_COLUMN}>Color: agreement</option>}{agreementColorAvailable && combinedOptionColumn && <option value={labelAgreementMode(combinedOptionColumn)}>Color: label &amp; agreement</option>}{columns.map((column) => <option key={column} value={column}>Color: {column}</option>)}</select>}</div>
          <section className="plot-appearance" aria-label="Map appearance">
            <MapAppearanceSlider label="Dot size" min={50} max={300} step={5} unit="%" value={plotAppearance.dotSize}
              valueText={`${plotAppearance.dotSize}%`} onChange={(dotSize) => setPlotAppearance((current) => ({ ...current, dotSize }))} />
            {agreementColorAvailable && <BooleanSwitch label="Size by agreement" checked={sizingAgreement}
              onChange={sizeByAgreement => setPlotAppearance(current => ({ ...current, sizeByAgreement }))} />}
            {(dataset?.modality !== 'tabular' || sizingAgreement) && <MapAppearanceSlider label="Size contrast" min={0} max={3} step={0.1} value={plotAppearance.sizeContrast}
              title={sizingAgreement ? 'Size reflects the fraction of 15 preserved input-space neighbors. Zero makes all dots equal.' : dataset?.modality === 'image'
                ? 'Size reflects original image width × height in pixels. Zero makes all dots equal.'
                : dataset?.modality === 'graph'
                  ? 'Size reflects the number of nodes plus edges. Zero makes all dots equal.'
                  : 'Higher values make longer documents stand out. Zero makes all dots equal.'}
              valueText={plotAppearance.sizeContrast === 0 ? 'Equal sizes' : `Exponent ${plotAppearance.sizeContrast.toFixed(1)}`}
              onChange={(sizeContrast) => setPlotAppearance((current) => ({ ...current, sizeContrast }))} />}
            <MapAppearanceSlider label="Transparency" name="Point transparency" min={0} max={100} step={1} unit="%" value={plotAppearance.transparency}
              title="Make individual points fainter so overlapping points show density."
              valueText={`${plotAppearance.transparency}% transparent`}
              onChange={(transparency) => setPlotAppearance((current) => ({ ...current, transparency }))} />
            <div className="plot-appearance-fields">
              <label className="field"><span>Marker outline</span><select value={plotAppearance.outline} onChange={(e) => setPlotAppearance((current) => ({ ...current, outline: e.target.value as Outline }))}>
                <option value="none">None</option><option value="white">White</option><option value="black">Black</option>
              </select></label>
              <label className="field"><span>Color palette</span><select aria-label="Color palette" value={coloringAgreement ? plotAppearance.agreementPalette : plotAppearance.palette} onChange={e => {
                const value = e.target.value
                setPlotAppearance(current => coloringAgreement ? { ...current, agreementPalette: value as AgreementPaletteId } : { ...current, palette: value as PaletteId })
              }}>
                {Object.entries(coloringAgreement ? AGREEMENT_PALETTES : PALETTES).map(([key, palette]) => <option key={key} value={key}>{palette.label}</option>)}
              </select></label>
            </div>
          </section>
        </section>}
        <ServerCard icon={<StudioIcon name="server" />} restartIcon={<StudioIcon name="restart" />} onCleanup={(removedEmbeddings) => {
          configurationRestoreSequence.current += 1
          setRestoringPipelineConfiguration(false); setPendingPreprocessId('')
          fullViewCache.current.clear(); previewCache.current.clear(); detailCache.current.clear(); neighborsCache.current.clear()
          if (removedEmbeddings) {
            runLoadSequence.current += 1
            setStartMode('pipeline'); setRuns([]); setRunId(''); setPreprocess(null)
            setSelectedId(''); setSelectedPoint(null); setNeighborCenter(null); setViewBounds(null)
            setDetailOpen(false)
          }
          refreshWorkspace((revision) => revision + 1)
        }} />
      </aside>

    <section className={`panels explorer-views${mapRail ? ' has-map-rail' : ''}${neighborhoodRail ? ' has-neighborhood-rail' : ''}`} aria-label="Embedding views">
      <article id="workflow-explore" tabIndex={-1} className="panel global-panel" data-collapsed={collapsedCards.has('map')}>
        <PanelHeading icon="map2d" onIconClick={() => toggleCard('map')} iconLabel="Collapse Global view column" caret={mapRail ? cardCaret('map', 'Global view') : undefined} title={localRefit ? 'Viewport refit' : 'Global view'} count={showMap && view ? visiblePointCount : undefined} trailing={
          (ready || localRefit) ? <div className="viewport-refit-actions">
            {ready && <button type="button" className="viewport-refit-action" aria-label="Refit viewport"
              disabled={!run?.feature_path || !view || viewportBusy}
              title={run?.feature_path ? 'Fit IMSTE on the points currently in view' : 'Input features are not available for this map'}
              onClick={() => void refitViewport()}><StudioIcon name="focus" />{viewportBusy ? (mapMotion === 'animating' ? 'Animating…' : 'Refitting…') : 'Refit'}</button>}
            {ready && inspectionMode === 'path' && <button type="button" className="viewport-refit-action path-mobile-jump" onClick={() => document.querySelector('.neighborhood-panel')?.scrollIntoView({ block: 'start', behavior: 'smooth' })}><StudioIcon name="path" />Results</button>}
            {ready && savedForward && <button type="button" className="viewport-refit-action" aria-label="Forward to refit"
              disabled={viewportBusy} title="Reopen the saved refit without recomputing it"
              onClick={() => void openSavedRefit()}><StudioIcon name="forward" />Forward</button>}
            {nestedRefit && localRefit && <button type="button" className="viewport-refit-action" aria-label="Back one level" title="Back one level"
              disabled={viewportBusy || !runs.some((entry) => entry.id === localRefit.source_run_id)}
              onClick={() => void backToMap(localRefit.source_run_id, localRefit.bounds)}><StudioIcon name="back" />Back</button>}
            {localRefit && globalRefitSource && <button type="button" className="viewport-refit-action" aria-label="Back to global" title="Back to global"
              disabled={viewportBusy || !runs.some((entry) => entry.id === globalRefitSource)}
              onClick={() => void backToMap(globalRefitSource, localRefit.root_bounds ?? localRefit.bounds)}><StudioIcon name="map2d" />Global</button>}
          </div> : undefined
        } />
        <div className="global-plot" data-viewport-busy={viewportBusy}>
          {showMap && view ? <Plot
            ref={(node: any) => { plotRef.current = node?.el || node || null }}
            data={plotData} layout={plotLayout} config={plotConfig as any}
            onRelayout={refreshViewport as any}
            onInitialized={recordPlotViewport as any}
            onAfterPlot={() => recordPlotViewport(null, plotRef.current as PlotRoot)}
            style={{ width: '100%', height: '100%' }} useResizeHandler
          /> : <div className="empty-map"><div className="map-center">{mapStatus}</div></div>}
          {shownLiveFrame && <span className="viewport-transition-status live-epoch-label" role="status">
            {shownLiveFrame.stage === 'optimization' ? 'Optimization' : shownLiveFrame.stage === 'refinement' ? 'Refinement' : 'Resizing'} · {shownLiveFrame.step} / {shownLiveFrame.stage_steps}
          </span>}
          {ready && view && inspectionMode === 'path' && run && !viewportBusy && <PathOverlay plotRef={plotRef} path={activePath} shape={pathShape} width={pathWidth}
            drawing={pathDrawing && !detailOpen} runId={run.id} onFinish={path => { setMapPath(path); setPathDrawing(false); setPathFocus(null); setPathError(null) }} onCancel={() => setPathDrawing(false)} />}
          {ready && sizingAgreement && !coloringAgreement && !coloringLabelAgreement && !agreementColorValues && !viewportBusy &&
            <span className="viewport-transition-status" role="status">{activeAgreementColors?.status === 'error' ? `Agreement sizing unavailable: ${activeAgreementColors.message}` : `Calculating agreement sizes… ${Math.round(100*(activeAgreementColors?.progress ?? 0))}%`}</span>}
          {ready && viewportBusy && !shownLiveFrame && <span className="viewport-transition-status" role="status">{finalizingPreview ? 'Preparing map transitions…' : mapMotion === 'animating' ? 'Animating transition · 3 seconds' : mapMotion === 'loading' ? 'Loading the next map…' : 'Refitting viewport · keeping current map'}</span>}
        </div>
        <div className="panel-footer global-legend-footer" aria-label={coloringAgreement ? "Agreement color legend" : coloringLabelAgreement ? "Label and agreement color legend" : coloringClusters ? "Cluster color legend" : "Class color legend"}>
          {coloringAgreement && <div className="class-legend agreement-color-legend" role="status">
            {activeAgreementColors?.status === 'error' ? <span title={activeAgreementColors.message}>Agreement unavailable: {activeAgreementColors.message}</span>
              : agreementColorValues ? <><strong>Agreement · k={activeAgreementColors?.k ?? 15}</strong><span>0%</span><span className="agreement-color-ramp" style={{ background: `linear-gradient(to right,${agreementPalette.join(',')})` }} /><span>100%</span></>
              : <span>Calculating agreement… {Math.round(100 * (activeAgreementColors?.progress ?? 0))}%</span>}
          </div>}
          {coloringLabelAgreement ? <div className="label-agreement-legend">
            <div className="class-legend agreement-color-legend" role="status">
              {categoryValues.length > CLASS_PALETTE.length ? <span>Choose a label column with no more than {CLASS_PALETTE.length} categories.</span>
                : !groupedColors ? <span>Loading label colors…</span>
                : activeAgreementColors?.status === 'error' ? <span title={activeAgreementColors.message}>Agreement unavailable; showing label colors.</span>
                : agreementColorValues ? <><strong title="Lower agreement reduces saturation and lightens each label color toward white">Agreement · k={activeAgreementColors?.k ?? 15}</strong><span>0%</span><span className="agreement-color-ramp" title="White at 0% agreement; original label color at 100%" style={{ background: `linear-gradient(to right,${[0,.25,.5,.75,1].map(score => labelAgreementColor(mapPalette[0], score)).join(',')})` }} /><span>100%</span></>
                : <span>Calculating agreement… {Math.round(100 * (activeAgreementColors?.progress ?? 0))}% · showing label colors</span>}
            </div>
            {groupedColors && <ClassLegend categories={categoryValues} palette={mapPalette} isVisible={isCategoryVisible}
              onToggle={toggleCategory} onShowAll={selectedCategories !== null || hiddenCategories.length ? showAllCategories : undefined} />}
          </div> : groupedColors &&
            <ClassLegend categories={categoryValues} palette={mapPalette} isVisible={isCategoryVisible} itemName={coloringClusters ? "clusters" : "labels"}
              onToggle={toggleCategory} onShowAll={selectedCategories !== null || hiddenCategories.length ? showAllCategories : undefined} />}
        </div>
      </article>

      {!ready || !detailOpen ? <article className="panel neighborhood-panel" data-collapsed={collapsedCards.has('neighborhood')}>
        <PanelHeading icon="grid" title="Inspect" onIconClick={() => toggleCard('neighborhood')} iconLabel="Collapse Inspect column" caret={neighborhoodRail ? cardCaret('neighborhood', 'Inspect') : undefined} trailing={ready ? <RendererToggle variant="tabs" label="Inspection mode" value={inspectionMode} onChange={mode => { setInspectionMode(mode); setDetailOpen(false); setPathDrawing(mode === 'path' && mapPath?.runId !== run?.id); if (mode === 'path' && mapRail) toggleCard('map') }} options={[{ value: 'neighbors', label: 'Neighbors', icon: 'neighbors' }, { value: 'agreement', label: 'Agreement', icon: 'agreement' }, { value: 'outliers', label: 'Outliers', icon: 'outliers' }, { value: 'path', label: 'Path', icon: 'path' }]} /> : undefined} />
        {ready && inspectionMode === 'path' ? <>
          <div className="path-controls">
            <RendererToggle label="Path shape" value={pathShape} onChange={shape => { setPathShape(shape); setPathDrawing(true) }} options={[
              { value: 'line', label: 'Line', icon: 'straight' }, { value: 'arc', label: 'Arch', icon: 'arch' }, { value: 'bezier', label: 'Bézier', icon: 'bezier' }, { value: 'freehand', label: 'Freehand', icon: 'path' },
            ]} />
            <div className="path-actions">
              <button type="button" className="path-action path-mobile-jump" onClick={() => { if (mapRail) toggleCard('map'); requestAnimationFrame(() => document.getElementById('workflow-explore')?.scrollIntoView({ block: 'start', behavior: 'smooth' })) }}><StudioIcon name="map2d" />Map</button>
              <button type="button" className={`path-action${pathDrawing ? ' active' : ''}`} onClick={() => { if (mapRail) toggleCard('map'); setPathDrawing(!pathDrawing) }} aria-pressed={pathDrawing}><StudioIcon name="path" />{pathDrawing ? 'Cancel' : activePath ? 'Redraw' : 'Draw'}</button>
              <button type="button" className="path-action" disabled={!activePath} onClick={() => { setMapPath(null); setPathDrawing(true); setPathFocus(null) }}><StudioIcon name="trash" />Clear</button>
            </div>
            <MapAppearanceSlider label="Path thickness" value={pathWidth} min={.2} max={20} step={.2} unit="%" valueText={`${pathWidth}%`} onChange={value => { setPathWidth(value); setPathFocus(null); setPathError(null) }}
              title="Full corridor width as a percentage of the shorter viewport dimension when the path was drawn." />
            <div className="path-hint">{pathDrawing ? (pathShape === 'arc' ? 'Drag from start to end, then adjust the midpoint to bend the arch.' : pathShape === 'bezier' ? 'Drag from start to end, then adjust the two diamond anchors.' : pathShape === 'freehand' ? 'Draw freely on the map. Esc cancels.' : 'Drag from start to end on the map. Esc cancels.') : (activePath?.shape === 'arc' ? 'Drag either endpoint or the diamond midpoint to reshape the arch.' : activePath?.shape === 'bezier' ? 'Drag the two endpoints and two diamond anchors to reshape the curve.' : activePath?.shape === 'line' ? 'Drag either endpoint to adjust the line. Pan and zoom normally.' : 'Pan and zoom normally. Redraw to replace the path.')}</div>
          </div>
          {!activePath ? <div className="neighborhood-empty"><strong>Draw a path on the map</strong><span>Explore instances in order from start to end.</span></div>
            : pathError?.key === pathKey && !pathPoints ? <div className="neighborhood-empty" role="alert">{pathError.message}</div>
            : !pathPoints ? <div className="neighborhood-empty" role="status">Finding instances along the path…</div>
            : !matchedPath.length ? <div className="neighborhood-empty"><strong>No instances in the corridor</strong><span>Increase the thickness or draw a new path.</span></div>
            : <>
              <div className="path-results-heading">
                <strong>{matchedPath.length.toLocaleString()} instances</strong>
                {pathHistory.length ? <div className="path-history-actions">
                  <button type="button" aria-label="Back one path level" title="Back one level" onClick={backPathRange}><StudioIcon name="back" />Back</button>
                  <button type="button" className="path-overview-action" aria-label="Reset path overview" title="Return to the full 0–100% path" onClick={resetPathRange}><StudioIcon name="map2d" />0–100%</button>
                </div> : <span title="Progress between first and last matched instances">0% → 100%</span>}
              </div>
              <div className="path-results" ref={pathResultsRef} aria-label="Instances along path" style={{ '--path-columns': pathCapacity.columns } as React.CSSProperties}>
                {pathLayout.map(band => <section key={band.kind} className={`path-band path-band-${band.kind}`} aria-label={band.kind === 'overview' ? 'Whole path' : band.kind === 'focus' ? 'Expanded group' : band.kind === 'before' ? 'Earlier path' : 'Later path'}>
                  {band.kind !== 'overview' && <div className="path-band-heading">
                    <strong>{band.kind === 'focus' ? 'Expanded' : band.kind === 'before' ? 'Earlier' : 'Later'}</strong>
                    <span>{pathRangeText(band.range)} · {(band.range.end-band.range.start).toLocaleString()} instances</span>
                  </div>}
                  <div className="path-band-grid">
                    {band.buckets.map(bucket => {
                      const { point, along } = matchedPath[bucket.representative]
                      const group = bucket.count > 1
                      const range = pathRangeText(bucket)
                      const select = () => {
                        setSelectedId(point.id); setSelectedPoint({ x: point.x, y: point.y })
                        const bounds = actualViewport(plotRef.current as PlotRoot | null) ?? viewBounds
                        if (bounds && (point.x < bounds.xmin || point.x > bounds.xmax || point.y < bounds.ymin || point.y > bounds.ymax)) {
                          const w = bounds.xmax - bounds.xmin, h = bounds.ymax - bounds.ymin
                          setViewBounds({ xmin: point.x-w/2, xmax: point.x+w/2, ymin: point.y-h/2, ymax: point.y+h/2 })
                        }
                      }
                      return <button type="button" key={`${bucket.start}:${bucket.end}`} data-start={bucket.start} data-end={bucket.end} data-count={bucket.count}
                        className={`outlier-item agreement-item path-tile${group ? ' collapsed-path-tile' : ''}${selectedId === point.id ? ' active' : ''}`}
                        onClick={() => group ? focusPathRange(bucket) : select()}
                        onDoubleClick={group ? undefined : () => { select(); setDetailOpen(true) }}
                        aria-label={group ? `Expand ${bucket.count.toLocaleString()} instances, ${range}, representative ${point.id}` : `Select ${point.id}, ${range}`}
                        title={group ? `${point.id} represents ${bucket.count.toLocaleString()} instances · ${range} · click to expand` : `${point.id} · ${Math.round(along * 100)}% of drawn path · double-click to inspect`}>
                        <div className="outlier-preview agreement-preview"><NeighborPreview item={pathPreviews[point.id]} fontSize={neighborTextFontSize} /></div>
                        <span className="outlier-item-info"><strong>{point.id}</strong><span>{group && <b className="path-bucket-count">×{bucket.count.toLocaleString()} · </b>}{range}</span></span>
                      </button>
                    })}
                  </div>
                </section>)}
              </div>
            </>}
          <div className="panel-footer neighborhood-footer path-footer">
            <span>{matchedPath.length ? focusedRange ? 'Click a group to expand again' : 'Click a group to expand · double-click an item' : 'Ordered along the path'}</span>
          </div>
        </> : ready && inspectionMode === 'agreement' ? <>
          {selectedId && <div className="agreement-group-heading agreement-anchor-heading" style={{ '--agreement-color': SELECTED_INSTANCE_BLUE } as React.CSSProperties}>
            <span className="agreement-swatch" aria-hidden="true" /><strong>Selected point</strong>
          </div>}
          <div className="agreement-controls">
            {selectedId && <button type="button" className="outlier-item agreement-item agreement-anchor"
              style={{ '--agreement-color': SELECTED_INSTANCE_BLUE } as React.CSSProperties} title="Open the selected anchor item" aria-label={`Inspect selected anchor ${selectedId}`} onClick={() => setDetailOpen(true)}>
              <div className="outlier-preview agreement-preview agreement-anchor-preview"><NeighborPreview item={detail?.id === selectedId ? detail : sourcePreviews[selectedId]} fontSize={neighborTextFontSize} /></div>
              <span className="outlier-item-info agreement-anchor-label"><strong>{selectedId}</strong></span>
            </button>}
            <div className="agreement-control-values">
              <span className="agreement-score" aria-busy={agreementUpdating} aria-live="polite"
                title={agreementUpdating && activeAgreement ? 'Previous result while updating neighborhood size' : activeAgreementError ? activeAgreementError : undefined}>
                <strong>{activeAgreement ? `${activeAgreement.k ? Math.round(100 * activeAgreement.shared / activeAgreement.k) : 0}%` : '—%'}</strong>
                <span>{activeAgreement ? `${activeAgreement.shared}/${activeAgreement.k} preserved` : '— preserved'}</span>
              </span>
              <MapAppearanceSlider label="Neighbors (k)" value={agreementK} min={1} max={100} step={1} valueText={String(agreementK)} onChange={setAgreementK} />
            </div>
          </div>
          {!run?.feature_path ? <div className="neighborhood-empty"><strong>No input features available</strong><span>Fit a map with saved input features to compare neighborhoods.</span></div>
            : !selectedId ? <div className="neighborhood-empty"><strong>Select a point on the map</strong><span>Compare its nearest neighbors in input space and the current embedding.</span></div>
            : activeAgreementError && !activeAgreement ? <div className="neighborhood-empty" role="alert">{activeAgreementError}</div>
            : !activeAgreement ? <div className="neighborhood-empty" role="status">Comparing neighborhoods…</div>
            : activeAgreement.k === 0 ? <div className="neighborhood-empty">Include at least two points in the embedding.</div>
            : <>
              <div className="agreement-context">{activeAgreement.metric} input distance · entire current map</div>
              <div className="agreement-groups" aria-label="Neighborhood agreement groups">
                {AGREEMENT_GROUPS.map(group => {
                  const points = activeAgreement.neighbors.filter(point => point.category === group.category)
                  return <section className="agreement-group" key={group.category} style={{ '--agreement-color': group.color } as React.CSSProperties}>
                    <div className="agreement-group-heading"><span className="agreement-swatch" aria-hidden="true"/><strong>{group.label}</strong><span>{points.length}</span><small>{group.description}</small></div>
                    {points.length ? <div className="agreement-grid">
                      {points.map(point => {
                        const hidden = groupedColors && !isCategoryVisible(pointCategory(point, colorColumn))
                        return <button type="button" key={point.id} className={`outlier-item agreement-item${focusedAgreementId === point.id ? ' active' : ''}${hidden ? ' agreement-hidden' : ''}`}
                          onClick={() => focusAgreementPoint(point)}
                          onDoubleClick={() => { setSelectedId(point.id); setSelectedPoint({ x: point.x, y: point.y }); setDetailOpen(true) }}
                          title={`${point.id} · Input rank ${point.source_rank ?? 'outside top k'} · Map rank ${point.map_rank ?? 'outside top k'}${hidden ? ' · Hidden by legend' : ' · Click to locate, double-click to inspect'}`}>
                          <div className="outlier-preview agreement-preview"><NeighborPreview item={agreementPreviews[point.id]} fontSize={neighborTextFontSize} /></div>
                          <span className="outlier-item-info"><strong>{point.id}</strong><span>In {point.source_rank ?? '—'} · Map {point.map_rank ?? '—'}</span>{hidden && <small>Hidden by legend</small>}</span>
                        </button>
                      })}
                    </div> : <div className="agreement-empty-group">None</div>}
                  </section>
                })}
              </div>
            </>}
          <div className="panel-footer neighborhood-footer" role="status">{activeAgreementError && activeAgreement ? `Update failed · previous k=${activeAgreement.k}` : agreementUpdating && activeAgreement ? `Updating… · showing k=${activeAgreement.k}` : activeAgreement ? `${activeAgreement.total.toLocaleString()} map points · k=${activeAgreement.k} · Click a tile to locate it` : 'Input features vs. 2D embedding'}</div>
        </> : ready && inspectionMode === 'outliers' ? <>
          <div className="outlier-controls">
            <MapAppearanceSlider label="Neighbors (k)" value={outlierK} min={1} max={100} step={1} valueText={String(outlierK)} onChange={setOutlierK} />
            <MapAppearanceSlider label="Top candidates" value={outlierCount} min={1} max={100} step={1} valueText={String(outlierCount)} onChange={setOutlierCount} />
          </div>
          <div className="outlier-description">Zoom or pan to choose points. Local outlier factor (LOF) ranks candidates in the current map.</div>
          {activeOutlierError ? <div className="neighborhood-empty" role="alert">{activeOutlierError}</div>
            : !activeOutliers ? <div className="neighborhood-empty" role="status">Ranking visible points…</div>
            : activeOutliers.visible_count < 3 ? <div className="neighborhood-empty">Include at least three points to rank outliers.</div>
            : <div className="outlier-list" aria-label="Ranked outlier candidates">
              {activeOutliers.outliers.map(point => <button type="button" className={`outlier-item${selectedId === point.id ? ' active' : ''}`} key={point.id}
                onClick={() => { setSelectedId(point.id); setSelectedPoint({ x: point.x, y: point.y }) }}
                onDoubleClick={() => { setSelectedId(point.id); setSelectedPoint({ x: point.x, y: point.y }); setDetailOpen(true) }}
                title={`Rank ${point.rank} · ${point.id} · LOF ${point.lof.toFixed(3)} · ${point.mutual_neighbors} reciprocal neighbors. Double-click to inspect.`}>
                <span className="outlier-rank">{point.rank}</span>
                <div className="outlier-preview"><NeighborPreview item={outlierPreviews[point.id]} fontSize={neighborTextFontSize} /></div>
                <span className="outlier-item-info"><strong>{point.id}</strong><span>LOF {point.lof.toFixed(2)} · Mutual {point.mutual_neighbors}</span></span>
              </button>)}
            </div>}
          <div className="panel-footer neighborhood-footer" role="status">{activeOutliers ? `${activeOutliers.outliers.length} candidates · ${activeOutliers.visible_count.toLocaleString()} visible points · k=${activeOutliers.k}` : 'Current viewport · original coordinates'}</div>
        </> : <>
        {ready && <div className="grid-controls neighborhood-controls" role="group" aria-label="Neighborhood display">
            <label className="grid-size-control"><span>Grid size</span><output>{gridSize}×{gridSize}</output><input type="range" min={3} max={19} step={2} value={gridSize} style={rangeStyle(gridSize, 3, 19)} onChange={(e) => setGridSize(Number(e.target.value))} aria-label="Neighborhood width, odd sizes from 3 to 19" /></label>
            <div className="shape-toggle" role="group" aria-label="Neighborhood arrangement"><button type="button" className={gridShape === 'hex' ? 'active' : ''} aria-label="Hexagonal" title="Hexagonal" aria-pressed={gridShape === 'hex'} onClick={() => setGridShape('hex')}>Hex</button><button type="button" className={gridShape === 'square' ? 'active' : ''} aria-label="Square" title="Square" aria-pressed={gridShape === 'square'} onClick={() => setGridShape('square')}>Square</button></div>
            <button type="button" className="neighborhood-label-switch" role="switch"
              title={neighborhoodLabelColumn ? `Show ${neighborhoodLabelColumn} on neighborhood tiles` : 'Choose a map color column to label neighborhood tiles'}
              aria-label="Show neighborhood labels" aria-checked={labelsChecked} disabled={!labelsAvailable}
              onClick={() => setShowTargetLabels((visible) => !visible)}>
              <span>Labels</span><span className="label-switch-state" aria-hidden="true">{labelsChecked ? 'Yes' : 'No'}</span>
              <span className="label-switch-track" aria-hidden="true"><span /></span>
            </button>
            {dataset?.modality === 'text' && <label className="text-font-control" title="Text size in the neighborhood set"><span>Aa</span><input type="range" min={6} max={12} step={1} value={neighborTextFontSize} style={rangeStyle(neighborTextFontSize, 6, 12)} onChange={(e) => setNeighborTextFontSize(Number(e.target.value))} aria-label="Text preview font size" /><output>{neighborTextFontSize}px</output></label>}
          </div>}
        {!ready || !selectedId ? <div className="neighborhood-empty"><span className="empty-neighborhood-icon" aria-hidden="true">⌖</span><strong>{ready ? 'Select a point on the map' : 'No embedding selected'}</strong><span>{ready ? 'Then double-click a neighborhood tile to inspect it.' : 'Once a map is ready, select a point to explore nearby items.'}</span></div> : <div className={`neighborhood-grid ${gridShape}`} style={{ '--grid-size': gridSize } as React.CSSProperties}>
          {gridCells.map((cell) => {
            const point = cell.center ? undefined : cell.point
            const previewItem = cell.center ? (selectedId ? sourcePreviews[selectedId] || detail : undefined) : (point ? sourcePreviews[point.id] : undefined)
            const textPreview = previewItem?.modality === 'text'
            const labelValue = labelsChecked ? (point?.metadata?.[neighborhoodLabelColumn] ?? previewItem?.metadata?.[neighborhoodLabelColumn]) : undefined
            const labelText = labelValue == null || String(labelValue) === '' ? '' : String(labelValue)
            const labelPalette = neighborhoodLabelColumn === colorColumn ? mapPalette : CLASS_PALETTE
            const labelIndex = labelText && neighborhoodCategories.length <= CLASS_PALETTE.length ? neighborhoodCategories.indexOf(labelText) : -1
            const labelStyle = labelIndex >= 0 ? { '--target-label-color': paletteColor(labelPalette, labelIndex) } as React.CSSProperties : undefined
            const cellStyle = gridShape === 'hex' ? hexCellStyle(cell.row, cell.col, gridSize) : { gridRow: cell.row + 1, gridColumn: cell.col + 1 }
            return <button
              key={`${cell.row}-${cell.col}`}
              className={`neighbor-cell ${cell.center ? 'center-cell center-item-cell' : ''} ${point ? 'has-point' : ''} ${selectedId === point?.id ? 'is-selected' : ''} ${textPreview ? 'text-cell' : ''} ${labelIndex >= 0 ? 'target-label-edge' : ''} ${gridShape === 'hex' ? 'hex-cell' : ''}`}
              style={{ ...cellStyle, ...labelStyle }}
              onClick={() => { if (!cell.center && point) { setSelectedId(point.id); setSelectedPoint({ x: point.x, y: point.y }); setDetailOpen(false) } }}
              onDoubleClick={() => { if (cell.center) { if (selectedPoint) setDetailOpen(true) } else if (point) { setSelectedId(point.id); setSelectedPoint({ x: point.x, y: point.y }); setDetailOpen(true) } }}
              title={labelText ? `${neighborhoodLabelColumn}: ${labelText} · Double-click to inspect` : point ? `Click to center · double-click to inspect ${point.id}` : cell.center ? `Double-click to inspect ${selectedId || 'selected item'}` : 'No item in this direction'}
              disabled={!cell.center && !point}
            >
          {cell.center ? selectedId ? <NeighborPreview item={previewItem} fontSize={neighborTextFontSize} /> : <span className="center-cross">✦</span> : point ? <NeighborPreview item={previewItem} fontSize={neighborTextFontSize} /> : <span className="empty-cell-dot"/>}
              {labelText && <span className="neighborhood-item-label">{labelText}</span>}
            </button>
          })}
        </div>}
        <div className="panel-footer neighborhood-footer">{selectedId ? `${visibleNeighborhood.length} shown · Double-click a tile to inspect it` : ''}</div>
        </>}
      </article> :

      <article className="panel detail-panel" data-collapsed={collapsedCards.has('item')}>
        <PanelHeading icon="file" title="Selected item" onIconClick={() => toggleCard('item')} iconLabel="Collapse Selected item column" caret={neighborhoodRail ? cardCaret('item', 'Selected item') : undefined} trailing={<div className="detail-heading-actions"><button className="detail-close" type="button" onClick={() => setDetailOpen(false)} aria-label="Close selected item" title="Back to neighborhood">×</button></div>} />
        {dataset?.modality === 'text' && <label className="text-font-control selected-item-font-control" title="Text size in the selected item view"><span>Aa</span><input type="range" min={10} max={32} step={1} value={selectedTextFontSize} style={rangeStyle(selectedTextFontSize, 10, 32)} onChange={(e) => setSelectedTextFontSize(Number(e.target.value))} aria-label="Selected item text size" /><output>{selectedTextFontSize}px</output></label>}
        <div className={`detail-content ${detail?.modality === 'text' ? 'text-content' : ''}`}>
          {!detail ? <div className="empty-detail"><div className="detail-placeholder">↖</div><span>{selectedId ? "Loading selected item…" : "Choose an item from the map or neighborhood."}</span></div> : detail.modality === 'image' ? <div className={`image-detail ${imageNaturalSize ? 'natural-size' : 'fit-size'}`}><img src={detail.asset_url} alt={`Dataset item ${detail.id}`} draggable={false} onDoubleClick={(event) => { event.preventDefault(); event.stopPropagation(); setImageNaturalSize((current) => !current) }} title={`Double-click to ${imageNaturalSize ? 'fit image to panel' : 'show natural image size'}`} style={imageNaturalSize ? undefined : { display: 'block', width: '100%', height: '100%', maxWidth: 'none', maxHeight: 'none', objectFit: 'contain', imageRendering: 'auto' }} /></div> : detail.modality === 'text' ? <div className="text-detail"><div className="quote-mark">“</div><p style={{ fontSize: `${selectedTextFontSize}px` }}>{detail.text}</p></div> : detail.modality === 'tabular' ? <VectorDetail key={detail.id} values={detail.vector ?? []} names={detail.feature_names ?? []} /> : renderGraph()}
        </div>
        {detail && <div className="item-report" aria-label="Selected item information">
          <span><b>ID:</b><strong>{detail.id}</strong></span>
          {Object.entries(detail.metadata || {}).filter(([key]) => key.toLowerCase() !== 'id').map(([key, value]) => <span key={key}><b>{key.replace(/[_-]+/g, ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())}:</b><strong>{String(value)}</strong></span>)}
          <span><b>Type:</b><strong>{detail.modality}</strong></span>
        </div>}
      </article>
      }
    </section>
    </div>
  </main>
}

const STUDIO_ICONS = {
  server: 'M4 3h16v7H4zm0 11h16v7H4zm3-7h.1M7 18h.1',
  restart: 'M3 11a9 9 0 1 1 1.9 6M3 4v7h7',
  layers: 'm2 7 10-5 10 5-10 5L2 7Zm0 5 10 5 10-5M2 17l10 5 10-5',
  settings: 'M3 6h10m4 0h4M3 12h4m4 0h10M3 18h12m4 0h2 M17 6a2 2 0 1 1-4 0 2 2 0 0 1 4 0ZM11 12a2 2 0 1 1-4 0 2 2 0 0 1 4 0ZM19 18a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z',
  grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  neighbors: 'M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6ZM5 3a2 2 0 1 0 0 4 2 2 0 0 0 0-4Zm14 0a2 2 0 1 0 0 4 2 2 0 0 0 0-4ZM5 17a2 2 0 1 0 0 4 2 2 0 0 0 0-4Zm14 0a2 2 0 1 0 0 4 2 2 0 0 0 0-4ZM6.5 6.5l3.4 3.4m4.2 4.2 3.4 3.4m0-11-3.4 3.4m-4.2 4.2-3.4 3.4',
  outliers: 'M5 12a2 2 0 1 0 0 4 2 2 0 0 0 0-4Zm6 4a2 2 0 1 0 0 4 2 2 0 0 0 0-4Zm1-7a2 2 0 1 0 0 4 2 2 0 0 0 0-4ZM19 3a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5Z',
  agreement: 'M9 6a6 6 0 1 0 0 12A6 6 0 0 0 9 6Zm6 0a6 6 0 1 0 0 12 6 6 0 0 0 0-12Z',
  database: 'M3 6a9 3 0 1 0 18 0 9 3 0 1 0-18 0Zm0 0v12a9 3 0 0 0 18 0V6M3 12a9 3 0 0 0 18 0',
  display: 'M3 4h18v13H3zM8 21h8m-4-4v4',
  focus: 'M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5m-4-12v6m-3-3h6',
  back: 'M19 12H5m6-6-6 6 6 6',
  forward: 'M5 12h14m-6-6 6 6-6 6',
  map2d: 'M3 5l6-2 6 2 6-2v16l-6 2-6-2-6 2zM9 3v16m6-14v16M5.5 9h.1m6 4h.1m6-5h.1',
  straight: 'M4 19 20 5M4 19h.1M20 5h.1',
  arch: 'M3 18C7 2 17 2 21 18',
  bezier: 'M3 17C6 0 18 24 21 7M3 17h.1M21 7h.1',
  path: 'M3 18C5 8 10 22 12 12S19 3 21 6M3 18h.1M21 6h.1',
  scatter: 'M4 4v16h16 M9 14h.1m4-4h.1m4 3h.1m2-7h.1',
  file: 'M5 2h10l4 4v16H5zM14 2v5h5M8 12h8m-8 4h8',
  folder: 'M3 8V5h7l2 2h8v2M3 8h16a2 2 0 0 1 2 2l-2 8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z',
  plus: 'M12 5v14M5 12h14',
  upload: 'M12 16V3m-5 5 5-5 5 5M4 16v5h16v-5',
  play: 'm8 4 12 8-12 8V4Z',
  trash: 'M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
}

function RendererToggle<T extends string>({ label, value, options, onChange, variant = 'segmented' }: {
  label: string
  variant?: 'segmented' | 'tabs'
  value: T
  options: readonly { value: T; label: string; disabled?: boolean; icon?: keyof typeof STUDIO_ICONS }[]
  onChange: (value: T) => void
}) {
  return <div className={variant === 'tabs' ? 'inspection-tabs' : 'shape-toggle renderer-toggle'} role="group" aria-label={label}>
    {options.map((option) => <button key={option.value} type="button"
      className={value === option.value ? 'active' : ''} aria-pressed={value === option.value}
      disabled={option.disabled} title={option.disabled ? `${option.label} is unavailable on this server` : undefined}
      onClick={() => onChange(option.value)}>{option.icon && <StudioIcon name={option.icon} />}{option.label}</button>)}
  </div>
}

function StudioIcon({ name }: { name: keyof typeof STUDIO_ICONS }) {
  return <svg className="studio-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false"><path d={STUDIO_ICONS[name]} /></svg>
}

function HeadingIcon({ icon, onClick, label }: { icon: keyof typeof STUDIO_ICONS; onClick?: () => void; label?: string }) {
  return onClick ? <button type="button" className="heading-icon-button" aria-label={label} title={label} onClick={onClick}><StudioIcon name={icon} /></button> : <StudioIcon name={icon} />
}

function StudioHeading({ icon, children, id, caret, onIconClick, iconLabel }: { icon: keyof typeof STUDIO_ICONS; children: string; id?: string; caret: React.ReactNode; onIconClick?: () => void; iconLabel?: string }) {
  return <h2 className="studio-section-heading" id={id} aria-label={children}><HeadingIcon icon={icon} onClick={onIconClick} label={iconLabel} />{children}{caret}</h2>
}

function FileIntake({ file, accept, fileLabel, onChange, pending, action, onImport, folderName, onFolder, hideAction }: { file: File | null; accept: string; fileLabel: string; onChange: (file: File) => void; pending: boolean; action: string; onImport?: () => void; folderName?: string; onFolder?: (files: FileList) => void; hideAction?: boolean }) {
  return <div className="file-intake">
    {(file || folderName) && <div className="selected-file" role="status"><StudioIcon name={folderName ? "folder" : "file"} /><span>{folderName ?? file?.name}</span></div>}
    <div className="file-intake-actions">
      <label className="file-button"><StudioIcon name="folder" />{file ? 'Replace file' : 'Choose file'}<input type="file" aria-label={`${file ? 'Replace' : 'Choose'} ${fileLabel} file`} accept={accept} disabled={pending} onChange={(event) => {
        const selected = event.currentTarget.files?.[0]
        if (selected) onChange(selected)
        event.currentTarget.value = ''
      }} /></label>
      {onFolder && <label className="file-button"><StudioIcon name="folder" />{folderName ? 'Replace folder' : 'Choose folder'}<input type="file" aria-label="Choose text dataset folder" {...{ webkitdirectory: '' }} disabled={pending} onChange={event => {
        if (event.currentTarget.files?.length) onFolder(event.currentTarget.files)
        event.currentTarget.value = ''
      }} /></label>}
      {!hideAction && <button type={onImport ? 'button' : 'submit'} className="secondary-button" disabled={(!file && !folderName) || pending} onClick={onImport}><StudioIcon name="upload" />{pending ? 'Importing…' : action}</button>}
    </div>
  </div>
}

function FolderImagePreview({ files }: { files: File[] }) {
  const [urls, setUrls] = useState<string[]>([])
  const key = files.map(file => `${file.name}:${file.size}:${file.lastModified}`).join('|')
  useEffect(() => {
    const next = files.map(file => URL.createObjectURL(file))
    setUrls(next)
    return () => { next.forEach(url => URL.revokeObjectURL(url)) }
  }, [key])
  return <div className="intake-image-sample">{urls.map((url,i) => <img src={url} key={url} alt={files[i]?.name ?? 'Image preview'} />)}</div>
}

function BooleanSwitch({ label, checked, onChange, disabled, describedBy }: {
  label: string; checked: boolean; onChange: (checked: boolean) => void; disabled?: boolean; describedBy?: string
}) {
  return <label className="studio-boolean-switch">
    <input type="checkbox" role="switch" aria-label={label} checked={checked} disabled={disabled}
      aria-describedby={describedBy} onChange={event => onChange(event.currentTarget.checked)} />
    <span className="studio-switch-name">{label}</span>
    <span className="label-switch-state" aria-hidden="true">{checked ? 'Yes' : 'No'}</span>
    <span className="label-switch-track" aria-hidden="true"><span /></span>
  </label>
}

function Field({ label, value, onChange, kind, choices }: { label: string; value: unknown; onChange: (value: unknown) => void; kind: string; choices?: string[] }) {
  if (kind === 'bool' || kind === 'boolean') return <BooleanSwitch label={label} checked={Boolean(value)} onChange={onChange} />
  if (kind === 'choice' && choices) return <label className="field"><span>{label}</span><select value={String(value)} onChange={(e) => onChange(e.target.value)}>{choices.map((choice) => <option key={choice} value={choice}>{choice === 'embeddinggemma' ? 'EmbeddingGemma 2' : choice === 'none' || choice === 'pixels' ? 'Raw pixels' : choice === 'grayscale' ? 'Grayscale' : choice === 'rgb' ? 'RGB' : choice}</option>)}</select></label>
  if (typeof value === 'boolean') return <BooleanSwitch label={label} checked={value} onChange={onChange} />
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

function PanelHeading({ icon, title, trailing, caret, count, onIconClick, iconLabel }: { icon: keyof typeof STUDIO_ICONS; title: string; trailing?: React.ReactNode; caret?: React.ReactNode; count?: number; onIconClick?: () => void; iconLabel?: string }) {
  return <div className="panel-heading"><h2><HeadingIcon icon={icon} onClick={onIconClick} label={iconLabel} /><span className="panel-title">{title}</span>{count !== undefined && <span className="viewport-point-count" title="Points currently visible in the viewport">{count.toLocaleString()} {count === 1 ? 'point' : 'points'}</span>}</h2>{trailing}{caret}</div>
}

const NeighborPreview = memo(function NeighborPreview({ item, fontSize }: { item?: Item; fontSize?: number }) {
  if (!item) return <span className="preview-loading">…</span>
  if (item.modality === 'image') return <img className="neighbor-image" src={item.asset_url} alt={`Image ${item.id}`} loading="lazy" />
  if (item.modality === 'graph') return <MiniGraph graph={item.graph_view} label={item.id} />
  if (item.modality === 'tabular') return <VectorThumbnail values={item.vector ?? []} />
  return <span className="neighbor-text" style={fontSize ? { fontSize: `${fontSize}px` } : undefined} title={item.text}>{item.text || 'Empty text'}</span>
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
    {nodes.map((node) => <circle key={node.id} cx={node.px} cy={node.py} r="2.8"
      style={{ fill: graphLabelColor(node.label) }}>
      {node.label && <title>{node.label}</title>}
    </circle>)}
  </svg>
})

export default App
