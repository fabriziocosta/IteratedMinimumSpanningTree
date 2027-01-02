/** Persist UI selections per browser tab, without storing datasets or pending uploads. */
type Coordinates = { x: number; y: number }
type Bounds = { xmin: number; xmax: number; ymin: number; ymax: number }

export type ExplorerSession = {
  datasetId: string
  runId: string
  startMode: 'pipeline' | 'existing'
  modality: 'text' | 'image' | 'graph' | 'tabular'
  preprocessId: string
  estimator: Record<string, unknown>
  vectorizer: Record<string, unknown>
  targetColumn: string
  colorColumn: string
  hiddenCategories: string[]
  selectedCategories: string[] | null
  showTargetLabels: boolean
  showDatasetStats: boolean
  textColumn: string
  idColumn: string
  fitMode: 'fit' | 'tune'
  embeddingTransitions: number
  tuningTask: 'classification' | 'regression'
  tuningScoring: string
  tuningSamples: number
  tuningInitialPoints: number
  tuningCoverageWeight: number
  selectedId: string
  selectedPoint: Coordinates | null
  imageNaturalSize: boolean
  graphLayout: 'dot' | 'force' | null
  gridSize: number
  neighborTextFontSize: number
  selectedTextFontSize: number
  gridShape: 'square' | 'hex'
  viewBounds: Bounds | null
  detailOpen: boolean
}

const KEY = 'imste-explorer-session-v1'
const string = (value: unknown, fallback = '') => typeof value === 'string' ? value : fallback
const object = (value: unknown): Record<string, unknown> =>
  value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {}
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const number = (value: unknown, fallback: number, minimum: number, maximum: number) =>
  finite(value) ? Math.min(maximum, Math.max(minimum, value)) : fallback

export function isRetiredFitOption(name: string): boolean {
  return name === 'density_compaction' || name.startsWith('density_compaction_') ||
    name === 'decrowd_map' || name === 'decrowd_amount'
}

export function withoutRetiredFitOptions(estimator: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(Object.entries(estimator).filter(([name]) => !isRetiredFitOption(name)))
}

export function loadExplorerSession(): ExplorerSession {
  let stored: Record<string, unknown> = {}
  try { stored = object(JSON.parse(sessionStorage.getItem(KEY) || '{}')) } catch { /* Storage is optional. */ }
  const datasetId = string(stored.datasetId)
  const runId = datasetId ? string(stored.runId) : ''
  const selectedId = runId ? string(stored.selectedId) : ''
  const point = object(stored.selectedPoint)
  const bounds = object(stored.viewBounds)
  const tuningSamples = Math.round(number(stored.tuningSamples, 10, 1, 100))
  const gridRadius = Math.round((number(stored.gridSize, 7, 3, 19) - 1) / 2)
  const estimator = { ...object(stored.estimator) }
  if (runId && !Object.hasOwn(estimator, 'local_refinement')) estimator.local_refinement = false
  // Existing runs keep their settings. Upgrade older, unmodified fit drafts.
  if (!runId && stored.fitDefaultsVersion === 3 &&
      estimator.n_msts === 2 && estimator.n_epochs === 999 && estimator.negative_ratio === 2) {
    delete estimator.n_msts
  }
  const legacyDefaults = stored.fitDefaultsVersion == null &&
    estimator.n_msts === 15 && estimator.negative_ratio === 5 && estimator.n_epochs === 200
  const previousDefaults = stored.fitDefaultsVersion === 2 &&
    estimator.n_msts === 3 && estimator.negative_ratio === 2 && estimator.n_epochs === 50
  if (!runId && (legacyDefaults || previousDefaults) &&
      estimator.density_compaction == null && (estimator.density_compaction_sparse_fraction ?? 0.25) === 0.25) {
    delete estimator.n_msts
    delete estimator.negative_ratio
    delete estimator.n_epochs
  }

  // Migrate only an unmodified image draft; saved maps and custom drafts retain their settings.
  if (!runId && stored.modality === 'image' && stored.fitDefaultsVersion === 4) {
    const previousImageFit = {
      n_msts: 5, n_epochs: 30, negative_ratio: 2, learning_rate: .005, lambda_rep: .15,
      coarse_landmark_layout: true, point_false_neighbor_repair: true,
    }
    if (Object.entries(previousImageFit).every(([key, value]) => estimator[key] === value)) {
      for (const key of Object.keys(previousImageFit)) delete estimator[key]
    }
  }

  return {
    datasetId,
    runId,
    startMode: stored.startMode === 'existing' ? 'existing' : 'pipeline',
    modality: stored.modality === 'image' || stored.modality === 'graph' || stored.modality === 'tabular' ? stored.modality : 'text',
    preprocessId: datasetId ? string(stored.preprocessId) : '',
    estimator: withoutRetiredFitOptions(estimator),
    vectorizer: object(stored.vectorizer),
    targetColumn: datasetId ? string(stored.targetColumn) : '',
    colorColumn: datasetId ? string(stored.colorColumn) : '',
    hiddenCategories: datasetId && Array.isArray(stored.hiddenCategories) ? stored.hiddenCategories.filter((value): value is string => typeof value === 'string') : [],
    selectedCategories: !datasetId ? null
      : Array.isArray(stored.selectedCategories) ? stored.selectedCategories.filter((value): value is string => typeof value === 'string')
      : typeof stored.isolatedCategory === 'string' ? [stored.isolatedCategory] : null,
    showTargetLabels: stored.showTargetLabels === true,
    showDatasetStats: stored.showDatasetStats === true,
    textColumn: string(stored.textColumn, 'text'),
    idColumn: string(stored.idColumn, 'id'),
    fitMode: stored.fitMode === 'tune' ? 'tune' : 'fit',
    embeddingTransitions: Math.round(number(stored.embeddingTransitions, 4, 0, 8)),
    tuningTask: stored.tuningTask === 'regression' ? 'regression' : 'classification',
    tuningScoring: string(stored.tuningScoring, 'accuracy'),
    tuningSamples,
    tuningInitialPoints: Math.round(number(stored.tuningInitialPoints, 5, 1, tuningSamples)),
    tuningCoverageWeight: number(stored.tuningCoverageWeight, .4, 0, 1),
    selectedId,
    selectedPoint: selectedId && finite(point.x) && finite(point.y) ? { x: point.x, y: point.y } : null,
    imageNaturalSize: !!selectedId && stored.imageNaturalSize === true,
    graphLayout: stored.graphLayout === 'dot' || stored.graphLayout === 'force' ? stored.graphLayout : null,
    gridSize: 1 + 2 * gridRadius,
    neighborTextFontSize: Math.round(number(stored.neighborTextFontSize, 12, 6, 12)),
    selectedTextFontSize: Math.round(number(stored.selectedTextFontSize, 16, 10, 32)),
    gridShape: stored.gridShape === 'hex' ? 'hex' : 'square',
    viewBounds: runId && finite(bounds.xmin) && finite(bounds.xmax) && finite(bounds.ymin) && finite(bounds.ymax)
      && bounds.xmin < bounds.xmax && bounds.ymin < bounds.ymax
      ? { xmin: bounds.xmin, xmax: bounds.xmax, ymin: bounds.ymin, ymax: bounds.ymax } : null,
    detailOpen: !!selectedId && stored.detailOpen === true,
  }
}

export function saveExplorerSession(session: ExplorerSession) {
  try { sessionStorage.setItem(KEY, JSON.stringify({ ...session, fitDefaultsVersion: 5 })) } catch { /* Storage is optional. */ }
}
