type Options = Record<string, unknown>

type SavedFit = {
  dataset_id: string
  status: string
  stage: string
  feature_path?: string | null
  settings: {
    estimator: Options
    preprocess_id?: string | null
    target_column?: string | null
    tuning?: unknown
    tuning_results?: unknown
    viewport_refit?: unknown
  }
}

function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical)
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b))
      .map(([key, item]) => [key, canonical(item)]))
  }
  return value
}

export function fitSettingsKey(value: Options): string {
  return JSON.stringify(canonical(value))
}

/** Runs arrive newest first. Reuse only an exact, full, untuned fit of the prepared features. */
export function findSavedFit<T extends SavedFit>(
  runs: T[], datasetId: string, preprocessId: string, targetColumn: string,
  estimator: Options, effectiveOptions: (saved: Options) => Options,
): T | undefined {
  const key = fitSettingsKey(estimator)
  return runs.find((run) =>
    run.dataset_id === datasetId && run.status === 'succeeded' &&
    run.stage === 'complete' && !!run.feature_path &&
    run.settings.preprocess_id === preprocessId &&
    (run.settings.target_column || '') === targetColumn &&
    !run.settings.viewport_refit && !run.settings.tuning && !run.settings.tuning_results &&
    // Older runs might not have recorded the active defaults from their fit.
    Object.hasOwn(run.settings.estimator, 'coarse_landmark_layout') &&
    fitSettingsKey(effectiveOptions(run.settings.estimator)) === key)
}
