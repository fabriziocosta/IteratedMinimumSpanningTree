import test from 'node:test'
import assert from 'node:assert/strict'
import { findSavedFit } from '../src/fitReuse.ts'

const options = { n_epochs: 2000, n_msts: 2, random_state: 42, coarse_landmark_layout: false }
const fit = (id, extra = {}) => ({
  id, dataset_id: 'mnist', status: 'succeeded', stage: 'complete', feature_path: '/features',
  ...extra,
  settings: {
    estimator: options, preprocess_id: 'raw-pixels', target_column: null,
    ...extra.settings,
  },
})
const find = (runs, fitOptions = options) =>
  findSavedFit(runs, 'mnist', 'raw-pixels', '', fitOptions, x => ({ random_state: 42, ...x }))

test('opens the newest complete fit with exactly matching effective settings', () => {
  const newest = fit('newest', { settings: { estimator: { coarse_landmark_layout: false, n_msts: 2, n_epochs: 2000 } } })
  assert.equal(find([fit('different seed', { settings: { estimator: { ...options, random_state: 7 } } }), newest, fit('older')]), newest)
  assert.equal(find([newest], { ...options, random_state: null }), undefined)
})
test('never substitutes another dataset, prepared input, target, tuned fit, or viewport', () => {
  const excluded = [
    fit('dataset', { dataset_id: 'fashion' }),
    fit('input', { settings: { preprocess_id: 'pca-50' } }),
    fit('target', { settings: { target_column: 'label' } }),
    fit('tune', { settings: { tuning: { task: 'classification' } } }),
    fit('results', { settings: { tuning_results: { best_params: {} } } }),
    fit('viewport', { settings: { viewport_refit: {} } }),
    fit('not complete', { status: 'running' }),
    fit('import', { stage: 'imported' }),
    fit('no features', { feature_path: null }),
    fit('indeterminate legacy defaults', { settings: { estimator: { n_msts: 2, n_epochs: 2000 } } }),
  ]
  assert.equal(find(excluded), undefined)
})

test('plain and locally refined fits are distinct cache entries', () => {
  const plain = fit('pre-refinement saved map')
  const hybrid = fit('hybrid', { settings: { estimator: { ...options, local_refinement: true } } })
  const match = (local) => findSavedFit([hybrid, plain], 'mnist', 'raw-pixels', '',
    { ...options, local_refinement: local }, x => ({ local_refinement: false, ...x }))
  assert.equal(match(false), plain)
  assert.equal(match(true), hybrid)
  assert.equal(findSavedFit([plain], 'mnist', 'raw-pixels', '',
    { ...options, local_refinement: true }, x => ({ local_refinement: false, ...x })), undefined)
})
