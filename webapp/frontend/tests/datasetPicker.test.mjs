import test from 'node:test'
import assert from 'node:assert/strict'
import { datasetChoices } from '../src/datasetPicker.ts'

const record = (id, name, modality, item_count, created_at, extra = {}) => ({ id, name, modality, item_count, created_at, ...extra })
const records = [
  record('new', 'mnist-full', 'image', 70000, '2027-01-01'),
  record('old', 'MNIST-full-70000', 'image', 70000, '2026-12-01'),
  record('medium', 'mnist-full', 'image', 10000, '2026-12-01'),
  record('fashion', 'Fashion-MNIST', 'image', 70000, '2026-12-01'),
  record('graph-a', 'CloudTrail', 'graph', 400, '2026-12-01'),
  record('graph-b', 'CloudTrail', 'graph', 4000, '2026-12-01'),
  record('hidden', 'MNIST', 'image', 70000, '2027-01-02', { picker_hidden: true }),
]
test('deduplicates standard aliases, keeps different sizes, prefers most recent visible record', () => {
  const choices = datasetChoices(records, '')
  assert.equal(choices.length, 5)
  assert.equal(choices[0].label, 'MNIST')
  assert.equal(choices[0].dataset.id, 'new')
  assert.equal(datasetChoices(records, 'old')[0].dataset.id, 'old')
  assert.equal(records.length, 7)
})
test('duplicate text imports collapse; active record is retained', () => {
  const entries = [
    record('a', '20 Newsgroups', 'text', 18331, '2026-12-01'),
    record('b', 'news20-text', 'text', 18331, '2027-01-01'),
    record('c', 'Aesop Fables', 'text', 313, '2026-12-01'),
    record('d', 'Aesop Fables', 'text', 313, '2027-01-01'),
  ]
  assert.deepEqual(datasetChoices(entries, 'a').map(x=>x.dataset.id), ['a','d'])
})
