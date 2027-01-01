/** Presentation only: keep every stored dataset and its maps, but list repeated imports once. */
type DatasetChoice = {
  id: string
  name: string
  modality: string
  item_count: number
  created_at: string
  picker_hidden?: boolean
}

function displayDatasetName(dataset: DatasetChoice): string {
  const name = dataset.name.trim()
  const normalized = name.toLowerCase()
  // Standard full benchmark datasets have been imported under several names.
  if (dataset.modality === 'image' && dataset.item_count === 70000) {
    if (['mnist-full', 'mnist-full-70000', 'mnist'].includes(normalized)) return 'MNIST'
    if (['fashion-mnist-full', 'fashion-mnist'].includes(normalized)) return 'Fashion-MNIST'
    if (['kuzushiji-mnist-full', 'kuzushiji-mnist'].includes(normalized)) return 'Kuzushiji-MNIST'
  }
  if (dataset.modality === 'text' && dataset.item_count === 18331 &&
    ['news20-text', '20 newsgroups'].includes(normalized)) return '20 Newsgroups'
  return name
}

export function datasetChoices<T extends DatasetChoice>(datasets: T[], activeId: string): { dataset: T; label: string }[] {
  const choices = new Map<string, { dataset: T; label: string }>()
  for (const dataset of datasets) {
    if (dataset.picker_hidden) continue
    const label = displayDatasetName(dataset)
    // Different modalities and sample sizes remain separate choices.
    const key = JSON.stringify([dataset.modality, label.toLowerCase(), dataset.item_count])
    const existing = choices.get(key)
    if (!existing || dataset.id === activeId ||
      (existing.dataset.id !== activeId && dataset.created_at > existing.dataset.created_at)) {
      choices.set(key, { dataset, label })
    }
  }
  return [...choices.values()]
}
