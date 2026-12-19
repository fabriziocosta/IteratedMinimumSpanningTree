import { useLayoutEffect, useRef, useState, type CSSProperties } from 'react'
import { paletteColor } from './plotlyAppearance'

export function ClassLegend({ categories, palette, isVisible, onToggle, onShowAll, itemName = "labels" }: {
  categories: string[]
  palette: readonly string[]
  isVisible: (category: string) => boolean
  onToggle: (category: string) => void
  onShowAll?: () => void
  itemName?: string
}) {
  const legend = useRef<HTMLDivElement>(null)
  const measure = useRef<HTMLDivElement>(null)
  const [columns, setColumns] = useState(1)

  useLayoutEffect(() => {
    const grid = legend.current
    const probe = measure.current
    if (!grid || !probe) return

    const fit = () => {
      const gap = parseFloat(getComputedStyle(grid).columnGap) || 0
      const width = grid.getBoundingClientRect().width
      const widest = probe.getBoundingClientRect().width
      // Use equal-width columns only if the widest complete entry fits.
      const max = Math.min(10, categories.length)
      setColumns(Math.max(1, Math.min(max, Math.floor((width + gap) / (widest + gap)))))
    }
    fit()
    const observer = new ResizeObserver(fit)
    observer.observe(grid)
    observer.observe(probe)
    return () => observer.disconnect()
  }, [categories])

  return <div className="class-legend-container">
    <div className="class-legend-actions"><button type="button" disabled={!onShowAll} onClick={onShowAll}>Show all {itemName}</button></div>
    <div className="class-legend" data-columns={columns}
      style={{ "--legend-columns": columns } as CSSProperties} ref={legend}>
      {categories.map((category, index) => {
        const label = category || '(empty)'
        const visible = isVisible(category)
        return <button type="button" className={`class-legend-item ${visible ? '' : 'is-hidden'}`}
          key={category} title={`Click to add or remove ${label} from the visible ${itemName}.`}
          aria-pressed={visible} onClick={() => onToggle(category)}>
          <i aria-hidden="true" style={{ backgroundColor: paletteColor(palette, index) }} /><span>{label}</span>
        </button>
      })}
      <div className="class-legend-measure-clip" aria-hidden="true">
        <div className="class-legend-measure" ref={measure}>
          {categories.map((category) => <span key={category} className="class-legend-item"><i /><span>{category || '(empty)'}</span></span>)}
        </div>
      </div>
    </div>
  </div>
}
