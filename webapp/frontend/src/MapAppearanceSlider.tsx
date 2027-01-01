import { useState } from 'react'
import { rangeStyle } from './rangeStyle'

type Props = {
  label: string
  name?: string
  title?: string
  value: number
  min: number
  max: number
  step: number
  unit?: '%'
  valueText: string
  onChange: (value: number) => void
}

export function MapAppearanceSlider({ label, name = label, title, value, min, max, step, unit, valueText, onChange }: Props) {
  const [draft, setDraft] = useState<string | null>(null)
  const decimals = step < 1 ? String(step).split('.')[1]?.length ?? 0 : 0
  const normalize = (n: number) => Number(Math.min(max, Math.max(min, min + Math.round((n - min) / step) * step)).toFixed(decimals))
  const commit = () => {
    if (draft !== null && draft.trim() !== '' && Number.isFinite(Number(draft))) onChange(normalize(Number(draft)))
    setDraft(null)
  }

  return <div className="field plot-dot-size" title={title}>
    <span>{label}</span>
    <div className="appearance-slider-row">
      <input type="range" min={min} max={max} step={step} value={value} style={rangeStyle(value, min, max)} aria-label={name} aria-valuetext={valueText}
        onChange={(event) => { setDraft(null); onChange(event.currentTarget.valueAsNumber) }} />
      <div className="appearance-stepper">
        <input type="number" min={min} max={max} step={step} inputMode={decimals ? 'decimal' : 'numeric'}
          value={draft ?? value.toFixed(decimals)} aria-label={`${name} value${unit ? ' in percent' : ''}`}
          onChange={(event) => {
            const input = event.currentTarget
            setDraft(input.value)
            if (input.value !== '' && input.validity.valid) onChange(input.valueAsNumber)
          }}
          onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === 'Enter') { event.preventDefault(); commit() }
            if (event.key === 'Escape') { event.preventDefault(); setDraft(null) }
          }} />
        {unit && <span aria-hidden="true">{unit}</span>}
        <div className="appearance-stepper-arrows">
          {[1, -1].map((direction) => <button key={direction} type="button"
            aria-label={`${direction > 0 ? 'Increase' : 'Decrease'} ${name.toLowerCase()}`}
            disabled={direction > 0 ? value >= max : value <= min}
            onClick={() => { setDraft(null); onChange(normalize(value + direction * step)) }}>
            <svg viewBox="0 0 12 8" aria-hidden="true"><path d={direction > 0 ? 'm2 6 4-4 4 4' : 'm2 2 4 4 4-4'} /></svg>
          </button>)}
        </div>
      </div>
    </div>
  </div>
}
