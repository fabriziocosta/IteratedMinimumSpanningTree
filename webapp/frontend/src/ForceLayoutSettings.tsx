import { rangeStyle } from './rangeStyle'
import { useEffect, useId, useState } from 'react'
import type { ReactNode } from 'react'
import './ForceLayoutSettings.css'

const CONTROLS = {
  repulsion: { label: 'Node repulsion', hint: 'Pushes nodes apart.', min: 0, max: 800, step: 10, initial: 150, unit: '' },
  distance: { label: 'Link distance', hint: 'Target length of each link.', min: 25, max: 200, step: 1, initial: 76, unit: ' px' },
  link: { label: 'Link strength', hint: 'How strongly linked nodes seek their target distance.', min: 0, max: 100, step: 1, initial: 46, unit: '%' },
  center: { label: 'Centering strength', hint: 'Pulls nodes toward the middle.', min: 0, max: 25, step: 1, initial: 7, unit: '%' },
} as const

type Setting = keyof typeof CONTROLS
export type ForceLayoutOptions = Record<Setting, number>
const keys = Object.keys(CONTROLS) as Setting[]
const DEFAULTS = Object.fromEntries(keys.map((key) => [key, CONTROLS[key].initial])) as ForceLayoutOptions
const STORAGE = 'imste:force-layout-options:v1'

function readOptions(raw: string | null): ForceLayoutOptions {
  try {
    const parsed: Partial<ForceLayoutOptions> | null = JSON.parse(raw ?? 'null')
    const result = { ...DEFAULTS }
    for (const key of keys) {
      const value = parsed?.[key]
      const { min, max, step } = CONTROLS[key]
      if (typeof value === 'number' && Number.isFinite(value)) {
        result[key] = Math.min(max, Math.max(min, min + Math.round((value - min) / step) * step))
      }
    }
    return result
  } catch { return DEFAULTS }
}

export function useForceLayoutOptions() {
  const [options, setOptions] = useState(() => {
    try { return readOptions(localStorage.getItem(STORAGE)) } catch { return DEFAULTS }
  })
  useEffect(() => {
    const receive = (event: StorageEvent) => {
      if (event.key === STORAGE || event.key === null) setOptions(readOptions(event.newValue))
    }
    window.addEventListener('storage', receive)
    return () => window.removeEventListener('storage', receive)
  }, [])

  function save(next: ForceLayoutOptions) {
    setOptions(next)
    try { localStorage.setItem(STORAGE, JSON.stringify(next)) } catch { /* Controls still work without storage. */ }
  }
  return [options, save] as const
}

export function ForceLayoutSettings({ options, onChange, icon }: {
  options: ForceLayoutOptions
  onChange: (options: ForceLayoutOptions) => void
  icon?: ReactNode
}) {
  const helpId = useId()
  return <details className="settings-disclosure force-layout-settings">
    <summary>{icon}D3 layout settings</summary>
    <div className="force-layout-sliders">
      {keys.map((key) => {
        const { label, hint, min, max, step, unit } = CONTROLS[key]
        const display = `${options[key]}${unit}`
        const description = `${helpId}-${key}`
        return <label key={key} className="field force-layout-slider">
          <span className="force-layout-slider-label">{label}<output aria-hidden="true">{display}</output></span>
          <input type="range" min={min} max={max} step={step} value={options[key]} style={rangeStyle(options[key], min, max)}
            aria-label={label} aria-valuetext={display} aria-describedby={description}
            onChange={(event) => onChange({ ...options, [key]: Number(event.currentTarget.value) })} />
          <small id={description}>{hint}</small>
        </label>
      })}
    </div>
    <button type="button" className="reset-button" onClick={() => onChange(DEFAULTS)}
      disabled={keys.every((key) => options[key] === DEFAULTS[key])}>Reset defaults</button>
  </details>
}
