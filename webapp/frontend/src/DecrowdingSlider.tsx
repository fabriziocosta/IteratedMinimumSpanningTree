import { useRef } from 'react'

type Props = {
  value: number
  disabled?: boolean
  status: string
  onPreview: (amount: number) => void
  onCommit: (amount: number) => void
  onCancel: () => void
}

export function DecrowdingSlider({ value, disabled, status, onPreview, onCommit, onCancel }: Props) {
  const changed = useRef(false)
  const commit = (value: number) => {
    if (!changed.current) return
    changed.current = false
    onCommit(value)
  }
  return <label className="field decrowding-slider">
    <span>De-crowding</span>
    <div className="decrowding-slider-row">
      <input type="range" min={0} max={3} step={0.1} value={value} disabled={disabled}
        aria-label="De-crowding" aria-valuetext={value === 0 ? 'Off' : value.toFixed(1)}
        aria-describedby="decrowding-slider-status"
        onChange={(event) => {
          changed.current = true
          onPreview(event.currentTarget.valueAsNumber)
        }}
        onPointerUp={(event) => commit(event.currentTarget.valueAsNumber)}
        onPointerCancel={() => { changed.current = false; onCancel() }}
        onBlur={(event) => commit(event.currentTarget.valueAsNumber)}
        onKeyUp={(event) => {
          if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown'].includes(event.key)) {
            commit(event.currentTarget.valueAsNumber)
          }
        }}
        onKeyDown={(event) => {
          if (event.key === 'Escape') {
            changed.current = false
            onCancel()
          }
        }}
      />
      <output aria-hidden="true">{value.toFixed(1)}</output>
    </div>
    <small className="intake-hint" id="decrowding-slider-status" role="status">{status}</small>
  </label>
}
