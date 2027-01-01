import type { CSSProperties } from 'react'

/** Keep the thin slider's filled track synchronized with its numeric value. */
export function rangeStyle(value: number, min: number, max: number): CSSProperties {
  const progress = max > min ? Math.min(100, Math.max(0, 100 * (value - min) / (max - min))) : 0
  return { '--range-progress': `${progress}%` } as CSSProperties
}
