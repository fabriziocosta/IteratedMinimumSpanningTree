/* Semantic Studio's categorical palettes, alongside Explorer's original colors. */
export const EXPLORER_PALETTE = ['#526fdd', '#e87967', '#47a88e', '#e9aa48', '#8f72c8', '#4c9ab8', '#c26496', '#8b9d49', '#d78043', '#6873aa', '#63a67a', '#ba6d64', '#a68a48', '#6277a2', '#9a6d9f', '#477d72', '#cb9569', '#737f87', '#af5869', '#64845b']
export const PALETTES = {
  explorer: { label: 'Explorer', colors: EXPLORER_PALETTE },
  studio: { label: 'Studio', colors: ['#008270','#bf5d42','#505999','#ad8700','#406d94','#743e7d','#496131','#9b4c63','#3f817d','#6d6859','#946e22','#875153'] },
  contrast: { label: 'High contrast', colors: ['#1f77b4','#e6550d','#2ca02c','#d62728','#9467bd','#8c564b','#d65a9b','#5f6368','#a4a518','#17a3b8','#514db1','#b35900','#6b912c','#bd3f74','#307974','#8a7e28','#604a92','#547bad','#933a12','#496225'] },
  okabe: { label: 'Okabe–Ito', colors: ['#0072b2','#e69f00','#009e73','#cc79a7','#d55e00','#56b4e9','#f0e442','#222222'] },
  viridis: { label: 'Viridis', colors: ['#440154','#31688e','#35b779','#b8de29','#482878','#21918c','#6ece58','#3e4989','#26828e','#1f9e89','#fde725','#355f8d'] },
  plasma: { label: 'Plasma', colors: ['#0d0887','#9c179e','#ed7953','#fbd524','#5302a3','#cc4778','#fdb32f','#7e03a8','#db5c68','#f89540','#f0f921','#b12a90'] },
  turbo: { label: 'Turbo', colors: ['#30123b','#3f9bfd','#77fe69','#fac626','#c92903','#4962dc','#18d5cc','#b6f536','#f36b19','#7a0403','#4657c9','#c8ef34'] },
} as const

// Sequential palettes use ordered stops, unlike the categorical palettes above.
export const AGREEMENT_PALETTES = {
  plasma: { label: 'Plasma', colors: ['#0d0887','#41049d','#6a00a8','#8f0da4','#b12a90','#cc4778','#e16462','#f2844b','#fca636','#fcce25','#f0f921'] },
  viridis: { label: 'Viridis', colors: ['#440154','#482475','#414487','#355f8d','#2a788e','#21918c','#22a884','#44bf70','#7ad151','#bddf26','#fde725'] },
  blues: { label: 'Blues', colors: ['#08306b','#08519c','#2171b5','#4292c6','#6baed6','#9ecae1','#c6dbef','#deebf7','#f7fbff'] },
  ylgn: { label: 'Yellow–Green', colors: ['#004529','#006837','#238443','#41ab5d','#78c679','#addd8e','#d9f0a3','#f7fcb9','#ffffe5'] },
} as const
export type AgreementPaletteId = keyof typeof AGREEMENT_PALETTES

export type PaletteId = keyof typeof PALETTES
export type Outline = 'none' | 'white' | 'black'
export type PlotlyAppearance = { palette: PaletteId; outline: Outline; dotSize: number; sizeContrast: number; transparency: number; sizeByAgreement: boolean; agreementPalette: AgreementPaletteId }

const KEY = 'imste-explorer-plotly-appearance'
const DEFAULT: PlotlyAppearance = { palette: 'explorer', outline: 'none', dotSize: 100, sizeContrast: 1, transparency: 16, sizeByAgreement: false, agreementPalette: 'plasma' }

export function loadAppearance(): PlotlyAppearance {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || '{}')
    const size = saved?.dotSize
    const contrast = saved?.sizeContrast
    const transparency = saved?.transparency
    return {
      palette: Object.hasOwn(PALETTES, saved?.palette) ? saved.palette : DEFAULT.palette,
      outline: saved?.outline === 'white' || saved?.outline === 'black' ? saved.outline : DEFAULT.outline,
      dotSize: Number.isFinite(size) ? Math.max(50, Math.min(300, Math.round(size / 5) * 5)) : DEFAULT.dotSize,
      sizeContrast: Number.isFinite(contrast) ? Math.min(3, Math.max(0, Math.round(10 * contrast) / 10)) : DEFAULT.sizeContrast,
      sizeByAgreement: saved?.sizeByAgreement === true,
      agreementPalette: Object.hasOwn(AGREEMENT_PALETTES, saved?.agreementPalette) ? saved.agreementPalette : DEFAULT.agreementPalette,
      transparency: Number.isFinite(transparency) ? Math.min(100, Math.max(0, Math.round(transparency))) : DEFAULT.transparency,
    }
  } catch { return DEFAULT }
}

export function saveAppearance(appearance: PlotlyAppearance) {
  try { localStorage.setItem(KEY, JSON.stringify(appearance)) } catch { /* Optional browser storage. */ }
}

export function markerLine(outline: Outline) {
  return { color: outline === 'white' ? '#ffffff' : '#000000', width: outline === 'none' ? 0 : 1 }
}

export function paletteColor(palette: readonly string[], index: number) {
  return palette[index % palette.length]
}


// Same log-power curve as Semantic Studio, using a reference for each data type.
export const SIZE_REFERENCE = { text: 200, image: 224 * 224, graph: 100 } as const
export function contrastMarkerDiameter(value: number | undefined, reference: number, contrast: number, scale: number) {
  const normalized = typeof value === 'number' && Number.isFinite(value) && value >= 0
    ? Math.log1p(value) / Math.log1p(reference) : 1
  return scale * Math.min(28, Math.max(3, 8 * normalized ** contrast))
}

// Keep zero-agreement points visible and preserve an equal-size setting at
// contrast 0. A midpoint score has the base diameter at every contrast.
export function agreementMarkerDiameter(fraction: number | undefined, contrast: number, scale: number, base = 8) {
  const agreement = typeof fraction === 'number' && Number.isFinite(fraction) ? Math.max(0, Math.min(1, fraction)) : .5
  return scale * Math.min(28, Math.max(2.5, base * (.5 + agreement) ** contrast))
}

// Reduce HSL saturation and increase HSL lightness linearly towards white,
// preserving hue. The new chroma determines the scale of each RGB channel's
// offset from its original lightness. Unknown scores retain the base color.
export function labelAgreementColor(base: string, fraction: number | null | undefined): string {
  if (typeof fraction !== 'number' || !Number.isFinite(fraction) || fraction >= 1) return base
  if (!/^#[0-9a-f]{6}$/i.test(base)) return base
  if (fraction <= 0) return '#ffffff'
  const channels = [1, 3, 5].map(offset => parseInt(base.slice(offset, offset + 2), 16))
  const lo = Math.min(...channels), hi = Math.max(...channels)
  const lightness = (lo + hi) / 2
  const chroma = hi - lo
  const saturation = chroma === 0 ? 0 : chroma / (255 - Math.abs(2 * lightness - 255))
  const nextLightness = 255 - (255 - lightness) * fraction
  const nextChroma = (255 - Math.abs(2 * nextLightness - 255)) * saturation * fraction
  const scale = chroma === 0 ? 0 : nextChroma / chroma
  return '#' + channels.map(channel => Math.min(255, Math.max(0,
    Math.round(nextLightness + scale * (channel - lightness)))).toString(16).padStart(2, '0')).join('')
}

// Store the mode with its concrete metadata label column in the existing
// session color selection. All class-based filters still receive the plain
// column name, not the virtual mode identifier.
const LABEL_AGREEMENT_PREFIX = '@imste/label-agreement:'
export function labelAgreementMode(column: string): string {
  return column ? LABEL_AGREEMENT_PREFIX + column : ''
}
export function labelAgreementColumn(mode: string): string {
  return mode.startsWith(LABEL_AGREEMENT_PREFIX) ? mode.slice(LABEL_AGREEMENT_PREFIX.length) : ''
}
export function resolveLabelAgreementColumn(mode: string, columns: string[], target: string, conventional: string): string {
  return [labelAgreementColumn(mode), mode, target, conventional].find(column => column && columns.includes(column)) ?? ''
}
export function agreementHover(fraction: number | null | undefined): string {
  return typeof fraction === 'number' && Number.isFinite(fraction)
    ? `${Math.round(100 * Math.min(1, Math.max(0, fraction)))}%` : 'Unavailable'
}

// Agreement has only a handful of distinct fractions for a fixed k. Reuse
// each shade within its class rather than converting RGB for every point.
export function labelAgreementColors(base: string, rows: readonly (number | undefined)[], values: readonly number[]): string[] {
  const shades = new Map<number, string>()
  return rows.map(row => {
    const score = row === undefined ? undefined : values[row]
    if (typeof score !== 'number' || !Number.isFinite(score)) return base
    const cached = shades.get(score)
    if (cached !== undefined) return cached
    const color = labelAgreementColor(base, score)
    shades.set(score, color)
    return color
  })
}
