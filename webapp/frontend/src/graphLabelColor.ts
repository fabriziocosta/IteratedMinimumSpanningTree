// Hash the label itself so a node keeps its color across neighborhoods and selections.
export function graphLabelColor(label?: string): string {
  const key = label?.trim()
  if (!key) return '#8895a7'
  let hash = 2166136261
  for (let index = 0; index < key.length; index += 1) {
    hash = Math.imul(hash ^ key.charCodeAt(index), 16777619)
  }
  // Mix the bits so small differences in a shared label prefix or suffix spread out.
  hash ^= hash >>> 16
  hash = Math.imul(hash, 0x85ebca6b)
  hash ^= hash >>> 13
  const hue = (hash >>> 0) % 360
  const lightness = 39 + ((hash >>> 10) % 5) * 4
  return `hsl(${hue}, 65%, ${lightness}%)`
}
