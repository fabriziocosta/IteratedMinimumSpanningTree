/** Recompute nearest points within a legend selection on the complete current map. */
export function nearestVisiblePoints<T extends { id: string; x: number; y: number }>(
  points: readonly T[], selectedId: string, count: number, visible: (point: T) => boolean,
): { center: T; neighbors: (T & { distance: number })[]; legend_filtered: true } | null {
  const center = points.find(point => point.id === selectedId)
  if (!center) return null
  const neighbors = visible(center)
    ? points.filter(point => point.id !== selectedId && visible(point))
      .map(point => ({ ...point, distance: Math.hypot(point.x - center.x, point.y - center.y) }))
      .sort((a, b) => a.distance - b.distance).slice(0, count)
    : []
  return { center, neighbors, legend_filtered: true }
}
