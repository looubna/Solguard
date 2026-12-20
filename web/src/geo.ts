/** Convex hull of [lat, lng] points (monotone chain), as a closed GeoJSON ring of [lng, lat]. */
export function hull(pts: [number, number][]): [number, number][] {
  const p = [...pts].map(([la, lo]) => [lo, la] as [number, number]).sort((a, b) => a[0] - b[0] || a[1] - b[1])
  if (p.length < 3) return []
  const cross = (o: number[], a: number[], b: number[]) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const half = (list: [number, number][]) => {
    const h: [number, number][] = []
    for (const q of list) {
      while (h.length >= 2 && cross(h[h.length - 2], h[h.length - 1], q) <= 0) h.pop()
      h.push(q)
    }
    return h.slice(0, -1)
  }
  const ring = [...half(p), ...half([...p].reverse())]
  return [...ring, ring[0]]
}
