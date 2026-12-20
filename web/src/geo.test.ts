import { describe, expect, it } from 'vitest'
import { hull } from './geo'

describe('hull', () => {
  it('outlines the photo positions and leaves inner ones out', () => {
    const pts: [number, number][] = [[0, 0], [0, 2], [2, 2], [2, 0], [1, 1], [0.5, 1.5]]
    const ring = hull(pts)
    expect(ring[0]).toEqual(ring[ring.length - 1])
    expect(ring.slice(0, -1).sort()).toEqual([[0, 0], [0, 2], [2, 0], [2, 2]])  // [lng, lat]
  })
  it('needs three positions', () => expect(hull([[0, 0], [1, 1]])).toEqual([]))
})
