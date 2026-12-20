/**
 * Brush mask contour extraction: trace outer boundaries of a binary mask on
 * the pixel grid (interior kept on the right, clockwise in screen space),
 * discard holes / tiny fragments by returning positive-area outer loops only,
 * then simplify adaptively (RDP) with an optional vertex cap.
 * Pure functions shared by the brush Web Worker and the main-thread fallback.
 */

export interface MaskRect {
  width: number
  height: number
  ox: number
  oy: number
  data: Uint8Array
}

function rdp(points: number[][], eps: number): number[][] {
  if (points.length <= 2) return points.slice()
  const keep = new Uint8Array(points.length)
  keep[0] = 1
  keep[points.length - 1] = 1
  const stack: [number, number][] = [[0, points.length - 1]]
  while (stack.length) {
    const [a, b] = stack.pop() as [number, number]
    if (b <= a + 1) continue
    const ax = points[a][0]
    const ay = points[a][1]
    const bx = points[b][0]
    const by = points[b][1]
    const dx = bx - ax
    const dy = by - ay
    const len2 = dx * dx + dy * dy
    let maxD = -1
    let idx = -1
    for (let i = a + 1; i < b; i++) {
      const px = points[i][0]
      const py = points[i][1]
      let t = len2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0
      t = Math.max(0, Math.min(1, t))
      const d = Math.hypot(px - (ax + t * dx), py - (ay + t * dy))
      if (d > maxD) {
        maxD = d
        idx = i
      }
    }
    if (maxD > eps && idx > 0) {
      keep[idx] = 1
      stack.push([a, idx], [idx, b])
    }
  }
  const out: number[][] = []
  for (let i = 0; i < points.length; i++) if (keep[i]) out.push(points[i])
  return out
}

function simplifyClosed(points: number[][], eps: number, maxPoints: number): number[][] {
  const dedup: number[][] = []
  for (const p of points) {
    const last = dedup[dedup.length - 1]
    if (!last || last[0] !== p[0] || last[1] !== p[1]) dedup.push(p)
  }
  if (dedup.length > 2) {
    const f = dedup[0]
    const l = dedup[dedup.length - 1]
    if (f[0] === l[0] && f[1] === l[1]) dedup.pop()
  }
  const clean: number[][] = []
  for (let i = 0; i < dedup.length; i++) {
    const a = dedup[(i - 1 + dedup.length) % dedup.length]
    const b = dedup[i]
    const c = dedup[(i + 1) % dedup.length]
    if ((a[0] - b[0]) * (c[1] - b[1]) - (a[1] - b[1]) * (c[0] - b[0]) !== 0) clean.push(b)
  }
  if (clean.length <= 3) return clean
  const smooth = (pts: number[][], e: number): number[][] => {
    const n = pts.length
    const half = Math.floor(n / 2)
    const first = rdp(pts.slice(0, half + 1), e)
    const second = rdp([...pts.slice(half), pts[0]], e)
    const merged = first.slice(0, -1).concat(second.slice(0, -1))
    return merged.length >= 3 ? merged : pts
  }
  let curEps = Math.max(1.5, eps)
  let out = smooth(clean, curEps)
  for (let round = 0; round < 6 && out.length > maxPoints; round++) {
    curEps *= 1.6
    out = smooth(out, curEps)
  }
  return out
}

function traceRawLoops(mask: MaskRect): number[][][] {
  const { width: w, height: h, data } = mask
  const vw = w + 1
  const adj = new Map<number, number[]>()
  const addEdge = (x1: number, y1: number, x2: number, y2: number) => {
    const a = y1 * vw + x1
    const b = y2 * vw + x2
    let list = adj.get(a)
    if (!list) {
      list = []
      adj.set(a, list)
    }
    list.push(b)
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x
      if (!data[i]) continue
      if (y === 0 || !data[i - w]) addEdge(x, y, x + 1, y)
      if (x === w - 1 || !data[i + 1]) addEdge(x + 1, y, x + 1, y + 1)
      if (y === h - 1 || !data[i + w]) addEdge(x + 1, y + 1, x, y + 1)
      if (x === 0 || !data[i - 1]) addEdge(x, y + 1, x, y)
    }
  }
  const used = new Map<number, Uint8Array>()
  for (const [v, outs] of adj) used.set(v, new Uint8Array(outs.length))
  const dirOf = (v1: number, v2: number): number => {
    const x1 = v1 % vw
    const y1 = Math.floor(v1 / vw)
    const x2 = v2 % vw
    const y2 = Math.floor(v2 / vw)
    if (x1 === x2) return y2 > y1 ? 1 : 3
    return x2 > x1 ? 0 : 2
  }
  const loops: number[][] = []
  for (const [start, outs] of adj) {
    const marks = used.get(start)!
    for (let oi = 0; oi < outs.length; oi++) {
      if (marks[oi]) continue
      const verts: number[] = [start]
      let curV = start
      let edgeIdx = oi
      let guard = 0
      const limit = Math.max(16, w * h * 4)
      while (guard++ < limit) {
        const curOuts = adj.get(curV)
        const curMarks = used.get(curV)
        if (!curOuts || !curMarks || curMarks[edgeIdx]) break
        curMarks[edgeIdx] = 1
        const nextV = curOuts[edgeIdx]
        if (nextV === start) break
        verts.push(nextV)
        const nextOuts = adj.get(nextV)
        const nextMarks = used.get(nextV)
        if (!nextOuts || !nextMarks) break
        const dir = dirOf(curV, nextV)
        const pref = [(dir + 1) % 4, dir, (dir + 3) % 4, (dir + 2) % 4]
        let chosen = -1
        for (const pd of pref) {
          for (let k = 0; k < nextOuts.length; k++) {
            if (nextMarks[k]) continue
            if (dirOf(nextV, nextOuts[k]) === pd) {
              chosen = k
              break
            }
          }
          if (chosen >= 0) break
        }
        if (chosen < 0) break
        curV = nextV
        edgeIdx = chosen
      }
      if (verts.length >= 4) loops.push(verts)
    }
  }
  return loops.map((verts) => verts.map((vid) => [vid % vw, Math.floor(vid / vw)]))
}

/** Trace mask -> simplified closed polygons (largest area first). */
export function traceMaskPolygons(
  mask: MaskRect, minArea = 4, epsRatio = 0.004, maxPoints = 400,
): number[][][] {
  const rawLoops = traceRawLoops(mask)
  const items: { area: number; poly: number[][] }[] = []
  for (const pts of rawLoops) {
    if (pts.length < 4) continue
    let area2 = 0
    let perimeter = 0
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i]
      const b = pts[(i + 1) % pts.length]
      area2 += a[0] * b[1] - b[0] * a[1]
      perimeter += Math.hypot(b[0] - a[0], b[1] - a[1])
    }
    const area = area2 / 2
    if (area < minArea) continue
    const eps = Math.max(1.5, epsRatio * perimeter)
    const simplified = simplifyClosed(pts, eps, maxPoints)
    let outPts: number[][]
    if (simplified.length >= 3) {
      outPts = simplified.map((p) => [mask.ox + p[0], mask.oy + p[1]])
    } else {
      // Thin/degenerate outlines fall back to the bounding rectangle.
      let minX = Infinity
      let minY = Infinity
      let maxX = -Infinity
      let maxY = -Infinity
      for (const p of pts) {
        minX = Math.min(minX, p[0])
        minY = Math.min(minY, p[1])
        maxX = Math.max(maxX, p[0])
        maxY = Math.max(maxY, p[1])
      }
      outPts = [
        [mask.ox + minX, mask.oy + minY],
        [mask.ox + maxX, mask.oy + minY],
        [mask.ox + maxX, mask.oy + maxY],
        [mask.ox + minX, mask.oy + maxY],
      ]
    }
    items.push({ area, poly: outPts })
  }
  items.sort((a, b) => b.area - a.area)
  return items.map((it) => it.poly)
}

export function maskFromImageData(
  data: Uint8ClampedArray, width: number, height: number, threshold = 32,
): Uint8Array {
  const out = new Uint8Array(width * height)
  for (let i = 0, j = 3; i < out.length; i++, j += 4) {
    out[i] = data[j] > threshold ? 1 : 0
  }
  return out
}
