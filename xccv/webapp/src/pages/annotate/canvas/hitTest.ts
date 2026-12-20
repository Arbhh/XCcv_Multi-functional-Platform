/**
 * 画布命中测试（对齐原版 _vertex_at / _edge_at / _shape_at）：
 * 优先级 = 顶点 > 形状内部；epsilon 以屏幕像素传入，按当前缩放反算图像坐标。
 */

export interface HitShapeLike {
  label: string
  points: number[][]
  shape_type: string
}

export interface VertexHit {
  shape: number
  vertex: number
}

export interface EdgeHit {
  shape: number
  edge: number
}

const VERTEX_EPS_PX = 10
const EDGE_EPS_PX = 10
const SHAPE_EPS_PX = 6

export function boundsOf(shape: HitShapeLike): [number, number, number, number] {
  const pts = shape.points ?? []
  if (!pts.length) return [0, 0, 0, 0]
  if (shape.shape_type === 'circle' && pts.length >= 2) {
    const cx = pts[0][0]
    const cy = pts[0][1]
    const r = Math.hypot(pts[1][0] - cx, pts[1][1] - cy)
    return [cx - r, cy - r, cx + r, cy + r]
  }
  let x1 = Infinity
  let y1 = Infinity
  let x2 = -Infinity
  let y2 = -Infinity
  for (const p of pts) {
    if (!Array.isArray(p) || p.length < 2) continue
    x1 = Math.min(x1, p[0])
    y1 = Math.min(y1, p[1])
    x2 = Math.max(x2, p[0])
    y2 = Math.max(y2, p[1])
  }
  return [x1, y1, x2, y2]
}

export function pointInPolygon(pts: number[][], x: number, y: number): boolean {
  let inside = false
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const xi = pts[i][0]
    const yi = pts[i][1]
    const xj = pts[j][0]
    const yj = pts[j][1]
    const intersect = ((yi > y) !== (yj > y))
      && (x < ((xj - xi) * (y - yi)) / (yj - yi || 1e-9) + xi)
    if (intersect) inside = !inside
  }
  return inside
}

function distToSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax
  const dy = by - ay
  const len2 = dx * dx + dy * dy
  let t = len2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0
  t = Math.max(0, Math.min(1, t))
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy))
}

/** 形状是否支持边插点（对齐原版 canAddPoint：polygon / linestrip） */
export function canAddPointOn(shape: HitShapeLike): boolean {
  return shape.shape_type === 'polygon' || shape.shape_type === 'linestrip'
}

/** 形状顶点可删除的最少点数（对齐原版 removePoint 保护：polygon≥3、linestrip≥2、矩形/圆保 2） */
export function minPointsOf(shape: HitShapeLike): number {
  if (shape.shape_type === 'polygon' || shape.shape_type === 'mask') return 3
  if (shape.shape_type === 'rectangle' || shape.shape_type === 'circle'
    || shape.shape_type === 'line' || shape.shape_type === 'linestrip') return 2
  return 1
}

export function hitVertex(
  shapes: HitShapeLike[], x: number, y: number, scale: number,
  epsPx = VERTEX_EPS_PX, visible: (i: number) => boolean = () => true,
): VertexHit | null {
  const eps = epsPx / Math.max(scale, 1e-6)
  for (let i = shapes.length - 1; i >= 0; i--) {
    if (!visible(i)) continue
    const pts = shapes[i].points ?? []
    for (let j = pts.length - 1; j >= 0; j--) {
      const p = pts[j]
      if (p && Math.hypot(p[0] - x, p[1] - y) <= eps) return { shape: i, vertex: j }
    }
  }
  return null
}

export function hitEdge(
  shapes: HitShapeLike[], x: number, y: number, scale: number,
  epsPx = EDGE_EPS_PX, visible: (i: number) => boolean = () => true,
): EdgeHit | null {
  const eps = epsPx / Math.max(scale, 1e-6)
  for (let i = shapes.length - 1; i >= 0; i--) {
    if (!visible(i)) continue
    const s = shapes[i]
    const pts = s.points ?? []
    if (!canAddPointOn(s) || pts.length < 2) continue
    for (let j = 0; j < pts.length; j++) {
      const a = pts[j]
      const b = pts[(j + 1) % pts.length]
      if (distToSegment(x, y, a[0], a[1], b[0], b[1]) <= eps) return { shape: i, edge: j }
    }
  }
  return null
}

export function hitShape(
  shapes: HitShapeLike[], x: number, y: number, scale: number,
  epsPx = SHAPE_EPS_PX, visible: (i: number) => boolean = () => true,
): number {
  const pad = epsPx / Math.max(scale, 1e-6)
  for (let i = shapes.length - 1; i >= 0; i--) {
    if (!visible(i)) continue
    const s = shapes[i]
    const pts = s.points ?? []
    if (!pts.length) continue
    if (s.shape_type === 'point') {
      if (Math.hypot(pts[0][0] - x, pts[0][1] - y) <= pad + 3 / Math.max(scale, 1e-6)) return i
      continue
    }
    if (s.shape_type === 'circle' && pts.length >= 2) {
      const cx = pts[0][0]
      const cy = pts[0][1]
      const r = Math.hypot(pts[1][0] - cx, pts[1][1] - cy)
      const d = Math.hypot(x - cx, y - cy)
      if (d <= r + pad) return i
      continue
    }
    if ((s.shape_type === 'line' || s.shape_type === 'linestrip')) {
      for (let j = 0; j < pts.length - 1; j++) {
        const a = pts[j]
        const b = pts[j + 1]
        if (distToSegment(x, y, a[0], a[1], b[0], b[1]) <= pad) return i
      }
      continue
    }
    if (s.shape_type === 'polygon') {
      // Align with labelme Shape.containsPoint: a polygon is selected/dragged only
      // when the point lies inside its actual area. Falling through to the bbox
      // check below would treat concave notches and bbox corners as hits.
      if (pts.length >= 3 && pointInPolygon(pts, x, y)) return i
      continue
    }
    if (s.shape_type === 'mask' && pts.length >= 3 && pointInPolygon(pts, x, y)) return i
    const [x1, y1, x2, y2] = boundsOf(s)
    if (x >= x1 - pad && x <= x2 + pad && y >= y1 - pad && y <= y2 + pad) return i
  }
  return -1
}
