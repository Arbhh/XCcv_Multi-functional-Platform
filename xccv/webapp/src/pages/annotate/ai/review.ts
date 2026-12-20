/**
 * Missed-label review math (pure functions, no store/React imports).
 * A prediction counts as "covered" when its bounding box overlaps any existing
 * annotation box with IoU > the cover threshold (Qt-review parity: 0.1);
 * uncovered predictions are surfaced as suspected missed labels.
 */
import type { AnnotShape } from '../../../bridge/contracts'

export type Bounds = [number, number, number, number]

export interface ReviewSuspect {
  /** The predicted shape as-is (rectangle keeps 2 corners, polygon keeps all vertices) */
  shape: AnnotShape
  bounds: Bounds
  score: number
}

/** Cover threshold: max IoU against existing annotations above this = already labeled */
export const REVIEW_COVER_IOU = 0.1

/** NMS IoU used by the review inference pass (Qt-review parity: 0.45) */
export const REVIEW_NMS_IOU = 0.45

export function shapeBounds(shape: AnnotShape): Bounds | null {
  const pts = shape.points ?? []
  if (!pts.length) return null
  let x1 = Infinity
  let y1 = Infinity
  let x2 = -Infinity
  let y2 = -Infinity
  for (const p of pts) {
    if (!Array.isArray(p) || p.length < 2) return null
    const x = Number(p[0])
    const y = Number(p[1])
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null
    if (x < x1) x1 = x
    if (y < y1) y1 = y
    if (x > x2) x2 = x
    if (y > y2) y2 = y
  }
  if (x2 <= x1 || y2 <= y1) return null
  return [x1, y1, x2, y2]
}

export function rectIoU(a: Bounds, b: Bounds): number {
  const ix1 = Math.max(a[0], b[0])
  const iy1 = Math.max(a[1], b[1])
  const ix2 = Math.min(a[2], b[2])
  const iy2 = Math.min(a[3], b[3])
  const iw = ix2 - ix1
  const ih = iy2 - iy1
  if (iw <= 0 || ih <= 0) return 0
  const inter = iw * ih
  const areaA = (a[2] - a[0]) * (a[3] - a[1])
  const areaB = (b[2] - b[0]) * (b[3] - b[1])
  const union = areaA + areaB - inter
  return union > 0 ? inter / union : 0
}

/**
 * Predictions whose box never overlaps any existing annotation above the cover
 * threshold. Existing shapes without a computable box (e.g. empty) are ignored.
 */
export function findMissedShapes(
  preds: AnnotShape[],
  existing: AnnotShape[],
  coverIou: number = REVIEW_COVER_IOU,
): ReviewSuspect[] {
  const gtBoxes: Bounds[] = []
  for (const shape of existing) {
    const b = shapeBounds(shape)
    if (b) gtBoxes.push(b)
  }
  const suspects: ReviewSuspect[] = []
  for (const shape of preds) {
    const b = shapeBounds(shape)
    if (!b) continue
    let maxIou = 0
    for (const gt of gtBoxes) {
      const iou = rectIoU(b, gt)
      if (iou > maxIou) maxIou = iou
    }
    if (maxIou > coverIou) continue
    suspects.push({
      shape,
      bounds: b,
      score: Number.isFinite(Number(shape.score)) ? Number(shape.score) : 0,
    })
  }
  return suspects
}
