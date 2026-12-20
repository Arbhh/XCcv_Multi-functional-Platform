/**
 * Brush contour worker entry: receives a cropped binary mask buffer and
 * returns simplified polygons (coordinates already offset to image space).
 * Bundled inline with Vite so the desktop file:// shell can load it.
 */
import { traceMaskPolygons } from './contour'

interface BrushRequest {
  id: number
  width: number
  height: number
  ox: number
  oy: number
  mask: ArrayBuffer
  minArea?: number
  epsRatio?: number
}

const ctx = self as unknown as {
  onmessage: ((ev: MessageEvent<BrushRequest>) => void) | null
  postMessage: (msg: unknown) => void
}

ctx.onmessage = (ev: MessageEvent<BrushRequest>) => {
  const req = ev.data
  const data = new Uint8Array(req.mask)
  const polygons = traceMaskPolygons(
    { width: req.width, height: req.height, ox: req.ox, oy: req.oy, data },
    req.minArea ?? 4, req.epsRatio ?? 0.004,
  )
  ctx.postMessage({ id: req.id, polygons })
}
