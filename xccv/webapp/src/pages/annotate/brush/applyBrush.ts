/**
 * Brush tool application (B): rasterize the stroke on a scratch mask canvas,
 * union it into the intersecting polygon/rectangle/mask shape (or start a new
 * polygon), and support right-drag erase as shape-minus-stroke. Contour
 * extraction runs in a Web Worker (inline bundle) with a main-thread fallback.
 * Shape updates are pushed as a single undo step; async results are discarded
 * when the open image or shape version changed meanwhile.
 */
import type { AnnotShape } from '../../../bridge/contracts'
import { boundsOf, pointInPolygon } from '../canvas/hitTest'
import { openLabelDialog } from '../dialog/labelDialogHost'
import { useAnnotateStore } from '../store'
import { maskFromImageData, traceMaskPolygons } from './contour'
import BrushWorker from './brush.worker?worker&inline'

export interface BrushStroke {
  points: number[][]
  width: number
  erasing: boolean
  clientX: number
  clientY: number
}

type Box = [number, number, number, number]

let worker: Worker | null = null
let workerBroken = false
let workerSeq = 0
const waiters = new Map<number, (polys: number[][][] | null) => void>()

function failWaiters(): void {
  for (const [, resolve] of waiters) resolve(null)
  waiters.clear()
}

function getWorker(): Worker | null {
  if (workerBroken) return null
  if (worker) return worker
  try {
    const w = new BrushWorker()
    w.onmessage = (ev: MessageEvent<{ id: number; polygons: number[][][] }>) => {
      const done = waiters.get(ev.data.id)
      if (!done) return
      waiters.delete(ev.data.id)
      done(ev.data.polygons)
    }
    w.onerror = () => {
      workerBroken = true
      failWaiters()
    }
    worker = w
    return w
  } catch {
    workerBroken = true
    return null
  }
}

function computePolygons(
  data: Uint8Array, width: number, height: number, ox: number, oy: number,
): Promise<number[][][]> {
  const w = getWorker()
  if (!w) {
    return Promise.resolve(traceMaskPolygons({ width, height, ox, oy, data }))
  }
  return new Promise((resolve) => {
    const id = ++workerSeq
    waiters.set(id, (polys) => {
      if (polys) resolve(polys)
      else resolve(traceMaskPolygons({ width, height, ox, oy, data }))
    })
    try {
      const copy = data.slice()
      w.postMessage({ id, width, height, ox, oy, mask: copy.buffer }, [copy.buffer])
    } catch {
      waiters.delete(id)
      workerBroken = true
      resolve(traceMaskPolygons({ width, height, ox, oy, data }))
    }
  })
}

function round2(v: number): number {
  return Math.round(v * 100) / 100
}

function makePolygon(label: string, points: number[][]): AnnotShape {
  return {
    label,
    shape_type: 'polygon',
    points: points.map((p) => [round2(p[0]), round2(p[1])]),
    group_id: null,
    flags: {},
    description: null,
  }
}

function isMergeable(shape: AnnotShape): boolean {
  const pts = shape.points ?? []
  if (shape.shape_type === 'polygon') return pts.length >= 3
  if (shape.shape_type === 'rectangle' || shape.shape_type === 'mask') return pts.length >= 2
  return false
}

function distToSeg(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax
  const dy = by - ay
  const len2 = dx * dx + dy * dy
  let t = len2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0
  t = Math.max(0, Math.min(1, t))
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy))
}

function shapeContains(shape: AnnotShape, x: number, y: number, pad: number): boolean {
  const pts = shape.points ?? []
  const type = shape.shape_type
  if (type === 'rectangle' && pts.length >= 2) {
    const [x1, y1, x2, y2] = boundsOf(shape)
    return x >= x1 - pad && x <= x2 + pad && y >= y1 - pad && y <= y2 + pad
  }
  if ((type === 'polygon' || type === 'mask') && pts.length >= 3) {
    if (pointInPolygon(pts, x, y)) return true
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i]
      const b = pts[(i + 1) % pts.length]
      if (distToSeg(x, y, a[0], a[1], b[0], b[1]) <= pad) return true
    }
    return false
  }
  if (type === 'mask' && pts.length >= 2) {
    const [x1, y1, x2, y2] = boundsOf(shape)
    return x >= x1 - pad && x <= x2 + pad && y >= y1 - pad && y <= y2 + pad
  }
  return false
}

function sampleStroke(points: number[][], step: number): number[][] {
  if (points.length <= 1) return points.slice()
  const out: number[][] = []
  const inc = Math.max(1.5, step)
  for (let i = 0; i < points.length; i++) {
    const a = points[i]
    out.push(a)
    if (i + 1 >= points.length) break
    const b = points[i + 1]
    const d = Math.hypot(b[0] - a[0], b[1] - a[1])
    const n = Math.floor(d / inc)
    for (let k = 1; k < n; k++) {
      const t = k / n
      out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])
    }
  }
  return out
}

function shapeHitsStroke(shape: AnnotShape, points: number[][], width: number): boolean {
  const pad = width / 2
  for (const p of sampleStroke(points, Math.max(2, width / 3))) {
    if (shapeContains(shape, p[0], p[1], pad)) return true
  }
  return false
}

let maskCanvas: HTMLCanvasElement | null = null
let maskCtx: CanvasRenderingContext2D | null = null
let maskSize = { w: 0, h: 0 }

function resetMaskCanvas(w: number, h: number): CanvasRenderingContext2D | null {
  if (!maskCanvas || maskSize.w !== w || maskSize.h !== h) {
    maskCanvas = document.createElement('canvas')
    maskCanvas.width = w
    maskCanvas.height = h
    maskCtx = maskCanvas.getContext('2d')
    maskSize = { w, h }
  }
  const ctx = maskCtx
  if (!ctx) return null
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  ctx.globalCompositeOperation = 'source-over'
  ctx.globalAlpha = 1
  ctx.clearRect(0, 0, w, h)
  return ctx
}

function drawStrokeMask(
  ctx: CanvasRenderingContext2D, points: number[][], width: number, color: string,
): void {
  ctx.fillStyle = color
  ctx.strokeStyle = color
  ctx.lineWidth = width
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  if (points.length === 1) {
    ctx.beginPath()
    ctx.arc(points[0][0], points[0][1], width / 2, 0, Math.PI * 2)
    ctx.fill()
    return
  }
  ctx.beginPath()
  ctx.moveTo(points[0][0], points[0][1])
  for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1])
  ctx.stroke()
}

function drawShapeMask(ctx: CanvasRenderingContext2D, shape: AnnotShape): void {
  const pts = shape.points ?? []
  ctx.save()
  ctx.fillStyle = '#ffffff'
  if (shape.shape_type === 'rectangle' && pts.length >= 2) {
    const [x1, y1, x2, y2] = boundsOf(shape)
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1)
  } else if (pts.length >= 3) {
    ctx.beginPath()
    ctx.moveTo(pts[0][0], pts[0][1])
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1])
    ctx.closePath()
    ctx.fill('evenodd')
  } else if (pts.length >= 2) {
    const [x1, y1, x2, y2] = boundsOf(shape)
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1)
  }
  ctx.restore()
}

function strokeBox(points: number[][], width: number): Box {
  let x1 = Infinity
  let y1 = Infinity
  let x2 = -Infinity
  let y2 = -Infinity
  const r = width / 2 + 1
  for (const p of points) {
    x1 = Math.min(x1, p[0] - r)
    y1 = Math.min(y1, p[1] - r)
    x2 = Math.max(x2, p[0] + r)
    y2 = Math.max(y2, p[1] + r)
  }
  return [x1, y1, x2, y2]
}

function unionBox(a: Box, b: Box): Box {
  return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])]
}

function clipBox(box: Box, w: number, h: number): Box {
  return [
    Math.max(0, Math.floor(box[0])),
    Math.max(0, Math.floor(box[1])),
    Math.min(w, Math.ceil(box[2])),
    Math.min(h, Math.ceil(box[3])),
  ]
}

async function extractPolygons(
  ctx: CanvasRenderingContext2D, box: Box, w: number, h: number, threshold = 32,
): Promise<number[][][]> {
  const [x0, y0, x1, y1] = clipBox(box, w, h)
  const bw = x1 - x0
  const bh = y1 - y0
  if (bw <= 0 || bh <= 0) return []
  const img = ctx.getImageData(x0, y0, bw, bh)
  const data = maskFromImageData(img.data, bw, bh, threshold)
  return computePolygons(data, bw, bh, x0, y0)
}

function clampPoints(points: number[][], w: number, h: number): number[][] {
  return points.map((p) => [
    Math.min(Math.max(p[0], 0), w - 1),
    Math.min(Math.max(p[1], 0), h - 1),
  ])
}

async function applyStroke(stroke: BrushStroke, points: number[][], width: number) {
  const st = useAnnotateStore.getState()
  const image = st.image
  if (!image || !points.length) return
  const pathAt = st.currentPath
  const versionAt = st.shapesVersion
  const hidden = new Set(st.hidden)

  if (stroke.erasing) {
    const targets: number[] = []
    for (let i = 0; i < st.shapes.length; i++) {
      if (hidden.has(i)) continue
      const shape = st.shapes[i]
      if (!isMergeable(shape)) continue
      if (shapeHitsStroke(shape, points, width)) targets.push(i)
    }
    if (!targets.length) return
    const replacements = new Map<number, AnnotShape[]>()
    for (const idx of targets) {
      const shape = st.shapes[idx]
      const ctx = resetMaskCanvas(image.width, image.height)
      if (!ctx) return
      drawShapeMask(ctx, shape)
      ctx.save()
      ctx.globalCompositeOperation = 'destination-out'
      drawStrokeMask(ctx, points, width, '#000000')
      ctx.restore()
      const base = boundsOf(shape)
      // Erase extraction ignores faint anti-aliased remnants along the stroke
      // edge so wiping a stroke fully removes its shape instead of leaving slivers.
      const polys = await extractPolygons(ctx, base, image.width, image.height, 160)
      const now = useAnnotateStore.getState()
      if (now.currentPath !== pathAt || now.shapesVersion !== versionAt) return
      replacements.set(idx, polys.map((p) => makePolygon(shape.label, p)))
    }
    const now = useAnnotateStore.getState()
    if (now.currentPath !== pathAt || now.shapesVersion !== versionAt) return
    now.pushHistory()
    const next: AnnotShape[] = []
    const remap: number[] = []
    for (let i = 0; i < now.shapes.length; i++) {
      const repl = replacements.get(i)
      if (!repl) {
        remap[i] = next.length
        next.push(now.shapes[i])
      } else if (repl.length) {
        remap[i] = next.length
        next.push(...repl)
      } else {
        remap[i] = -1
      }
    }
    const remapList = (arr: number[]) => arr
      .map((i) => remap[i])
      .filter((v): v is number => v !== undefined && v >= 0)
    now.commitShapes(next)
    useAnnotateStore.setState({
      hidden: remapList(useAnnotateStore.getState().hidden),
      selected: remapList(useAnnotateStore.getState().selected),
    })
    return
  }

  let target = -1
  for (let i = st.shapes.length - 1; i >= 0; i--) {
    if (hidden.has(i)) continue
    const shape = st.shapes[i]
    if (!isMergeable(shape)) continue
    if (shapeHitsStroke(shape, points, width)) {
      target = i
      break
    }
  }
  const ctx = resetMaskCanvas(image.width, image.height)
  if (!ctx) return
  let box: Box
  if (target >= 0) {
    drawShapeMask(ctx, st.shapes[target])
    drawStrokeMask(ctx, points, width, '#ffffff')
    box = unionBox(boundsOf(st.shapes[target]), strokeBox(points, width))
  } else {
    drawStrokeMask(ctx, points, width, '#ffffff')
    box = strokeBox(points, width)
  }
  const polys = await extractPolygons(ctx, box, image.width, image.height)
  if (!polys.length) return
  const now = useAnnotateStore.getState()
  if (now.currentPath !== pathAt || now.shapesVersion !== versionAt) return

  if (target >= 0) {
    const shape = st.shapes[target]
    const main = makePolygon(shape.label, polys[0])
    const extras = polys.slice(1).map((p) => makePolygon(shape.label, p))
    now.pushHistory()
    const next = now.shapes.slice()
    next[target] = main
    next.push(...extras)
    now.commitShapes(next)
    useAnnotateStore.setState({ selected: [target] })
    return
  }

  let label = now.activeLabel
  const pendingShapes = label ? null : polys.map((p) => makePolygon('', p))
  if (!label) {
    useAnnotateStore.setState({ brushPending: pendingShapes })
    const res = await openLabelDialog({ x: stroke.clientX, y: stroke.clientY, mode: 'create' })
    if (useAnnotateStore.getState().brushPending === pendingShapes) {
      useAnnotateStore.setState({ brushPending: null })
    }
    label = res?.label?.trim() || ''
    if (!label) return
  }
  const after = useAnnotateStore.getState()
  if (after.currentPath !== pathAt || after.shapesVersion !== versionAt) return
  const list = polys.map((p) => makePolygon(label as string, p))
  if (!after.classes.includes(label)) void after.addClassQuiet(label)
  after.pushHistory()
  const start = after.shapes.length
  after.commitShapes([...after.shapes, ...list])
  useAnnotateStore.setState({ selected: list.map((_, i) => start + i) })
}

export async function applyBrushStroke(stroke: BrushStroke): Promise<void> {
  const st = useAnnotateStore.getState()
  const image = st.image
  if (!image || !stroke.points.length) return
  const width = Math.max(2, Math.min(256, stroke.width))
  const points = clampPoints(stroke.points, image.width, image.height)
  await applyStroke(stroke, points, width)
}
