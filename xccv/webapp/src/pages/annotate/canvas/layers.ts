/**
 * 渲染管线（对齐原版两级缓存 + 参考 rAF 合并）：
 * - 图像层：载入时一次性采样像素（RGB 读取 O(1)），每帧只绘制视口内源图子区域；
 *   软件 Canvas2D 平滑缩放极慢，图像/缓存贴图统一用最近邻；
 * - 叠加层缓存：内容变化才重建；视口变化且交互中复用位图变换贴图，空闲后重建；
 *   形状按屏幕包围盒做视口裁剪，屏幕外不绘制；
 * - 实时层：hover 形状位图缓存、拖动平移精灵缓存、草稿预览（多边形低倍率蒙版预览
 *   + 已点击折线缓存 + 光标尾段）、hover 边插点指示；
 * - 多边形草稿：第二个点后即显示半透明蒙版预览（偶数填充规则对齐原版），
 *   左键逐点折线缓存追加、尾段逐帧单段描边；标签文字在最上层绘制，固定设备像素字号；
 * - 所有重绘经 scheduleRender 做 rAF 合并。
 */

import type { AnnotShape } from '../../../bridge/contracts'
import type { AiOverlay } from '../ai/aiAssist'
import type { ReviewSuspect } from '../ai/review'
import { POLYGON_CLOSE_PX, type Draft } from './drawing'
import { boundsOf, canAddPointOn, pointInPolygon } from './hitTest'
import { labelColor } from '../lib/color'
import type { Viewport } from './viewport'

export interface BrushOverlay {
  points: number[][]
  width: number
  erasing: boolean
  cursor: { x: number; y: number } | null
}

export interface RendererMeta {
  shapes: AnnotShape[]
  selected: number[]
  hidden: number[]
  hoverShape: number
  hoverVertex: { shape: number; vertex: number } | null
  hoverEdge: { shape: number; edge: number } | null
  draft: Draft | null
  live: Record<number, AnnotShape>
  classes: string[]
  shapesVersion: number
  opts: { showLabels: boolean; showFill: boolean }
  ai: AiOverlay | null
  brush: BrushOverlay | null
  brushPending: AnnotShape[] | null
  /** AI 复核疑似漏标候选（琥珀虚线外接框 + 分数标签） */
  reviewPending: ReviewSuspect[] | null
}

const SELECT_STROKE = '#ffffff'
const HOVER_VERTEX_FILL = '#ffffff'
const VERTEX_RADIUS = 4
const HOVER_VERTEX_RADIUS = 6
const SHAPE_MARGIN_PX = 24
const OVERLAY_PAD_PX = 320
const FONT = 'bold 15px "Microsoft YaHei", "Segoe UI", system-ui, sans-serif'
const MAX_SAMPLE_PIXELS = 40_000_000
const HIGH_QUALITY_DELAY_MS = 200
const DRAFT_MASK_FILL = 'rgba(210, 210, 210, 0.33)'
const AI_PENDING_STROKE = '#5ec6dd'
const AI_PENDING_FILL = 'rgba(94, 198, 221, 0.22)'
const AI_POSITIVE = '#1fa971'
const AI_NEGATIVE = '#e05252'
const AI_HOVER_FILL = 'rgba(255, 255, 255, 0.55)'
const BRUSH_STROKE = 'rgba(94, 198, 221, 0.50)'
const BRUSH_ERASE = 'rgba(224, 82, 82, 0.45)'
const REVIEW_STROKE = 'rgba(230, 162, 60, 0.95)'
const REVIEW_FILL = 'rgba(230, 162, 60, 0.14)'

const EMPTY_META: RendererMeta = {
  shapes: [], selected: [], hidden: [], hoverShape: -1, hoverVertex: null,
  hoverEdge: null, draft: null, live: {}, classes: [],
  shapesVersion: 0, opts: { showLabels: true, showFill: true },
  ai: null, brush: null, brushPending: null, reviewPending: null,
}

function makeCanvas(w: number, h: number): HTMLCanvasElement {
  const c = document.createElement('canvas')
  c.width = Math.max(1, w)
  c.height = Math.max(1, h)
  return c
}

interface LiveSprite {
  baseShape: AnnotShape
  view: Viewport
  selected: boolean
  left: number
  top: number
  width: number
  height: number
  canvas: HTMLCanvasElement
}

export class AnnotRenderer {
  private canvas: HTMLCanvasElement
  private ctx: CanvasRenderingContext2D | null
  private source: CanvasImageSource | null = null
  private pixels: { data: Uint8ClampedArray; w: number; h: number } | null = null
  private overlay: HTMLCanvasElement | null = null
  private overlayCtx: CanvasRenderingContext2D | null = null
  private overlayKey = ''
  private overlayView: Viewport | null = null
  private hoverCanvas: HTMLCanvasElement | null = null
  private hoverCtx: CanvasRenderingContext2D | null = null
  private hoverKey = ''
  private maskCanvas: HTMLCanvasElement | null = null
  private maskCtx: CanvasRenderingContext2D | null = null
  private draftLineCanvas: HTMLCanvasElement | null = null
  private draftLineCtx: CanvasRenderingContext2D | null = null
  private draftLineKey = ''
  private draftLinePts: number[][] | null = null
  private brushCanvas: HTMLCanvasElement | null = null
  private brushCtx: CanvasRenderingContext2D | null = null
  private brushKey = ''
  private brushDrawn = 0
  private liveSprites = new Map<number, LiveSprite>()
  private liveDirect = new Set<number>()
  private imgW = 0
  private imgH = 0
  view: Viewport = { scale: 1, x: 0, y: 0 }
  private size = { w: 0, h: 0, dpr: 1 }
  private meta: RendererMeta = EMPTY_META
  private raf = 0
  private interactUntil = 0
  private qualityTimer: number | null = null

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas
    this.ctx = canvas.getContext('2d')
  }

  /** 载入图像：保存可直接绘制的位图并一次性采样像素（RGB 状态栏 O(1) 读取） */
  setImage(img: HTMLImageElement | ImageBitmap | null): void {
    const old = this.source
    if (old && old !== img && typeof ImageBitmap !== 'undefined' && old instanceof ImageBitmap) {
      old.close()
    }
    if (!img) {
      this.source = null
      this.pixels = null
      this.imgW = 0
      this.imgH = 0
    } else {
      const iw = 'naturalWidth' in img ? img.naturalWidth : img.width
      const ih = 'naturalHeight' in img ? img.naturalHeight : img.height
      this.imgW = iw
      this.imgH = ih
      this.source = img
      this.pixels = null
      if (iw > 0 && ih > 0 && iw * ih <= MAX_SAMPLE_PIXELS) {
        const c = makeCanvas(iw, ih)
        const ctx = c.getContext('2d')
        if (ctx) {
          ctx.drawImage(img, 0, 0)
          try {
            this.pixels = { data: ctx.getImageData(0, 0, iw, ih).data, w: iw, h: ih }
          } catch {
            this.pixels = null
          }
        }
      }
    }
    this.overlayKey = ''
    this.overlayView = null
    this.hoverKey = ''
    this.draftLineKey = ''
    this.draftLinePts = null
    this.scheduleRender()
  }

  setView(v: Viewport): void {
    this.view = v
    this.scheduleRender()
  }

  setSize(w: number, h: number): void {
    const dpr = window.devicePixelRatio || 1
    this.size = { w, h, dpr }
    this.scheduleRender()
  }

  setMeta(meta: RendererMeta): void {
    this.meta = meta
    this.scheduleRender()
  }

  /** 交互中（平移/缩放/拖拽）：低质量平滑快速出帧，空闲后高质量重绘一次 */
  markInteraction(): void {
    this.interactUntil = performance.now() + HIGH_QUALITY_DELAY_MS
    if (this.qualityTimer !== null) {
      clearTimeout(this.qualityTimer)
      this.qualityTimer = null
    }
    this.qualityTimer = window.setTimeout(() => {
      this.qualityTimer = null
      this.scheduleRender()
    }, HIGH_QUALITY_DELAY_MS + 10)
  }

  scheduleRender(): void {
    if (this.raf) return
    this.raf = requestAnimationFrame(() => {
      this.raf = 0
      this.render()
    })
  }

  /** RGB 采样（图像坐标；越界返回空串）：读缓存数组，O(1) 无 GPU 回读 */
  sampleRgb(x: number, y: number): string {
    const px = this.pixels
    if (!px) return ''
    const ix = Math.floor(x)
    const iy = Math.floor(y)
    if (ix < 0 || iy < 0 || ix >= px.w || iy >= px.h) return ''
    const idx = (iy * px.w + ix) * 4
    const d = px.data
    return `${d[idx]}, ${d[idx + 1]}, ${d[idx + 2]}`
  }

  destroy(): void {
    if (this.raf) cancelAnimationFrame(this.raf)
    this.raf = 0
    if (this.qualityTimer !== null) {
      clearTimeout(this.qualityTimer)
      this.qualityTimer = null
    }
    if (this.source && typeof ImageBitmap !== 'undefined' && this.source instanceof ImageBitmap) {
      this.source.close()
    }
    this.source = null
  }

  // ---------- 渲染 ----------

  private visible(i: number): boolean {
    return !this.meta.hidden.includes(i)
  }

  private isLive(i: number): boolean {
    return this.meta.live[i] !== undefined
  }

  private shapeColor(shape: AnnotShape): string {
    return labelColor(String(shape.label ?? ''), this.meta.classes)
  }

  private isSelected(i: number): boolean {
    return this.meta.selected.includes(i)
  }

  private render(): void {
    const ctx = this.ctx
    if (!ctx) return
    const { w, h, dpr } = this.size
    if (w <= 0 || h <= 0) return
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr)
      this.canvas.height = Math.round(h * dpr)
      this.overlayKey = ''
      this.overlayView = null
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    // 画布底透明：点阵纸底纹由 stage 的 CSS 背景绘制（屏幕固定、不参与坐标计算）
    ctx.clearRect(0, 0, w, h)
    if (!this.source) return
    const v = this.view
    const interacting = performance.now() < this.interactUntil
    this.drawVisibleImage(ctx, v, w, h)

    // 叠加层缓存：内容变化即重建；仅视口变化且处于交互中时复用旧位图
    // 平移/缩放变换贴出（重栅格化推迟到空闲），避免每帧清屏并重画全部形状
    const contentKey = this.overlayContentKey(w, h, dpr)
    const contentChanged = !this.overlay || contentKey !== this.overlayKey
    const viewChanged = !this.overlayView
      || this.overlayView.scale !== v.scale
      || this.overlayView.x !== v.x
      || this.overlayView.y !== v.y
    let transformed = false
    if (contentChanged) {
      this.rebuildOverlay(contentKey, v)
    } else if (viewChanged) {
      if (interacting && this.overlayView && this.overlayCovers(this.overlayView, v, w, h)) {
        transformed = true
      } else {
        this.rebuildOverlay(contentKey, v)
      }
    }
    if (this.overlay) {
      const ow = w + OVERLAY_PAD_PX * 2
      const oh = h + OVERLAY_PAD_PX * 2
      if (transformed && this.overlayView) {
        this.drawViewTransformed(ctx, this.overlay, this.overlayView, v, ow, oh)
      } else {
        ctx.imageSmoothingEnabled = false
        ctx.drawImage(this.overlay, -OVERLAY_PAD_PX, -OVERLAY_PAD_PX, ow, oh)
      }
    }
    this.renderHover(ctx, v)
    this.renderLive(ctx, v)
    this.renderLabels(ctx, v)
    this.renderReview(ctx, v)
  }

  /** 当前视口是否落在已缓存叠加层的覆盖范围内（含留边） */
  private overlayCovers(from: Viewport, to: Viewport, w: number, h: number): boolean {
    const ratio = to.scale / from.scale
    if (!Number.isFinite(ratio) || ratio <= 0) return false
    const x0 = from.x + (0 - to.x) / ratio
    const x1 = from.x + (w - to.x) / ratio
    const y0 = from.y + (0 - to.y) / ratio
    const y1 = from.y + (h - to.y) / ratio
    const pad = OVERLAY_PAD_PX
    return Math.min(x0, x1) >= -pad && Math.max(x0, x1) <= w + pad
      && Math.min(y0, y1) >= -pad && Math.max(y0, y1) <= h + pad
  }

  /** 把按 from 视口栅格化的位图（带留边）按当前 to 视口平移/缩放贴出 */
  private drawViewTransformed(
    ctx: CanvasRenderingContext2D, source: HTMLCanvasElement,
    from: Viewport, to: Viewport, ow: number, oh: number,
  ): void {
    const ratio = to.scale / from.scale
    const pad = OVERLAY_PAD_PX
    ctx.save()
    if (ratio === 1) {
      // 纯平移：整像素位移 1:1 贴图
      ctx.translate(Math.round(to.x - from.x) - pad, Math.round(to.y - from.y) - pad)
    } else {
      ctx.translate(
        to.x - from.x * ratio - pad * ratio,
        to.y - from.y * ratio - pad * ratio,
      )
      ctx.scale(ratio, ratio)
    }
    // 软件 Canvas2D 的平滑缩放路径极慢，位图复用统一走最近邻
    ctx.imageSmoothingEnabled = false
    ctx.drawImage(source, 0, 0, ow, oh)
    ctx.restore()
  }

  /** 仅采样/绘制视口覆盖的图像源区域（对齐屏幕外不渲染） */
  private drawVisibleImage(
    ctx: CanvasRenderingContext2D, v: Viewport, w: number, h: number,
  ): void {
    if (!this.source || !this.imgW || !this.imgH) return
    const sx0 = Math.max(0, -v.x / v.scale)
    const sy0 = Math.max(0, -v.y / v.scale)
    const sx1 = Math.min(this.imgW, (w - v.x) / v.scale)
    const sy1 = Math.min(this.imgH, (h - v.y) / v.scale)
    if (sx1 <= sx0 || sy1 <= sy0) return
    // 软件 Canvas2D 平滑缩放单帧可达百毫秒级，与参考标注实现一致改用最近邻
    ctx.imageSmoothingEnabled = false
    const sw = sx1 - sx0
    const sh = sy1 - sy0
    ctx.drawImage(
      this.source, sx0, sy0, sw, sh,
      v.x + sx0 * v.scale, v.y + sy0 * v.scale,
      sw * v.scale, sh * v.scale,
    )
  }

  /** 叠加层内容键：不含视口与 hover（hover 走实时层，视口变化走位图复用） */
  private overlayContentKey(w: number, h: number, dpr: number): string {
    const m = this.meta
    const liveKeys = Object.keys(m.live).sort().join(',')
    return [
      m.shapesVersion, m.shapes.length, m.selected.join(','), m.hidden.join(','),
      liveKeys,
      m.opts.showFill ? 1 : 0,
      m.classes.join('\u0002'),
      `${w}x${h}`, dpr,
    ].join('|')
  }

  private ensureOverlay(): CanvasRenderingContext2D | null {
    const { w, h, dpr } = this.size
    const cw = Math.round((w + OVERLAY_PAD_PX * 2) * dpr)
    const ch = Math.round((h + OVERLAY_PAD_PX * 2) * dpr)
    if (!this.overlay || this.overlay.width !== cw || this.overlay.height !== ch) {
      this.overlay = makeCanvas(cw, ch)
      this.overlayCtx = this.overlay.getContext('2d')
    }
    return this.overlayCtx
  }

  private shapeInView(
    shape: AnnotShape, v: Viewport, w: number, h: number,
    margin = SHAPE_MARGIN_PX,
  ): boolean {
    const [x1, y1, x2, y2] = boundsOf(shape)
    const sx1 = v.x + x1 * v.scale
    const sy1 = v.y + y1 * v.scale
    const sx2 = v.x + x2 * v.scale
    const sy2 = v.y + y2 * v.scale
    return sx2 >= -margin && sx1 <= w + margin
      && sy2 >= -margin && sy1 <= h + margin
  }

  private rebuildOverlay(key: string, v: Viewport): void {
    const octx = this.ensureOverlay()
    if (!octx) return
    const { w, h, dpr } = this.size
    const pad = OVERLAY_PAD_PX
    octx.setTransform(dpr, 0, 0, dpr, 0, 0)
    octx.clearRect(0, 0, w + pad * 2, h + pad * 2)
    octx.translate(pad, pad)
    this.overlayKey = key
    this.overlayView = { scale: v.scale, x: v.x, y: v.y }
    const m = this.meta
    const margin = SHAPE_MARGIN_PX + pad
    m.shapes.forEach((shape, i) => {
      if (!this.visible(i) || this.isLive(i) || !this.shapeInView(shape, v, w, h, margin)) return
      this.drawShape(octx, shape, i, v, this.isSelected(i), false, null, margin)
    })
  }

  /** 圆形顶点（对齐原版默认 P_ROUND；正常顶点填充类别色，hover 白填充放大） */
  private drawVertex(
    ctx: CanvasRenderingContext2D, sx: number, sy: number, radius: number,
    fill: string, stroke: string | null,
  ): void {
    ctx.beginPath()
    ctx.arc(sx, sy, radius, 0, Math.PI * 2)
    ctx.fillStyle = fill
    ctx.fill()
    if (stroke) {
      ctx.strokeStyle = stroke
      ctx.lineWidth = 1.5
      ctx.stroke()
    }
  }

  /** 形状路径/填充/描边（不含顶点）：叠加层、实时层与 hover 高亮共用 */
  private paintShape(
    ctx: CanvasRenderingContext2D, shape: AnnotShape, v: Viewport,
    selected: boolean, hovered: boolean,
  ): void {
    const pts = shape.points ?? []
    if (!pts.length) return
    const color = this.shapeColor(shape)
    const toX = (x: number) => v.x + x * v.scale
    const toY = (y: number) => v.y + y * v.scale
    const type = shape.shape_type
    ctx.lineWidth = selected || hovered ? 2.5 : 2
    ctx.strokeStyle = selected ? SELECT_STROKE : color
    ctx.beginPath()
    let closedFill = false
    if ((type === 'rectangle') && pts.length >= 2) {
      const [x1, y1, x2, y2] = boundsOf(shape)
      ctx.rect(toX(x1), toY(y1), (x2 - x1) * v.scale, (y2 - y1) * v.scale)
      closedFill = true
    } else if (type === 'circle' && pts.length >= 2) {
      const cx = pts[0][0]
      const cy = pts[0][1]
      const r = Math.hypot(pts[1][0] - cx, pts[1][1] - cy)
      ctx.arc(toX(cx), toY(cy), Math.max(r * v.scale, 1), 0, Math.PI * 2)
      closedFill = true
    } else if (type === 'point') {
      ctx.arc(toX(pts[0][0]), toY(pts[0][1]), 4, 0, Math.PI * 2)
    } else if ((type === 'line' || type === 'linestrip') && pts.length >= 2) {
      ctx.moveTo(toX(pts[0][0]), toY(pts[0][1]))
      for (let i = 1; i < pts.length; i++) ctx.lineTo(toX(pts[i][0]), toY(pts[i][1]))
    } else {
      // polygon / mask
      ctx.moveTo(toX(pts[0][0]), toY(pts[0][1]))
      for (let i = 1; i < pts.length; i++) ctx.lineTo(toX(pts[i][0]), toY(pts[i][1]))
      ctx.closePath()
      closedFill = true
    }
    if (this.meta.opts.showFill && closedFill) {
      ctx.globalAlpha = selected ? 0.28 : 0.16
      ctx.fillStyle = color
      ctx.fill('evenodd')
      ctx.globalAlpha = 1
    }
    ctx.stroke()
  }

  /** 顶点层：圆点恒绘、类别色；hover 顶点白填充放大 */
  private paintVertices(
    ctx: CanvasRenderingContext2D, shape: AnnotShape, index: number, v: Viewport,
    hoverVertex: { shape: number; vertex: number } | null,
    margin = SHAPE_MARGIN_PX,
  ): void {
    const pts = shape.points ?? []
    if (!pts.length) return
    const color = this.shapeColor(shape)
    const { w, h } = this.size
    const hovered = hoverVertex && hoverVertex.shape === index ? hoverVertex.vertex : -1
    for (let j = 0; j < pts.length; j++) {
      const p = pts[j]
      if (!p) continue
      const sx = v.x + p[0] * v.scale
      const sy = v.y + p[1] * v.scale
      if (sx < -margin || sx > w + margin || sy < -margin || sy > h + margin) continue
      if (j === hovered) {
        this.drawVertex(ctx, sx, sy, HOVER_VERTEX_RADIUS, HOVER_VERTEX_FILL, color)
      } else {
        this.drawVertex(ctx, sx, sy, VERTEX_RADIUS, color, null)
      }
    }
  }

  /** 形状绘制（叠加层/实时层）：路径 + 顶点 */
  private drawShape(
    ctx: CanvasRenderingContext2D, shape: AnnotShape, index: number,
    v: Viewport, selected: boolean, hovered: boolean,
    hoverVertex: { shape: number; vertex: number } | null,
    margin = SHAPE_MARGIN_PX,
  ): void {
    this.paintShape(ctx, shape, v, selected, hovered)
    this.paintVertices(ctx, shape, index, v, hoverVertex, margin)
  }

  /**
   * hover 高亮走实时层并缓存形状位图：hover 变化不重建叠加层缓存，
   * 顶点在形状内移动也不重绘形状（仅补画高亮顶点）。
   */
  private renderHover(ctx: CanvasRenderingContext2D, v: Viewport): void {
    const m = this.meta
    const index = m.hoverShape
    if (index < 0 || !this.visible(index) || this.isLive(index)) return
    const shape = m.shapes[index]
    if (!shape) return
    const { w, h, dpr } = this.size
    const cw = Math.round(w * dpr)
    const ch = Math.round(h * dpr)
    if (!this.hoverCanvas || this.hoverCanvas.width !== cw || this.hoverCanvas.height !== ch) {
      this.hoverCanvas = makeCanvas(cw, ch)
      this.hoverCtx = this.hoverCanvas.getContext('2d')
      this.hoverKey = ''
    }
    const hctx = this.hoverCtx
    const color = this.shapeColor(shape)
    const key = [
      index, m.shapesVersion, this.isSelected(index) ? 1 : 0,
      v.scale, v.x, v.y, `${w}x${h}`, dpr, color,
    ].join('|')
    if (hctx && key !== this.hoverKey) {
      hctx.setTransform(1, 0, 0, 1, 0, 0)
      hctx.clearRect(0, 0, cw, ch)
      hctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      this.paintShape(hctx, shape, v, this.isSelected(index), true)
      this.hoverKey = key
    }
    if (this.hoverCanvas) {
      ctx.save()
      ctx.imageSmoothingEnabled = false
      ctx.drawImage(this.hoverCanvas, 0, 0, w, h)
      ctx.restore()
    }
    const hv = m.hoverVertex
    if (hv && hv.shape === index) {
      const p = (shape.points ?? [])[hv.vertex]
      if (p) {
        this.drawVertex(ctx, v.x + p[0] * v.scale, v.y + p[1] * v.scale,
          HOVER_VERTEX_RADIUS, HOVER_VERTEX_FILL, color)
      }
    }
  }

  /** 实时层：拖动中形状 / hover 边插点指示 / 草稿预览 */
  private renderLive(ctx: CanvasRenderingContext2D, v: Viewport): void {
    const m = this.meta
    const { w, h, dpr } = this.size
    // 拖动中的形状走实时层重绘（对齐原版 excluded 语义）
    const liveKeys = Object.keys(m.live)
    if (!liveKeys.length) {
      if (this.liveSprites.size) this.liveSprites.clear()
      if (this.liveDirect.size) this.liveDirect.clear()
    }
    for (const idxStr of liveKeys) {
      const idx = Number(idxStr)
      const shape = m.live[idx]
      if (!shape || !this.visible(idx)) continue
      const selected = this.isSelected(idx)
      const sprite = this.liveSprites.get(idx)
      if (sprite && !this.liveDirect.has(idx)) {
        const sameView = sprite.view.scale === v.scale && sprite.view.x === v.x && sprite.view.y === v.y
        const delta = sameView && sprite.selected === selected
          ? this.liveTranslation(sprite.baseShape, shape)
          : null
        if (delta) {
          ctx.save()
          ctx.imageSmoothingEnabled = false
          ctx.drawImage(sprite.canvas,
            Math.round(sprite.left + delta[0] * v.scale),
            Math.round(sprite.top + delta[1] * v.scale),
            sprite.width, sprite.height)
          ctx.restore()
          continue
        }
        this.liveSprites.delete(idx)
        this.liveDirect.add(idx)
      } else if (!sprite && !this.liveDirect.has(idx) && !(m.hoverVertex && m.hoverVertex.shape === idx)) {
        // 首次出现拖动形状：预先栅格化为精灵，后续平移拖动直接贴图
        const built = this.buildLiveSprite(idx, shape, v, selected, dpr)
        if (built) {
          this.liveSprites.set(idx, built)
          ctx.save()
          ctx.imageSmoothingEnabled = false
          ctx.drawImage(built.canvas, built.left, built.top, built.width, built.height)
          ctx.restore()
          continue
        }
        this.liveDirect.add(idx)
      }
      this.drawShape(ctx, shape, idx, v, selected, true, m.hoverVertex)
    }
    // hover 边插点指示（Alt 预览）
    if (m.hoverEdge) {
      const s = m.shapes[m.hoverEdge.shape]
      if (s && canAddPointOn(s) && this.visible(m.hoverEdge.shape) && !this.isLive(m.hoverEdge.shape)) {
        const pts = s.points ?? []
        const a = pts[m.hoverEdge.edge]
        const b = pts[(m.hoverEdge.edge + 1) % pts.length]
        if (a && b) {
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)'
          ctx.lineWidth = 3
          ctx.beginPath()
          ctx.moveTo(v.x + a[0] * v.scale, v.y + a[1] * v.scale)
          ctx.lineTo(v.x + b[0] * v.scale, v.y + b[1] * v.scale)
          ctx.stroke()
        }
      }
    }
    // 草稿预览：多边形蒙版预览（低分辨率栅格化后放大）+ 类色虚线描边 + 顶点
    const draft = m.draft
    if (draft) {
      const color = labelColor(draft.label, m.classes)
      if (draft.kind === 'polygon') {
        const first = draft.points[0]
        const snapFirst = draft.points.length >= 3 && !draft.closed && !!first && !!draft.cursor
          && Math.hypot((draft.cursor[0] - first[0]) * v.scale,
            (draft.cursor[1] - first[1]) * v.scale) <= POLYGON_CLOSE_PX
        this.drawDraftPolygonMask(ctx, draft, snapFirst, v, w, h)
        this.strokeDraftPolygon(ctx, draft, snapFirst, v, w, h, dpr, color)
        const margin = SHAPE_MARGIN_PX
        const drawPt = (p: number[]) => {
          const sx = v.x + p[0] * v.scale
          const sy = v.y + p[1] * v.scale
          if (sx < -margin || sx > w + margin || sy < -margin || sy > h + margin) return
          this.drawVertex(ctx, sx, sy, VERTEX_RADIUS, color, null)
        }
        for (const p of draft.points) drawPt(p)
        const tail = this.draftPolygonTail(draft, snapFirst)
        if (tail && !snapFirst) drawPt(tail)
        // 多边形首点吸附圈：仅在光标进入首点闭合容差时显示
        if (snapFirst && first) {
          ctx.save()
          ctx.strokeStyle = SELECT_STROKE
          ctx.lineWidth = 2
          ctx.beginPath()
          ctx.arc(v.x + first[0] * v.scale, v.y + first[1] * v.scale, 9, 0, Math.PI * 2)
          ctx.stroke()
          ctx.restore()
        }
      } else {
        ctx.save()
        ctx.strokeStyle = color
        ctx.fillStyle = DRAFT_MASK_FILL
        ctx.setLineDash([6, 4])
        ctx.lineWidth = 2
        ctx.lineJoin = 'round'
        ctx.lineCap = 'round'
        ctx.beginPath()
        const draftPts: number[][] = []
        let draftClosed = false
        if (draft.kind === 'circle') {
          const cx = draft.center[0]
          const cy = draft.center[1]
          const r = Math.hypot(draft.radiusPt[0] - cx, draft.radiusPt[1] - cy)
          ctx.arc(v.x + cx * v.scale, v.y + cy * v.scale, Math.max(r * v.scale, 1), 0, Math.PI * 2)
          draftPts.push([cx, cy], [draft.radiusPt[0], draft.radiusPt[1]])
          draftClosed = true
        } else if (draft.kind === 'line') {
          ctx.moveTo(v.x + draft.start[0] * v.scale, v.y + draft.start[1] * v.scale)
          ctx.lineTo(v.x + draft.end[0] * v.scale, v.y + draft.end[1] * v.scale)
          draftPts.push(draft.start, draft.end)
        } else {
          const [x1, y1, x2, y2] = [
            Math.min(draft.start[0], draft.end[0]), Math.min(draft.start[1], draft.end[1]),
            Math.max(draft.start[0], draft.end[0]), Math.max(draft.start[1], draft.end[1]),
          ]
          ctx.rect(v.x + x1 * v.scale, v.y + y1 * v.scale,
            (x2 - x1) * v.scale, (y2 - y1) * v.scale)
          draftPts.push([x1, y1], [x2, y1], [x2, y2], [x1, y2])
          draftClosed = true
        }
        if (draftClosed) ctx.fill('evenodd')
        ctx.stroke()
        ctx.setLineDash([])
        for (const p of draftPts) {
          const sx = v.x + p[0] * v.scale
          const sy = v.y + p[1] * v.scale
          if (sx < -SHAPE_MARGIN_PX || sx > w + SHAPE_MARGIN_PX
            || sy < -SHAPE_MARGIN_PX || sy > h + SHAPE_MARGIN_PX) continue
          this.drawVertex(ctx, sx, sy, VERTEX_RADIUS, color, null)
        }
        ctx.restore()
      }
    }
    this.renderAi(ctx, v)
    this.renderBrush(ctx, v)
  }

  /** AI assist pending polygon (dashed primary + translucent fill) and prompt points */
  private renderAi(ctx: CanvasRenderingContext2D, v: Viewport): void {
    const ai = this.meta.ai
    if (!ai) return
    const toX = (x: number) => v.x + x * v.scale
    const toY = (y: number) => v.y + y * v.scale
    for (const poly of ai.polygons) {
      if (!poly.length) continue
      ctx.save()
      ctx.beginPath()
      ctx.moveTo(toX(poly[0][0]), toY(poly[0][1]))
      for (let i = 1; i < poly.length; i++) ctx.lineTo(toX(poly[i][0]), toY(poly[i][1]))
      ctx.closePath()
      ctx.fillStyle = AI_PENDING_FILL
      ctx.fill('evenodd')
      ctx.strokeStyle = AI_PENDING_STROKE
      ctx.lineWidth = 2.5
      ctx.setLineDash([6, 4])
      ctx.stroke()
      ctx.restore()
    }
    const drawPrompt = (x: number, y: number, label: number, solid: boolean, radius: number) => {
      const sx = toX(x)
      const sy = toY(y)
      ctx.save()
      ctx.beginPath()
      ctx.arc(sx, sy, radius, 0, Math.PI * 2)
      ctx.fillStyle = solid ? (label === 1 ? AI_POSITIVE : AI_NEGATIVE) : 'rgba(0, 0, 0, 0.25)'
      ctx.fill()
      ctx.strokeStyle = solid ? '#ffffff' : AI_PENDING_STROKE
      ctx.lineWidth = 2
      ctx.stroke()
      if (solid) {
        const s = radius * 0.5
        ctx.beginPath()
        ctx.moveTo(sx - s, sy)
        ctx.lineTo(sx + s, sy)
        if (label === 1) {
          ctx.moveTo(sx, sy - s)
          ctx.lineTo(sx, sy + s)
        }
        ctx.strokeStyle = '#ffffff'
        ctx.lineWidth = 2
        ctx.stroke()
      }
      ctx.restore()
    }
    for (const a of ai.anchors) drawPrompt(a.x, a.y, a.label, true, 6)
    if (ai.pending) drawPrompt(ai.pending.x, ai.pending.y, ai.pending.label, false, 7)
    if (ai.hover) {
      ctx.save()
      ctx.beginPath()
      ctx.arc(toX(ai.hover.x), toY(ai.hover.y), 4, 0, Math.PI * 2)
      ctx.fillStyle = AI_HOVER_FILL
      ctx.fill()
      ctx.restore()
    }
  }

  /** AI 复核候选：琥珀虚线外接框 + 类别/置信度角标（结果面板打开期间常显） */
  private renderReview(ctx: CanvasRenderingContext2D, v: Viewport): void {
    const suspects = this.meta.reviewPending
    if (!suspects || !suspects.length) return
    const toX = (x: number) => v.x + x * v.scale
    const toY = (y: number) => v.y + y * v.scale
    ctx.save()
    ctx.setLineDash([6, 4])
    for (const suspect of suspects) {
      const [x1, y1, x2, y2] = suspect.bounds
      const sx = toX(x1)
      const sy = toY(y1)
      const sw = Math.max(2, (x2 - x1) * v.scale)
      const sh = Math.max(2, (y2 - y1) * v.scale)
      ctx.fillStyle = REVIEW_FILL
      ctx.strokeStyle = REVIEW_STROKE
      ctx.lineWidth = 2
      ctx.fillRect(sx, sy, sw, sh)
      ctx.strokeRect(sx, sy, sw, sh)
      ctx.setLineDash([])
      ctx.fillStyle = REVIEW_STROKE
      ctx.font = FONT
      const text = `${suspect.shape.label || '—'} ${suspect.score.toFixed(2)}`
      const tw = ctx.measureText(text).width
      ctx.fillRect(sx, sy - 20, tw + 10, 19)
      ctx.fillStyle = '#ffffff'
      ctx.fillText(text, sx + 5, sy - 5)
      ctx.setLineDash([6, 4])
    }
    ctx.restore()
  }

  /** 画笔实时层：待提交选区 + 离线画布增量笔划 + 粗细圆环 */
  private renderBrush(ctx: CanvasRenderingContext2D, v: Viewport): void {
    const toX = (x: number) => v.x + x * v.scale
    const toY = (y: number) => v.y + y * v.scale
    const pending = this.meta.brushPending
    if (pending && pending.length) {
      ctx.save()
      ctx.fillStyle = AI_PENDING_FILL
      ctx.strokeStyle = AI_PENDING_STROKE
      ctx.lineWidth = 2
      ctx.setLineDash([6, 4])
      for (const shape of pending) {
        const pts = shape.points ?? []
        if (pts.length < 3) continue
        ctx.beginPath()
        ctx.moveTo(toX(pts[0][0]), toY(pts[0][1]))
        for (let i = 1; i < pts.length; i++) ctx.lineTo(toX(pts[i][0]), toY(pts[i][1]))
        ctx.closePath()
        ctx.fill('evenodd')
        ctx.stroke()
      }
      ctx.restore()
    }
    const br = this.meta.brush
    if (!br) return
    const { w, h, dpr } = this.size
    const width = Math.max(1, br.width * v.scale)
    if (br.points.length) {
      const key = [v.scale, v.x, v.y, br.width, br.erasing ? 1 : 0, `${w}x${h}`, dpr].join('|')
      if (!this.brushCanvas || this.brushKey !== key) {
        this.brushCanvas = makeCanvas(Math.round(w * dpr), Math.round(h * dpr))
        this.brushCtx = this.brushCanvas.getContext('2d')
        this.brushKey = key
        this.brushDrawn = 0
      }
      const bctx = this.brushCtx
      if (bctx) {
        if (br.points.length < this.brushDrawn) {
          bctx.setTransform(1, 0, 0, 1, 0, 0)
          bctx.clearRect(0, 0, Math.round(w * dpr), Math.round(h * dpr))
          this.brushDrawn = 0
        }
        if (br.points.length > this.brushDrawn) {
          bctx.setTransform(dpr, 0, 0, dpr, 0, 0)
          const color = br.erasing ? BRUSH_ERASE : BRUSH_STROKE
          bctx.fillStyle = color
          bctx.strokeStyle = color
          bctx.lineWidth = width
          bctx.lineCap = 'round'
          bctx.lineJoin = 'round'
          if (br.points.length === 1) {
            bctx.beginPath()
            bctx.arc(toX(br.points[0][0]), toY(br.points[0][1]), width / 2, 0, Math.PI * 2)
            bctx.fill()
          } else {
            const start = this.brushDrawn === 0 ? 0 : this.brushDrawn - 1
            bctx.beginPath()
            bctx.moveTo(toX(br.points[start][0]), toY(br.points[start][1]))
            for (let i = start + 1; i < br.points.length; i++) {
              bctx.lineTo(toX(br.points[i][0]), toY(br.points[i][1]))
            }
            bctx.stroke()
          }
          this.brushDrawn = br.points.length
        }
        ctx.imageSmoothingEnabled = false
        ctx.drawImage(this.brushCanvas, 0, 0, w, h)
      }
    } else {
      this.brushDrawn = 0
      this.brushKey = ''
    }
    if (br.cursor) {
      ctx.save()
      ctx.beginPath()
      ctx.arc(toX(br.cursor.x), toY(br.cursor.y), Math.max(2, width / 2), 0, Math.PI * 2)
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)'
      ctx.lineWidth = 1.5
      ctx.stroke()
      ctx.restore()
    }
  }

  /** 拖动形状相对首帧是否纯平移（顶点坐标同增量）；返回图像坐标位移 */
  private liveTranslation(base: AnnotShape, cur: AnnotShape): [number, number] | null {
    if (base.shape_type !== cur.shape_type) return null
    const a = base.points ?? []
    const b = cur.points ?? []
    if (!a.length || a.length !== b.length) return null
    const dx = b[0][0] - a[0][0]
    const dy = b[0][1] - a[0][1]
    for (let i = 1; i < a.length; i++) {
      if (Math.abs((b[i][0] - a[i][0]) - dx) > 0.06
        || Math.abs((b[i][1] - a[i][1]) - dy) > 0.06) return null
    }
    return [dx, dy]
  }

  /** 把拖动中形状栅格化为屏幕包围盒精灵，供纯平移拖动逐帧贴图 */
  private buildLiveSprite(
    idx: number, shape: AnnotShape, v: Viewport, selected: boolean, dpr: number,
  ): LiveSprite | null {
    const [x1, y1, x2, y2] = boundsOf(shape)
    if (!Number.isFinite(x1) || !Number.isFinite(y1) || !Number.isFinite(x2) || !Number.isFinite(y2)) {
      return null
    }
    const pad = 24
    const left = Math.floor(v.x + x1 * v.scale - pad)
    const top = Math.floor(v.y + y1 * v.scale - pad)
    const width = Math.ceil(v.x + x2 * v.scale + pad) - left
    const height = Math.ceil(v.y + y2 * v.scale + pad) - top
    if (width <= 2 || height <= 2 || width * height > 3_000_000) return null
    const canvas = makeCanvas(Math.round(width * dpr), Math.round(height * dpr))
    const sctx = canvas.getContext('2d')
    if (!sctx) return null
    sctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    const localView: Viewport = { scale: v.scale, x: v.x - left, y: v.y - top }
    this.drawShape(sctx, shape, idx, localView, selected, true, null, 1e6)
    return {
      baseShape: shape, view: { scale: v.scale, x: v.x, y: v.y },
      selected, left, top, width, height, canvas,
    }
  }

  /** 多边形草稿的移动尾点：闭合态无尾点；否则为光标（吸附时为首点）且与最后一点不同 */
  private draftPolygonTail(
    draft: Extract<Draft, { kind: 'polygon' }>, snapFirst: boolean,
  ): number[] | null {
    if (draft.closed) return null
    const tail = snapFirst ? draft.points[0] : draft.cursor
    if (!tail) return null
    const last = draft.points[draft.points.length - 1]
    if (last && last[0] === tail[0] && last[1] === tail[1]) return null
    return tail
  }

  /**
   * 多边形草稿蒙版预览：按点数自适应低倍率栅格化后放大绘制。
   * 软件 Canvas2D 对自相交多边形整幅填充极慢（交叉越多越慢），低倍率可将
   * 填充耗时降一个数量级，交互期间保持可见的半透明选区。
   */
  private drawDraftPolygonMask(
    ctx: CanvasRenderingContext2D,
    draft: Extract<Draft, { kind: 'polygon' }>,
    snapFirst: boolean, v: Viewport, w: number, h: number,
  ): void {
    const tail = this.draftPolygonTail(draft, snapFirst)
    const count = draft.points.length + (tail ? 1 : 0)
    if (draft.closed) {
      if (draft.points.length < 3) return
    } else if (draft.points.length < 2 || count < 3) {
      return
    }
    const sc = count <= 24 ? 0.5 : count <= 60 ? 0.33 : count <= 120 ? 0.25 : 0.2
    const mw = Math.max(1, Math.round(w * sc))
    const mh = Math.max(1, Math.round(h * sc))
    if (!this.maskCanvas || this.maskCanvas.width !== mw || this.maskCanvas.height !== mh) {
      this.maskCanvas = makeCanvas(mw, mh)
      this.maskCtx = this.maskCanvas.getContext('2d')
    }
    const mctx = this.maskCtx
    if (!mctx) return
    mctx.setTransform(1, 0, 0, 1, 0, 0)
    mctx.clearRect(0, 0, mw, mh)
    mctx.setTransform(sc, 0, 0, sc, 0, 0)
    mctx.fillStyle = DRAFT_MASK_FILL
    mctx.beginPath()
    for (let i = 0; i < draft.points.length; i++) {
      const p = draft.points[i]
      const sx = v.x + p[0] * v.scale
      const sy = v.y + p[1] * v.scale
      if (i === 0) mctx.moveTo(sx, sy)
      else mctx.lineTo(sx, sy)
    }
    if (tail) mctx.lineTo(v.x + tail[0] * v.scale, v.y + tail[1] * v.scale)
    mctx.fill('evenodd')
    mctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.save()
    ctx.imageSmoothingEnabled = false
    ctx.drawImage(this.maskCanvas, 0, 0, w, h)
    ctx.restore()
  }

  /**
   * 多边形草稿描边：已点击顶点折线缓存到位图（点击追加时只补画新增一段），
   * 每帧只贴缓存并补画光标尾段/闭合段，避免逐帧重描整条长折线。
   */
  private strokeDraftPolygon(
    ctx: CanvasRenderingContext2D,
    draft: Extract<Draft, { kind: 'polygon' }>,
    snapFirst: boolean, v: Viewport, w: number, h: number,
    dpr: number, color: string,
  ): void {
    const pts = draft.points
    const cw = Math.round(w * dpr)
    const ch = Math.round(h * dpr)
    const viewKey = `${v.scale}|${v.x}|${v.y}|${w}x${h}|${dpr}|${color}`
    const needCanvas = !this.draftLineCanvas
      || this.draftLineCanvas.width !== cw || this.draftLineCanvas.height !== ch
    if (needCanvas) {
      this.draftLineCanvas = makeCanvas(cw, ch)
      this.draftLineCtx = this.draftLineCanvas.getContext('2d')
      this.draftLineKey = ''
      this.draftLinePts = null
    }
    const lctx = this.draftLineCtx
    if (!lctx) return
    const setupStroke = (c: CanvasRenderingContext2D) => {
      c.strokeStyle = color
      c.lineWidth = 2
      c.lineJoin = 'round'
      c.lineCap = 'round'
      c.setLineDash([6, 4])
    }
    const rebuild = () => {
      lctx.setTransform(1, 0, 0, 1, 0, 0)
      lctx.clearRect(0, 0, cw, ch)
      lctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      setupStroke(lctx)
      if (pts.length >= 2) {
        lctx.beginPath()
        lctx.moveTo(v.x + pts[0][0] * v.scale, v.y + pts[0][1] * v.scale)
        for (let i = 1; i < pts.length; i++) {
          lctx.lineTo(v.x + pts[i][0] * v.scale, v.y + pts[i][1] * v.scale)
        }
        lctx.stroke()
      }
      this.draftLineKey = viewKey
      this.draftLinePts = pts
    }
    if (needCanvas || this.draftLineKey !== viewKey || !this.draftLinePts) {
      rebuild()
    } else if (this.draftLinePts !== pts) {
      const old = this.draftLinePts
      const append = pts.length === old.length + 1
        && old.every((p, i) => p === pts[i])
      if (append) {
        const from = old[old.length - 1]
        const to = pts[pts.length - 1]
        lctx.setTransform(dpr, 0, 0, dpr, 0, 0)
        setupStroke(lctx)
        lctx.beginPath()
        lctx.moveTo(v.x + from[0] * v.scale, v.y + from[1] * v.scale)
        lctx.lineTo(v.x + to[0] * v.scale, v.y + to[1] * v.scale)
        lctx.stroke()
        this.draftLinePts = pts
      } else {
        rebuild()
      }
    }
    if (!this.draftLineCanvas) return
    ctx.save()
    ctx.imageSmoothingEnabled = false
    ctx.drawImage(this.draftLineCanvas, 0, 0, w, h)
    ctx.restore()
    if (pts.length === 0) return
    const last = pts[pts.length - 1]
    const tail = this.draftPolygonTail(draft, snapFirst)
    if (!draft.closed && tail) {
      ctx.save()
      setupStroke(ctx)
      ctx.beginPath()
      ctx.moveTo(v.x + last[0] * v.scale, v.y + last[1] * v.scale)
      ctx.lineTo(v.x + tail[0] * v.scale, v.y + tail[1] * v.scale)
      ctx.stroke()
      ctx.restore()
    } else if (draft.closed && pts.length >= 2) {
      const first = pts[0]
      ctx.save()
      setupStroke(ctx)
      ctx.beginPath()
      ctx.moveTo(v.x + last[0] * v.scale, v.y + last[1] * v.scale)
      ctx.lineTo(v.x + first[0] * v.scale, v.y + first[1] * v.scale)
      ctx.stroke()
      ctx.restore()
    }
  }

  /** 标签文字层：最后绘制在最上层（不被顶点/形状遮挡），质心定位，固定设备像素字号 */
  private renderLabels(ctx: CanvasRenderingContext2D, v: Viewport): void {
    const m = this.meta
    if (!m.opts.showLabels) return
    const { w, h } = this.size
    ctx.font = FONT
    ctx.textBaseline = 'alphabetic'
    for (let i = 0; i < m.shapes.length; i++) {
      if (!this.visible(i)) continue
      const shape = m.live[i] ?? m.shapes[i]
      const text = String(shape.label ?? '')
      if (!text) continue
      const center = shapeCentroid(shape)
      const sx = v.x + center[0] * v.scale
      const sy = v.y + center[1] * v.scale
      if (sx < -240 || sx > w + 240 || sy < -80 || sy > h + 80) continue
      const tw = ctx.measureText(text).width
      const tx = Math.max(0, Math.min(sx - tw / 2 - 5, w - tw - 12))
      const ty = Math.max(0, Math.min(sy - 10, h - 24))
      ctx.fillStyle = 'rgba(0, 0, 0, 0.51)'
      ctx.fillRect(tx, ty, tw + 10, 21)
      ctx.fillStyle = '#ffffff'
      ctx.fillText(text, tx + 5, ty + 16)
    }
  }
}

const centroidCache = new WeakMap<AnnotShape, [number, number]>()

/** 形状质心：多边形用面积质心，其余用 bbox 中心（对齐原版标签绘制位置）；按形状对象缓存 */
export function shapeCentroid(shape: AnnotShape): [number, number] {
  const cached = centroidCache.get(shape)
  if (cached) return cached
  const pts = shape.points ?? []
  const type = shape.shape_type
  let result: [number, number] | null = null
  if (type === 'polygon' || type === 'mask') {
    let area = 0
    let cx = 0
    let cy = 0
    const n = pts.length
    for (let i = 0; i < n; i++) {
      const a = pts[i]
      const b = pts[(i + 1) % n]
      const cross = a[0] * b[1] - b[0] * a[1]
      area += cross
      cx += (a[0] + b[0]) * cross
      cy += (a[1] + b[1]) * cross
    }
    if (Math.abs(area) > 1e-9) result = [cx / (3 * area), cy / (3 * area)]
  }
  if (!result) {
    if (type === 'circle' && pts.length >= 2) result = [pts[0][0], pts[0][1]]
    else if (type === 'point') result = [pts[0][0], pts[0][1]]
    else {
      const [x1, y1, x2, y2] = boundsOf(shape)
      result = [(x1 + x2) / 2, (y1 + y2) / 2]
    }
  }
  centroidCache.set(shape, result)
  return result
}

export { pointInPolygon }
