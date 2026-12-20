/**
 * 绘制/编辑事件层（对齐原版 canvas.py 交互语义）：
 * - 两段式矩形/圆/直线（点击起点 → 预览跟随 → 再次点击提交，右键/Esc 取消）；
 * - 多边形逐点（双击/点回首点闭合、右键撤点、<3 点不提交）；点单击创建；
 * - 顶点拖拽 / Alt+点击边插点 / Alt+Shift 或 Backspace 删点（polygon≥3、linestrip≥2 保护）；
 * - 形状拖动（Ctrl 多选批量）、空白左键/中键/Shift+左键平移、滚轮锚点缩放；
 * - 绘制仅在图内起笔（图外点击忽略），提交后无默认类别时在光标处弹行内标签选择器；
 * - hover 高亮（ref + rAF，不经 React 状态）；拖动中形状走渲染器实时层，松手才提交历史。
 * 高频路径全部走 ref + renderer.scheduleRender，禁止逐事件 setState。
 */
import { useCallback, useEffect, useRef, type RefObject, type MutableRefObject } from 'react'
import type { AnnotShape } from '../../../bridge/contracts'
import { aiAssist } from '../ai/aiAssist'
import { applyBrushStroke } from '../brush/applyBrush'
import { isLabelDialogOpen, openLabelDialog } from '../dialog/labelDialogHost'
import { useAnnotateStore } from '../store'
import {
  addPolygonPoint, finalizeDraft, POLYGON_CLOSE_PX, startCircleDraft,
  startLineDraft, startPolygonDraft, startRectDraft, undoLastPolygonPoint,
  updateDraftEnd, type Draft,
} from './drawing'
import { canAddPointOn, hitEdge, hitShape, hitVertex, minPointsOf } from './hitTest'
import { throttleTrailing } from '../lib/throttle'
import type { AnnotRenderer, RendererMeta } from './layers'
import {
  clampToImage, panBy, screenToImage, zoomAt, ZOOM_STEP_IN, ZOOM_STEP_OUT,
  type Viewport,
} from './viewport'

const CURSOR_PUSH_INTERVAL_MS = 100
const ZOOM_PUSH_INTERVAL_MS = 150

type Interaction =
  | { mode: 'pan'; px: number; py: number; emptyClick: boolean }
  | { mode: 'vertex'; shape: number; vertex: number; moved: boolean }
  | { mode: 'shape'; indices: number[]; startImg: { x: number; y: number }; moved: boolean }
  | { mode: 'brush'; erasing: boolean; moved: boolean }
  | null

interface HoverState {
  shape: number
  vertex: { shape: number; vertex: number } | null
  edge: { shape: number; edge: number } | null
}

export interface DrawingEventsOpts {
  wrapRef: RefObject<HTMLDivElement>
  rendererRef: MutableRefObject<AnnotRenderer | null>
  viewRef: MutableRefObject<Viewport>
  setView: (v: Viewport, interact?: boolean) => void
  onZoomPush: (pct: number) => void
}

function round2(v: number): number {
  return Math.round(v * 100) / 100
}

function inImage(x: number, y: number, w: number, h: number): boolean {
  return x >= 0 && y >= 0 && x <= w && y <= h
}

export function useDrawingEvents(opts: DrawingEventsOpts) {
  const { wrapRef, rendererRef, viewRef, setView, onZoomPush } = opts
  const tool = useAnnotateStore((s) => s.tool)
  const viewOpts = useAnnotateStore((s) => s.viewOpts)
  const shapesVersion = useAnnotateStore((s) => s.shapesVersion)
  const selected = useAnnotateStore((s) => s.selected)
  const hidden = useAnnotateStore((s) => s.hidden)
  const classes = useAnnotateStore((s) => s.classes)
  const brushPending = useAnnotateStore((s) => s.brushPending)
  const reviewSuspects = useAnnotateStore((s) => s.reviewSuspects)

  const draftRef = useRef<Draft | null>(null)
  const hoverRef = useRef<HoverState>({ shape: -1, vertex: null, edge: null })
  const cursorImgRef = useRef<{ x: number; y: number } | null>(null)
  const liveRef = useRef<Record<number, AnnotShape>>({})
  const selectedVertexRef = useRef<{ shape: number; vertex: number } | null>(null)
  const interactionRef = useRef<Interaction>(null)
  const pendingLabelDraftRef = useRef<Draft | null>(null)
  const lastClientRef = useRef({ x: 0, y: 0 })
  const brushRef = useRef<{ points: number[][]; width: number; erasing: boolean } | null>(null)
  const brushCursorRef = useRef<{ x: number; y: number } | null>(null)

  // ---------- 元数据推送（renderer meta 只经 ref 构建） ----------

  const pushMeta = useCallback(() => {
    const renderer = rendererRef.current
    if (!renderer) return
    const s = useAnnotateStore.getState()
    const meta: RendererMeta = {
      shapes: s.shapes,
      selected: s.selected,
      hidden: s.hidden,
      hoverShape: hoverRef.current.shape,
      hoverVertex: hoverRef.current.vertex,
      hoverEdge: hoverRef.current.vertex ? null : hoverRef.current.edge,
      draft: draftRef.current,
      live: liveRef.current,
      classes: s.classes,
      shapesVersion: s.shapesVersion,
      opts: { showLabels: s.viewOpts.showLabels, showFill: s.viewOpts.showFill },
      ai: s.tool === 'ai' ? aiAssist.getOverlay() : null,
      brush: s.tool === 'brush' ? {
        points: brushRef.current?.points ?? [],
        width: brushRef.current?.width ?? s.brushWidth,
        erasing: brushRef.current?.erasing ?? false,
        cursor: brushCursorRef.current,
      } : null,
      brushPending: s.brushPending,
      reviewPending: s.reviewSuspects,
    }
    renderer.setMeta(meta)
  }, [rendererRef])

  useEffect(() => {
    pushMeta()
  }, [tool, viewOpts, shapesVersion, selected, hidden, classes, brushPending, reviewSuspects, pushMeta])

  useEffect(() => aiAssist.subscribe(() => pushMeta()), [pushMeta])

  // ---------- 坐标与节流推送 ----------

  const stagePoint = useCallback((e: { clientX: number; clientY: number }) => {
    const rect = wrapRef.current?.getBoundingClientRect()
    return {
      sx: e.clientX - (rect?.left ?? 0),
      sy: e.clientY - (rect?.top ?? 0),
    }
  }, [wrapRef])

  const pushCursorInfo = useCallback(() => {
    throttledCursorRef.current()
  }, [])

  // 坐标/RGB 与缩放百分比推送：首沿+尾沿节流（窗口内尾事件必补发）
  const throttledCursorRef = useRef<() => void>(() => undefined)
  const throttledZoomRef = useRef<() => void>(() => undefined)
  useEffect(() => {
    throttledCursorRef.current = throttleTrailing(() => {
      const s = useAnnotateStore.getState()
      const renderer = rendererRef.current
      const p = cursorImgRef.current
      const x = p ? Math.round(p.x) : null
      const y = p ? Math.round(p.y) : null
      const rgb = p && renderer ? renderer.sampleRgb(p.x, p.y) : ''
      s.setCursorInfo(x !== null && y !== null ? { x, y } : null, rgb)
    }, CURSOR_PUSH_INTERVAL_MS)
    throttledZoomRef.current = throttleTrailing(() => {
      onZoomPush(Math.round(viewRef.current.scale * 100))
    }, ZOOM_PUSH_INTERVAL_MS)
    return () => {
      throttledCursorRef.current = () => undefined
      throttledZoomRef.current = () => undefined
    }
  }, [onZoomPush, rendererRef, viewRef])

  // ---------- 形状提交 ----------

  const commitShape = useCallback((shape: AnnotShape) => {
    const s = useAnnotateStore.getState()
    if (shape.label && !s.classes.includes(shape.label)) void s.addClassQuiet(shape.label)
    s.addShape(shape)
  }, [])

  /** 几何完成后：有默认类别直接提交；无默认类别保留草稿并在光标处选标签 */
  const finishDraft = useCallback((clientX: number, clientY: number) => {
    const draft = draftRef.current
    if (!draft) return
    const shape = finalizeDraft(draft, viewRef.current.scale)
    if (!shape) {
      draftRef.current = null
      pushMeta()
      return
    }
    const s = useAnnotateStore.getState()
    if (s.activeLabel) {
      draftRef.current = null
      commitShape({ ...shape, label: s.activeLabel })
      pushMeta()
      return
    }
    const frozen: Draft = draft.kind === 'polygon' ? { ...draft, closed: true } : draft
    draftRef.current = frozen
    pendingLabelDraftRef.current = frozen
    pushMeta()
    const path = s.currentPath
    void openLabelDialog({ x: clientX, y: clientY, mode: 'create' }).then((res) => {
      if (pendingLabelDraftRef.current !== frozen) return
      pendingLabelDraftRef.current = null
      const st = useAnnotateStore.getState()
      if (st.currentPath !== path) {
        if (draftRef.current === frozen) draftRef.current = null
        pushMeta()
        return
      }
      if (draftRef.current === frozen) draftRef.current = null
      if (res?.label) commitShape({ ...shape, label: res.label })
      pushMeta()
    })
  }, [commitShape, pushMeta])

  const openPointPicker = useCallback((pt: [number, number], clientX: number, clientY: number) => {
    const s = useAnnotateStore.getState()
    const path = s.currentPath
    if (s.activeLabel) {
      commitShape({
        label: s.activeLabel,
        shape_type: 'point',
        points: [pt],
        group_id: null, flags: {}, description: null,
      })
      return
    }
    void openLabelDialog({ x: clientX, y: clientY, mode: 'create' }).then((res) => {
      if (!res?.label) return
      const st = useAnnotateStore.getState()
      if (st.currentPath !== path) return
      commitShape({
        label: res.label,
        shape_type: 'point',
        points: [pt],
        group_id: null, flags: {}, description: null,
      })
    })
  }, [commitShape])

  const startDraftAt = useCallback((label: string, pt: [number, number], x: number, y: number) => {
    const s = useAnnotateStore.getState()
    const t = s.tool
    let draft: Draft | null = null
    if (t === 'rect') draft = startRectDraft(label, pt)
    else if (t === 'circle') draft = startCircleDraft(label, pt)
    else if (t === 'line') draft = startLineDraft(label, pt)
    else if (t === 'polygon') draft = startPolygonDraft(label, pt)
    else if (t === 'point') {
      openPointPicker(pt, x, y)
      return
    }
    if (!draft) return
    draftRef.current = draft
    pushMeta()
  }, [openPointPicker, pushMeta])

  // ---------- 顶点/边编辑 ----------

  const insertVertexOnEdge = useCallback((hit: { shape: number; edge: number },
    at: [number, number] | null) => {
    const s = useAnnotateStore.getState()
    const shape = s.shapes[hit.shape]
    if (!shape || !canAddPointOn(shape)) return
    const pts = shape.points ?? []
    const a = pts[hit.edge]
    const b = pts[(hit.edge + 1) % pts.length]
    if (!a || !b) return
    const point: [number, number] = at ?? [
      Math.round(((a[0] + b[0]) / 2) * 100) / 100,
      Math.round(((a[1] + b[1]) / 2) * 100) / 100,
    ]
    const next: AnnotShape = {
      ...JSON.parse(JSON.stringify(shape)) as AnnotShape,
      points: [...pts.slice(0, hit.edge + 1), point, ...pts.slice(hit.edge + 1)],
    }
    s.pushHistory()
    const shapes = s.shapes.slice()
    shapes[hit.shape] = next
    s.commitShapes(shapes)
  }, [])

  const removeVertex = useCallback((shapeIdx: number, vertexIdx: number) => {
    const s = useAnnotateStore.getState()
    const shape = s.shapes[shapeIdx]
    if (!shape) return false
    const pts = shape.points ?? []
    if (pts.length <= minPointsOf(shape)) return false
    const next: AnnotShape = {
      ...JSON.parse(JSON.stringify(shape)) as AnnotShape,
      points: pts.filter((_, i) => i !== vertexIdx),
    }
    s.pushHistory()
    const shapes = s.shapes.slice()
    shapes[shapeIdx] = next
    s.commitShapes(shapes)
    selectedVertexRef.current = null
    return true
  }, [])

  // ---------- 指针事件 ----------

  const onPointerDown = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    const renderer = rendererRef.current
    const s = useAnnotateStore.getState()
    if (!s.image) return
    if (isLabelDialogOpen()) return
    lastClientRef.current = { x: e.clientX, y: e.clientY }
    const prevHover = hoverRef.current
    if (prevHover.shape >= 0 || prevHover.vertex !== null || prevHover.edge !== null) {
      hoverRef.current = { shape: -1, vertex: null, edge: null }
      pushMeta()
    }
    const { sx, sy } = stagePoint(e)
    const img = screenToImage(viewRef.current, sx, sy)

    if (e.button === 1 || (e.button === 0 && e.shiftKey && !e.altKey)) {
      interactionRef.current = { mode: 'pan', px: e.clientX, py: e.clientY, emptyClick: false }
      e.currentTarget.setPointerCapture(e.pointerId)
      renderer?.markInteraction()
      return
    }
    if (e.button !== 0 && e.button !== 2) return

    const t = s.tool
    if (t === 'ai') {
      if (e.button === 0) {
        aiAssist.pointerDown(img, {
          altKey: e.altKey, ctrlKey: e.ctrlKey || e.metaKey,
          clientX: e.clientX, clientY: e.clientY,
        })
      }
      return
    }
    if (t === 'brush') {
      const clamped = clampToImage(img.x, img.y, s.image.width, s.image.height)
      const pt: [number, number] = [round2(clamped[0]), round2(clamped[1])]
      const erasing = e.button === 2
      brushRef.current = { points: [pt], width: s.brushWidth, erasing }
      brushCursorRef.current = { x: img.x, y: img.y }
      interactionRef.current = { mode: 'brush', erasing, moved: false }
      e.currentTarget.setPointerCapture(e.pointerId)
      renderer?.markInteraction()
      pushMeta()
      return
    }
    if (e.button !== 0) return
    if (t === 'rect' || t === 'circle' || t === 'line' || t === 'polygon' || t === 'point') {
      const iw = s.image.width
      const ih = s.image.height
      if (!draftRef.current) {
        // 仅允许在图内起笔：图外点击忽略（不弹出标签选择、不创建草稿）
        if (!inImage(img.x, img.y, iw, ih)) return
        const pt: [number, number] = [round2(img.x), round2(img.y)]
        startDraftAt(s.activeLabel ?? '', pt, e.clientX, e.clientY)
        return
      }
      const draft = draftRef.current
      const clamped = clampToImage(img.x, img.y, iw, ih)
      const pt: [number, number] = [round2(clamped[0]), round2(clamped[1])]
      if (draft.kind === 'polygon') {
        // 首点吸附闭合（屏幕像素容差）
        const first = draft.points[0]
        const eps = POLYGON_CLOSE_PX / Math.max(viewRef.current.scale, 1e-6)
        if (draft.points.length >= 3 && first
          && Math.hypot(first[0] - pt[0], first[1] - pt[1]) <= eps) {
          finishDraft(e.clientX, e.clientY)
          return
        }
        draftRef.current = addPolygonPoint(draft, pt, iw, ih)
        pushMeta()
        return
      }
      // 两段式第二次点击提交
      draftRef.current = updateDraftEnd(draft, pt, iw, ih)
      finishDraft(e.clientX, e.clientY)
      return
    }

    // select 工具：Alt+Shift 删点 > 顶点 > 边(Alt) > 形状 > 空白平移
    const visible = (i: number) => !s.hidden.includes(i)
    if (e.altKey && e.shiftKey) {
      const delHit = hitVertex(s.shapes, img.x, img.y, viewRef.current.scale, 10, visible)
      if (delHit) {
        if (removeVertex(delHit.shape, delHit.vertex)) {
          hoverRef.current = { shape: -1, vertex: null, edge: null }
          pushMeta()
        }
        return
      }
    }
    const vHit = hitVertex(s.shapes, img.x, img.y, viewRef.current.scale, 10, visible)
    if (vHit) {
      selectedVertexRef.current = vHit
      if (!s.selected.includes(vHit.shape)) s.selectOnly(vHit.shape)
      liveRef.current = { [vHit.shape]: s.shapes[vHit.shape] }
      interactionRef.current = { mode: 'vertex', shape: vHit.shape, vertex: vHit.vertex, moved: false }
      e.currentTarget.setPointerCapture(e.pointerId)
      renderer?.markInteraction()
      return
    }
    if (e.altKey) {
      const eHit = hitEdge(s.shapes, img.x, img.y, viewRef.current.scale, 10, visible)
      if (eHit) {
        insertVertexOnEdge(eHit, [img.x, img.y])
        return
      }
    }
    const sHit = hitShape(s.shapes, img.x, img.y, viewRef.current.scale, 6, visible)
    if (sHit >= 0) {
      let indices: number[]
      if (e.ctrlKey) {
        s.toggleSelect(sHit)
        indices = useAnnotateStore.getState().selected
        if (!indices.includes(sHit)) indices = [...indices, sHit]
      } else {
        if (!s.selected.includes(sHit)) s.selectOnly(sHit)
        indices = useAnnotateStore.getState().selected.slice()
        if (!indices.includes(sHit)) indices.push(sHit)
      }
      liveRef.current = {}
      for (const idx of indices) liveRef.current[idx] = useAnnotateStore.getState().shapes[idx]
      interactionRef.current = {
        mode: 'shape', indices,
        startImg: { x: img.x, y: img.y }, moved: false,
      }
      e.currentTarget.setPointerCapture(e.pointerId)
      renderer?.markInteraction()
      return
    }
    // 空白：左键平移；未移动则视为取消选择（对齐原版编辑态）
    if (e.ctrlKey) s.clearSelection()
    interactionRef.current = { mode: 'pan', px: e.clientX, py: e.clientY, emptyClick: true }
    e.currentTarget.setPointerCapture(e.pointerId)
    renderer?.markInteraction()
  }, [finishDraft, insertVertexOnEdge, pushMeta, removeVertex, rendererRef, stagePoint,
    startDraftAt, viewRef])

  const onPointerMove = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    const renderer = rendererRef.current
    const s = useAnnotateStore.getState()
    if (!s.image) return
    if (isLabelDialogOpen()) return
    const { sx, sy } = stagePoint(e)
    const img = screenToImage(viewRef.current, sx, sy)
    cursorImgRef.current = img
    const it = interactionRef.current

    if (it && it.mode === 'brush') {
      const cur = useAnnotateStore.getState()
      brushCursorRef.current = { x: img.x, y: img.y }
      if (cur.image && brushRef.current) {
        const clamped = clampToImage(img.x, img.y, cur.image.width, cur.image.height)
        const pt: [number, number] = [round2(clamped[0]), round2(clamped[1])]
        const pts = brushRef.current.points
        const last = pts[pts.length - 1]
        if (!last || last[0] !== pt[0] || last[1] !== pt[1]) {
          pts.push(pt)
          it.moved = true
          renderer?.markInteraction()
        }
      }
      pushMeta()
      pushCursorInfo()
      return
    }

    if (!it) {
      if (s.tool === 'ai') {
        aiAssist.pointerMove(img, { altKey: e.altKey, clientX: e.clientX, clientY: e.clientY })
        pushCursorInfo()
        return
      }
      if (s.tool === 'brush') {
        const prev = brushCursorRef.current
        if (!prev || prev.x !== img.x || prev.y !== img.y) {
          brushCursorRef.current = { x: img.x, y: img.y }
          pushMeta()
        }
        pushCursorInfo()
        return
      }
      // hover 检测 + 草稿跟随（仅 ref/rAF，不进 React 状态）
      const visible = (i: number) => !s.hidden.includes(i)
      const vHit = s.tool === 'select'
        ? hitVertex(s.shapes, img.x, img.y, viewRef.current.scale, 10, visible)
        : null
      const eHit = s.tool === 'select' && !vHit
        ? hitEdge(s.shapes, img.x, img.y, viewRef.current.scale, 10, visible)
        : null
      const sHit = s.tool === 'select' && !vHit
        ? hitShape(s.shapes, img.x, img.y, viewRef.current.scale, 6, visible)
        : -1
      let changed = false
      const prev = hoverRef.current
      const nextHover: HoverState = {
        shape: vHit ? vHit.shape : sHit,
        vertex: vHit,
        edge: eHit,
      }
      if (prev.shape !== nextHover.shape || prev.vertex?.shape !== nextHover.vertex?.shape
        || prev.vertex?.vertex !== nextHover.vertex?.vertex
        || prev.edge?.shape !== nextHover.edge?.shape || prev.edge?.edge !== nextHover.edge?.edge) {
        hoverRef.current = nextHover
        changed = true
      }
      if (draftRef.current) {
        draftRef.current = updateDraftEnd(
          draftRef.current, [img.x, img.y], s.image.width, s.image.height,
        )
        changed = true
      }
      if (changed) pushMeta()
      pushCursorInfo()
      return
    }

    if (it.mode === 'pan') {
      setView(panBy(viewRef.current, e.clientX - it.px, e.clientY - it.py), true)
      it.px = e.clientX
      it.py = e.clientY
      throttledZoomRef.current()
      pushCursorInfo()
      return
    }
    if (it.mode === 'vertex') {
      const base = s.shapes[it.shape]
      if (!base) return
      const [cx, cy] = clampToImage(img.x, img.y, s.image?.width ?? 1e9, s.image?.height ?? 1e9)
      const moved2: AnnotShape = {
        ...base,
        points: (base.points ?? []).map((p, i) => (
          i === it.vertex
            ? [round2(cx), round2(cy)]
            : p
        )),
      }
      liveRef.current = { [it.shape]: moved2 }
      it.moved = true
      hoverRef.current.vertex = { shape: it.shape, vertex: it.vertex }
      renderer?.markInteraction()
      pushMeta()
      pushCursorInfo()
      return
    }
    if (it.mode === 'shape') {
      const dx = img.x - it.startImg.x
      const dy = img.y - it.startImg.y
      const live: Record<number, AnnotShape> = {}
      for (const idx of it.indices) {
        const base = s.shapes[idx]
        if (!base) continue
        live[idx] = {
          ...base,
          points: (base.points ?? []).map((p) => [
            round2(p[0] + dx),
            round2(p[1] + dy),
          ]),
        }
      }
      liveRef.current = live
      it.moved = true
      renderer?.markInteraction()
      pushMeta()
      pushCursorInfo()
    }
  }, [pushCursorInfo, pushMeta, rendererRef, setView, stagePoint, viewRef])

  const endInteraction = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    const s = useAnnotateStore.getState()
    const it = interactionRef.current
    interactionRef.current = null
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId)
    }
    if (it && it.mode === 'brush') {
      const stroke = brushRef.current
      brushRef.current = null
      if (stroke) {
        void applyBrushStroke({
          points: stroke.points.map((p) => [p[0], p[1]]),
          width: stroke.width,
          erasing: stroke.erasing,
          clientX: e.clientX,
          clientY: e.clientY,
        })
      }
      pushMeta()
      return
    }
    // 松开后清除 hover 残留（下一次指针移动重新计算，避免顶点滞留 hover 白色态）
    const prevHover = hoverRef.current
    const hadHover = prevHover.shape >= 0 || prevHover.vertex !== null || prevHover.edge !== null
    hoverRef.current = { shape: -1, vertex: null, edge: null }
    if (!it) {
      if (hadHover) pushMeta()
      return
    }
    if (it.mode === 'pan') {
      if (it.emptyClick && useAnnotateStore.getState().tool === 'select') {
        useAnnotateStore.getState().clearSelection()
      }
      pushMeta()
      return
    }
    if (!it.moved) {
      liveRef.current = {}
      pushMeta()
      return
    }
    // 松手提交：当前 store 仍是改动前状态 → 先压历史再写实时结果
    s.pushHistory()
    const shapes = s.shapes.slice()
    for (const [idxStr, shape] of Object.entries(liveRef.current)) {
      shapes[Number(idxStr)] = shape
    }
    liveRef.current = {}
    s.commitShapes(shapes)
    pushMeta()
  }, [pushMeta])

  const onPointerUp = useCallback(endInteraction, [endInteraction])

  const onPointerCancel = useCallback(() => {
    interactionRef.current = null
    liveRef.current = {}
    brushRef.current = null
    pushMeta()
  }, [pushMeta])

  const onPointerLeave = useCallback(() => {
    cursorImgRef.current = null
    hoverRef.current = { shape: -1, vertex: null, edge: null }
    brushCursorRef.current = null
    aiAssist.pointerLeave()
    const s = useAnnotateStore.getState()
    s.setCursorInfo(null, '')
    pushMeta()
  }, [pushMeta])

  const onDoubleClick = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    const st = useAnnotateStore.getState()
    if (st.tool === 'ai') {
      e.preventDefault()
      aiAssist.finalize(false)
      return
    }
    const draft = draftRef.current
    if (!draft || draft.kind !== 'polygon') return
    finishDraft(e.clientX, e.clientY)
  }, [finishDraft])

  const onContextMenu = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    e.preventDefault()
    if (isLabelDialogOpen()) return
    const st = useAnnotateStore.getState()
    if (st.tool === 'ai') {
      aiAssist.rightClick()
      return
    }
    if (st.tool === 'brush') return
    const draft = draftRef.current
    if (!draft) {
      if (st.tool !== 'select') st.setTool('select')
      return
    }
    if (draft.kind === 'polygon') {
      draftRef.current = undoLastPolygonPoint(draft)
    } else {
      draftRef.current = null
    }
    if (!draftRef.current) {
      useAnnotateStore.getState().setTool('select')
    }
    pushMeta()
  }, [pushMeta])

  // ---------- 滚轮缩放（原生非被动监听，锚点缩放） ----------

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      if (!useAnnotateStore.getState().image || isLabelDialogOpen()) return
      e.preventDefault()
      const h = hoverRef.current
      if (h.shape >= 0 || h.vertex !== null || h.edge !== null) {
        hoverRef.current = { shape: -1, vertex: null, edge: null }
        pushMeta()
      }
      const rect = el.getBoundingClientRect()
      const mx = e.clientX - rect.left
      const my = e.clientY - rect.top
      const factor = e.deltaY < 0 ? ZOOM_STEP_IN : ZOOM_STEP_OUT
      setView(zoomAt(viewRef.current, mx, my, factor), true)
      throttledZoomRef.current()
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [pushMeta, setView, viewRef, wrapRef])

  // ---------- 画布命令（键盘委托）：Esc / 删点 / 边插点 ----------

  useEffect(() => {
    const onCmd = (ev: Event) => {
      const type = (ev as CustomEvent<{ type: string }>).detail?.type
      const ce = ev as CustomEvent
      if (type === 'escape') {
        const st = useAnnotateStore.getState()
        if (st.tool === 'ai') {
          aiAssist.cancel()
          ce.preventDefault()
          return
        }
        if (brushRef.current) {
          brushRef.current = null
          interactionRef.current = null
          pushMeta()
          ce.preventDefault()
          return
        }
        if (draftRef.current) {
          draftRef.current = null
          pendingLabelDraftRef.current = null
          pushMeta()
          ce.preventDefault()
          return
        }
        if (selectedVertexRef.current) {
          selectedVertexRef.current = null
          pushMeta()
          ce.preventDefault()
        }
        return
      }
      if (type === 'remove-point') {
        const sel = selectedVertexRef.current
        if (sel && removeVertex(sel.shape, sel.vertex)) ce.preventDefault()
        return
      }
      if (type === 'insert-edge-point') {
        const edge = hoverRef.current.edge
        if (!edge) return
        const cur = cursorImgRef.current
        insertVertexOnEdge(edge, cur ? [cur.x, cur.y] : null)
        ce.preventDefault()
      }
    }
    window.addEventListener('xccv-annot-cmd', onCmd)
    return () => window.removeEventListener('xccv-annot-cmd', onCmd)
  }, [insertVertexOnEdge, pushMeta, removeVertex])

  // 工具切换：清草稿与残留 hover（绘制模式不再保留选择态高亮）
  useEffect(() => {
    aiAssist.setActive(tool === 'ai')
    if (tool !== 'brush') {
      brushRef.current = null
      brushCursorRef.current = null
      if (interactionRef.current?.mode === 'brush') interactionRef.current = null
    }
    const h = hoverRef.current
    if (h.shape >= 0 || h.vertex !== null || h.edge !== null) {
      hoverRef.current = { shape: -1, vertex: null, edge: null }
      pushMeta()
    }
    if (tool !== 'rect' && tool !== 'circle' && tool !== 'line' && tool !== 'polygon') {
      if (draftRef.current) {
        draftRef.current = null
        pendingLabelDraftRef.current = null
        pushMeta()
      }
    }
  }, [tool, pushMeta])

  return {
    onPointerDown, onPointerMove, onPointerUp, onPointerCancel,
    onPointerLeave, onDoubleClick, onContextMenu, pushMeta,
  }
}
