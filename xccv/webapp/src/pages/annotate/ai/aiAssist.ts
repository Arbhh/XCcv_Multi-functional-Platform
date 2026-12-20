/**
 * SAM point-prompt assist controller (AI polygon tool).
 * Plain SAM positive/negative prompt convention (no anchor-weight expansion):
 * left click = positive point, Alt+Left = negative point, Right click = undo
 * the last anchor. A click stays pending for 250ms so a double click (same
 * spot) or Ctrl+Left / Enter finishes the extraction. Until confirmed the
 * result is an uncommitted pending shape; decode failures surface in the AI
 * banner and unlock the interaction for another attempt.
 */
import { annotateApi } from '../../../bridge/api'
import { getAnnotPrefs } from '../../../app/preferences'
import type { AnnotShape } from '../../../bridge/contracts'
import { useAnnotateStore } from '../store'
import { openLabelDialog } from '../dialog/labelDialogHost'

export interface AiAnchor {
  x: number
  y: number
  label: number
}

export interface AiOverlay {
  anchors: AiAnchor[]
  pending: AiAnchor | null
  hover: { x: number; y: number; label: number } | null
  polygons: number[][][]
}

interface PendingClick extends AiAnchor {
  at: number
  cx: number
  cy: number
}

type DecodeKind = 'refine' | 'hover' | 'finalize'

const PENDING_CLICK_MS = 250
const DOUBLE_CLICK_PX = 10
const CACHE_LIMIT = 48

function round2(v: number): number {
  return Math.round(v * 100) / 100
}

function errText(err: unknown): string {
  return String((err as Error)?.message ?? err)
}

function decodePolygons(res: { polygon?: number[][]; polygons?: number[][][] }): number[][][] {
  if (res.polygons && res.polygons.length) return res.polygons
  if (res.polygon && res.polygon.length) return [res.polygon]
  return []
}

class AiAssistController {
  private anchors: AiAnchor[] = []
  private pending: PendingClick | null = null
  private pendingTimer = 0
  private hover: { x: number; y: number; label: number } | null = null
  private previewPolygons: number[][][] = []
  private overlay: AiOverlay = { anchors: [], pending: null, hover: null, polygons: [] }
  private listeners = new Set<() => void>()
  private cache = new Map<string, number[][][]>()
  private token = ''
  private tokenKey = ''
  private encodeKey = ''
  private encodePromise: Promise<string | null> | null = null
  private imagePath = ''
  private gen = 0
  private decodeSeq = 0
  private anchorBusy = false
  private queuedDecode: { prompts: AiAnchor[]; kind: DecodeKind } | null = null
  private hoverBusy = false
  private lastHoverAt = 0
  private finalizeKey: string | null = null
  private labelPending = false
  private lastClient = { x: 0, y: 0 }
  private active = false

  subscribe(cb: () => void): () => void {
    this.listeners.add(cb)
    return () => this.listeners.delete(cb)
  }

  private emitOverlay(): void {
    this.overlay = {
      anchors: this.anchors.map((a) => ({ ...a })),
      pending: this.pending
        ? { x: this.pending.x, y: this.pending.y, label: this.pending.label }
        : null,
      hover: this.hover ? { ...this.hover } : null,
      polygons: this.previewPolygons.map((poly) => poly.map((pt) => [pt[0], pt[1]])),
    }
    for (const cb of this.listeners) cb()
    this.syncUi()
  }

  private syncUi(): void {
    const s = useAnnotateStore.getState()
    const next = {
      active: this.active,
      anchorCount: this.anchors.length,
      pending: this.pending !== null,
      hasPreview: this.previewPolygons.length > 0,
      busy: this.anchorBusy || this.encodePromise !== null || this.finalizeKey !== null,
      labelPending: this.labelPending,
    }
    const cur = s.aiUi
    if (cur.active === next.active && cur.anchorCount === next.anchorCount
      && cur.pending === next.pending && cur.hasPreview === next.hasPreview
      && cur.busy === next.busy && cur.labelPending === next.labelPending) return
    s.patchAiUi(next)
  }

  getOverlay(): AiOverlay {
    return this.overlay
  }

  isActive(): boolean {
    return this.active
  }

  setActive(active: boolean): void {
    if (active === this.active) return
    this.active = active
    if (!active) {
      this.decodeSeq += 1
      this.clearPending()
      this.anchors = []
      this.hover = null
      this.previewPolygons = []
      this.finalizeKey = null
      this.labelPending = false
      this.queuedDecode = null
      this.anchorBusy = false
      useAnnotateStore.getState().setAiBanner(null)
    }
    this.emitOverlay()
    if (active) void this.ensureEncoded()
  }

  onImageChanged(path: string): void {
    if (path === this.imagePath) return
    this.imagePath = path
    this.gen += 1
    this.token = ''
    this.tokenKey = ''
    this.encodeKey = ''
    this.encodePromise = null
    this.cache.clear()
    this.decodeSeq += 1
    this.anchorBusy = false
    this.hoverBusy = false
    this.clearPending()
    this.anchors = []
    this.hover = null
    this.previewPolygons = []
    this.finalizeKey = null
    this.queuedDecode = null
    this.labelPending = false
    useAnnotateStore.getState().setAiBanner(null)
    this.emitOverlay()
  }

  async loadModels(): Promise<void> {
    try {
      const res = await annotateApi.samModels()
      useAnnotateStore.getState().setSamInfo(res.models ?? [], res.backend ?? '')
    } catch {
      // bridge unavailable: model list stays empty, encode reports its own error
    }
  }

  private effectiveModel(): string {
    const wanted = getAnnotPrefs().ai.model
    const models = useAnnotateStore.getState().samModels
    if (wanted && (!models.length || models.some((m) => m.name === wanted))) return wanted
    const avail = models.find((m) => m.available) ?? models[0]
    return avail?.name ?? wanted
  }

  private desiredKey(): string {
    return `${this.imagePath}|${this.effectiveModel()}`
  }

  ensureEncoded(force = false): Promise<string | null> {
    const path = useAnnotateStore.getState().currentPath
    if (!path) return Promise.resolve(null)
    return (async () => {
      if (!useAnnotateStore.getState().samModels.length) await this.loadModels()
      const model = this.effectiveModel()
      const key = `${path}|${model}`
      if (!force && this.token && this.tokenKey === key) return this.token
      if (!force && this.encodePromise && this.encodeKey === key) return this.encodePromise
      // Switching model/image while a previous encode is still in flight: start
      // a fresh encode; stale results are dropped by the key check below.
      const gen = this.gen
      this.encodeKey = key
      useAnnotateStore.getState().setAiBanner({
        key: 'ai.banner.encoding', args: { model: model || '—' }, wait: true,
      })
      const p = (async () => {
        try {
          const res = await annotateApi.samEncode(path, model || undefined)
          if (gen !== this.gen || this.encodeKey !== key) return null
          this.token = res.token
          this.tokenKey = key
          useAnnotateStore.getState().setAiBanner(null)
          // 首次使用会补齐缺失权重：刷新档位可用性供设置页显示
          if (useAnnotateStore.getState().samModels
            .some((m) => m.name === model && !m.available)) {
            void this.loadModels()
          }
          this.emitOverlay()
          return res.token
        } catch (err) {
          if (gen !== this.gen || this.encodeKey !== key) return null
          this.token = ''
          this.tokenKey = ''
          useAnnotateStore.getState().setAiBanner({
            key: 'ai.banner.failed', args: { err: errText(err) }, wait: false,
          })
          this.emitOverlay()
          return null
        } finally {
          if (this.encodeKey === key) {
            this.encodeKey = ''
            this.encodePromise = null
          }
          this.syncUi()
        }
      })()
      this.encodePromise = p
      this.syncUi()
      return p
    })()
  }

  private promptsKey(prompts: AiAnchor[]): string {
    return `${this.gen}#${this.tokenKey}#${prompts
      .map((p) => `${Math.round(p.x * 10)},${Math.round(p.y * 10)},${p.label}`)
      .join(';')}`
  }

  private effectivePrompts(includePending = true): AiAnchor[] {
    const out = this.anchors.map((a) => ({ ...a }))
    if (includePending && this.pending) {
      out.push({ x: this.pending.x, y: this.pending.y, label: this.pending.label })
    }
    return out
  }

  private clearPending(): void {
    if (this.pendingTimer) {
      window.clearTimeout(this.pendingTimer)
      this.pendingTimer = 0
    }
    this.pending = null
  }

  private commitPending(): void {
    if (this.pendingTimer) {
      window.clearTimeout(this.pendingTimer)
      this.pendingTimer = 0
    }
    const p = this.pending
    this.pending = null
    if (!p) return
    this.anchors.push({ x: p.x, y: p.y, label: p.label })
  }

  private storeCache(key: string, polys: number[][][]): void {
    this.cache.delete(key)
    this.cache.set(key, polys)
    while (this.cache.size > CACHE_LIMIT) {
      const first = this.cache.keys().next().value as string | undefined
      if (first === undefined) break
      this.cache.delete(first)
    }
  }

  pointerDown(img: { x: number; y: number }, e: {
    altKey: boolean; ctrlKey: boolean; clientX: number; clientY: number
  }): void {
    if (!this.active) return
    const s = useAnnotateStore.getState()
    if (!s.image) return
    const x = Math.min(Math.max(img.x, 0), s.image.width - 1)
    const y = Math.min(Math.max(img.y, 0), s.image.height - 1)
    const label = e.altKey ? 0 : 1
    this.lastClient = { x: e.clientX, y: e.clientY }
    this.hover = null
    if (e.ctrlKey) {
      this.commitPending()
      this.anchors.push({ x, y, label })
      this.emitOverlay()
      this.requestFinalize()
      return
    }
    const now = performance.now()
    const pend = this.pending
    if (pend) {
      if (now - pend.at <= PENDING_CLICK_MS
        && Math.hypot(e.clientX - pend.cx, e.clientY - pend.cy) <= DOUBLE_CLICK_PX) {
        this.clearPending()
        this.emitOverlay()
        this.requestFinalize()
        return
      }
      this.commitPending()
    }
    this.pending = {
      x, y, label, at: now, cx: e.clientX, cy: e.clientY,
    }
    this.pendingTimer = window.setTimeout(() => {
      this.pendingTimer = 0
      if (!this.pending) return
      this.commitPending()
      this.emitOverlay()
    }, PENDING_CLICK_MS)
    this.emitOverlay()
    void this.decodePrompts(this.effectivePrompts(true), 'refine')
  }

  pointerMove(img: { x: number; y: number }, e: {
    altKey: boolean; clientX: number; clientY: number
  }): void {
    if (!this.active) return
    this.lastClient = { x: e.clientX, y: e.clientY }
    if (this.pending || this.labelPending || this.finalizeKey) return
    const prefs = getAnnotPrefs().ai
    if (!prefs.hover || !this.anchors.length || !this.token
      || this.tokenKey !== this.desiredKey()) return
    if (this.hoverBusy || this.anchorBusy) return
    const now = performance.now()
    if (now - this.lastHoverAt < Math.max(30, prefs.hover_ms)) return
    const s = useAnnotateStore.getState()
    if (!s.image) return
    const x = Math.min(Math.max(img.x, 0), s.image.width - 1)
    const y = Math.min(Math.max(img.y, 0), s.image.height - 1)
    this.lastHoverAt = now
    this.hover = { x, y, label: e.altKey ? 0 : 1 }
    const prompts = [...this.anchors, this.hover]
    const key = this.promptsKey(prompts)
    const cached = this.cache.get(key)
    if (cached) {
      this.previewPolygons = cached
      this.emitOverlay()
      return
    }
    this.emitOverlay()
    void this.hoverDecode(prompts, key)
  }

  pointerLeave(): void {
    if (!this.hover) return
    this.hover = null
    if (this.anchors.length && !this.pending && !this.finalizeKey) {
      const cached = this.cache.get(this.promptsKey(this.anchors))
      if (cached) this.previewPolygons = cached
    }
    this.emitOverlay()
  }

  rightClick(): void {
    if (!this.active) return
    const s = useAnnotateStore.getState()
    if (this.pending) {
      this.clearPending()
      this.emitOverlay()
      return
    }
    if (this.anchors.length) {
      this.anchors.pop()
      this.hover = null
      this.finalizeKey = null
      this.queuedDecode = null
      this.previewPolygons = []
      if (this.anchors.length) {
        const cached = this.cache.get(this.promptsKey(this.anchors))
        if (cached) this.previewPolygons = cached
        else void this.decodePrompts(this.anchors.map((a) => ({ ...a })), 'refine')
      }
      this.emitOverlay()
      return
    }
    s.setTool('select')
  }

  private requestFinalize(): void {
    if (this.finalizeKey || this.labelPending) return
    const prompts = this.anchors.map((a) => ({ ...a }))
    if (!prompts.length) return
    const key = this.promptsKey(prompts)
    this.finalizeKey = key
    this.hover = null
    this.emitOverlay()
    const cached = this.cache.get(key)
    if (cached) {
      this.finalizeKey = null
      void this.commitResult(cached)
      return
    }
    useAnnotateStore.getState().setAiBanner({ key: 'ai.banner.extracting', wait: true })
    void this.decodePrompts(prompts, 'finalize')
  }

  finalize(includePending: boolean): void {
    if (!this.active || this.finalizeKey || this.labelPending) return
    if (includePending) this.commitPending()
    else this.clearPending()
    if (!this.anchors.length) {
      this.emitOverlay()
      return
    }
    this.requestFinalize()
  }

  cancel(): void {
    if (!this.active && !this.anchors.length && !this.pending) return
    this.decodeSeq += 1
    this.anchorBusy = false
    this.hoverBusy = false
    this.clearPending()
    this.anchors = []
    this.hover = null
    this.previewPolygons = []
    this.finalizeKey = null
    this.queuedDecode = null
    this.labelPending = false
    useAnnotateStore.getState().setAiBanner(null)
    useAnnotateStore.getState().setTool('select')
    this.emitOverlay()
  }

  private async decodePrompts(prompts: AiAnchor[], kind: DecodeKind): Promise<void> {
    if (!this.active || !prompts.length) return
    const key = this.promptsKey(prompts)
    const cached = this.cache.get(key)
    if (cached) {
      this.deliver(key, kind, cached)
      return
    }
    if (kind === 'hover') return
    if (this.anchorBusy) {
      this.queuedDecode = { prompts: prompts.map((p) => ({ ...p })), kind }
      return
    }
    this.anchorBusy = true
    const seq = ++this.decodeSeq
    const gen = this.gen
    this.syncUi()
    try {
      if (!this.token || this.tokenKey !== this.desiredKey()) {
        const tok = await this.ensureEncoded()
        if (!tok || gen !== this.gen) {
          if (gen === this.gen && kind === 'finalize') this.finalizeKey = null
          return
        }
      }
      const params = getAnnotPrefs().ai
      const res = await annotateApi.samDecode({
        token: this.token,
        points: prompts.map((p) => [round2(p.x), round2(p.y)]),
        labels: prompts.map((p) => p.label),
        multimask: true,
        maxPoints: params.max_points,
        tolerance: params.tolerance,
        largestOnly: params.largest_only,
      })
      if (gen !== this.gen) return
      const polys = decodePolygons(res)
      this.storeCache(key, polys)
      if (kind === 'finalize') this.finalizeKey = null
      this.deliver(key, kind, polys)
    } catch (err) {
      if (gen === this.gen) {
        if (kind === 'finalize') this.finalizeKey = null
        useAnnotateStore.getState().setAiBanner({
          key: 'ai.banner.decodeFailed', args: { err: errText(err) }, wait: false,
        })
        this.emitOverlay()
      }
    } finally {
      if (seq === this.decodeSeq) {
        this.anchorBusy = false
        const queued = this.queuedDecode
        this.queuedDecode = null
        if (queued && gen === this.gen) void this.decodePrompts(queued.prompts, queued.kind)
        else this.syncUi()
      }
      this.syncUi()
    }
  }

  private async hoverDecode(prompts: AiAnchor[], key: string): Promise<void> {
    if (!this.token || this.hoverBusy || this.anchorBusy || this.finalizeKey) return
    this.hoverBusy = true
    const gen = this.gen
    const params = getAnnotPrefs().ai
    try {
      const res = await annotateApi.samDecode({
        token: this.token,
        points: prompts.map((p) => [round2(p.x), round2(p.y)]),
        labels: prompts.map((p) => p.label),
        multimask: true,
        maxPoints: params.max_points,
        tolerance: params.tolerance,
        largestOnly: params.largest_only,
      })
      if (gen !== this.gen) return
      const polys = decodePolygons(res)
      this.storeCache(key, polys)
      if (!this.pending && !this.finalizeKey && this.hover
        && key === this.promptsKey([...this.anchors, this.hover])) {
        this.previewPolygons = polys
        this.emitOverlay()
      }
    } catch {
      // hover preview failures stay silent; the next interaction reports errors
    } finally {
      this.hoverBusy = false
    }
  }

  private deliver(key: string, kind: DecodeKind, polys: number[][][]): void {
    if (!this.active) return
    if (kind === 'hover') {
      if (this.pending || this.finalizeKey || !this.hover || !this.anchors.length) return
      if (key !== this.promptsKey([...this.anchors, this.hover])) return
      this.previewPolygons = polys
      this.emitOverlay()
      return
    }
    if (kind === 'finalize') {
      if (key !== this.promptsKey(this.anchors)) return
      this.previewPolygons = polys
      this.emitOverlay()
      void this.commitResult(polys)
      return
    }
    if (key !== this.promptsKey(this.effectivePrompts(true))) return
    this.previewPolygons = polys
    this.emitOverlay()
  }

  private async commitResult(polys: number[][][]): Promise<void> {
    const st0 = useAnnotateStore.getState()
    const validPolys = polys.filter((poly) => Array.isArray(poly) && poly.length >= 3)
    if (!validPolys.length) {
      this.finalizeKey = null
      st0.setAiBanner({ key: 'ai.banner.empty', wait: false })
      this.emitOverlay()
      return
    }
    const pathAt = st0.currentPath
    const gen = this.gen
    let label = st0.activeLabel
    if (!label) {
      this.labelPending = true
      this.syncUi()
      const res = await openLabelDialog({
        x: this.lastClient.x, y: this.lastClient.y, mode: 'create',
      })
      if (gen !== this.gen || useAnnotateStore.getState().currentPath !== pathAt) return
      this.labelPending = false
      label = res?.label?.trim() || ''
      if (!label) {
        this.cancel()
        return
      }
    }
    if (!this.active) return
    const shapes: AnnotShape[] = validPolys.map((poly) => ({
      label: label as string,
      shape_type: 'polygon',
      points: poly.map((pt) => [round2(pt[0]), round2(pt[1])]),
      group_id: null,
      flags: {},
      description: null,
    }))
    const st = useAnnotateStore.getState()
    if (!st.classes.includes(label)) void st.addClassQuiet(label)
    st.addShapes(shapes)
    this.clearPending()
    this.anchors = []
    this.hover = null
    this.previewPolygons = []
    this.finalizeKey = null
    this.labelPending = false
    st.setAiBanner(null)
    this.emitOverlay()
  }
}

export const aiAssist = new AiAssistController()
