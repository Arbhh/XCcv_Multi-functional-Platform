/**
 * 标注平台状态：数据集 / 当前图 / 形状 / 多选 / 撤销栈（≥100 步）/ 工具 / 视口信息 / 保存与导航守卫。
 * 约定：
 * - activeLabel 允许为 null（对齐原版「不选类别」；绘制时弹标签对话框）；
 * - 颜色一律按类别（labelColor），store 不按形状序号取色；
 * - 几何修改入口先 pushHistory，撤销/重做恢复 shapes+hidden 快照；
 * - 图片间导航走 requestOpen：dirty 时自动保存（默认开）或弹守卫确认，禁止无声丢编辑。
 */
import { create } from 'zustand'
import i18next from 'i18next'
import { annotateApi, systemApi } from '../../bridge/api'
import type { AnnotFileEntry, AnnotShape, AnnoBatchResult, SamModelEntry } from '../../bridge/contracts'
import { getAnnotPrefs, setAnnotPrefs } from '../../app/preferences'
import { findMissedShapes, REVIEW_NMS_IOU, type ReviewSuspect } from './ai/review'

export type AnnotTool = 'select' | 'rect' | 'polygon' | 'circle' | 'line' | 'point' | 'brush' | 'ai'

export type TreeFilter = 'all' | 'labeled' | 'unlabeled'

export type ZoomMode = 'fit' | 'actual' | 'keepPrev'

export interface AnnotViewOpts {
  showLabels: boolean
  showFill: boolean
  grayscale: boolean
  brightness: number
  contrast: number
  zoomMode: ZoomMode
}

export interface AnnotSaveOutcome {
  ok: boolean
  bytes?: number
  error?: string
}

export interface HistoryEntry {
  shapes: AnnotShape[]
  hidden: number[]
}

export interface AnnotNotice {
  id: number
  text: string
  tone: 'info' | 'error'
}

export interface AnnotAiBanner {
  key?: string
  args?: Record<string, unknown>
  raw?: string
  wait: boolean
}

export interface AnnotAiUi {
  active: boolean
  anchorCount: number
  pending: boolean
  hasPreview: boolean
  busy: boolean
  labelPending: boolean
}

/** 批量预标注运行态（进度条与取消按钮数据源） */
export interface AnnotBatchRun {
  jobId: string
  done: number
  total: number
  name: string
}

const HISTORY_LIMIT = 100

// 目录列表请求序号：快速切换数据集时，迟到的旧目录响应按乱序丢弃
let loadListSeq = 0

function cloneShapes(shapes: AnnotShape[]): AnnotShape[] {
  return JSON.parse(JSON.stringify(shapes)) as AnnotShape[]
}

function errText(err: unknown): string {
  return String((err as Error)?.message ?? err)
}

function baseName(path: string): string {
  return path.split(/[\\/]/).pop() ?? path
}

function normalizeShapes(raw: unknown): AnnotShape[] {
  if (!Array.isArray(raw)) return []
  return raw.filter((s): s is AnnotShape => !!s && typeof s === 'object' && Array.isArray((s as AnnotShape).points))
}

function mergeLabelLists(base: string[], extra: string[]): string[] {
  const out = base.slice()
  for (const label of extra) {
    if (label && !out.includes(label)) out.push(label)
  }
  return out
}

interface AnnotateState {
  root: string
  files: AnnotFileEntry[]
  classes: string[]
  activeLabel: string | null
  currentPath: string | null
  image: { width: number; height: number; data_url: string } | null
  imageFlags: Record<string, unknown>
  imageOtherData: Record<string, unknown>
  shapes: AnnotShape[]
  shapesVersion: number
  selected: number[]
  hidden: number[]
  clipboard: AnnotShape[]
  past: HistoryEntry[]
  future: HistoryEntry[]
  tool: AnnotTool
  viewOpts: AnnotViewOpts
  treeFilter: TreeFilter
  treeSearch: string
  classFilter: string | null
  autoSave: boolean
  zoomPct: number
  cursor: { x: number; y: number } | null
  rgb: string
  dirty: boolean
  saving: boolean
  savedAt: number | null
  loading: boolean
  error: string | null
  fitRequest: number
  actualRequest: number
  widthRequest: number
  zoomInRequest: number
  zoomOutRequest: number
  guard: { path: string } | null
  brushWidth: number
  /** Brush-proposed polygons shown while the label picker is open */
  brushPending: AnnotShape[] | null
  settingsOpen: boolean
  notice: AnnotNotice | null
  aiBanner: AnnotAiBanner | null
  aiUi: AnnotAiUi
  samModels: SamModelEntry[]
  samBackend: string
  /** 批量预标注运行态；null=空闲 */
  batch: AnnotBatchRun | null
  batchDialogOpen: boolean
  /** AI 复核推理中 */
  reviewBusy: boolean
  /** AI 复核疑似漏标候选；null=关闭（画布叠加与结果面板同源） */
  reviewSuspects: ReviewSuspect[] | null

  setTool: (tool: AnnotTool) => void
  setBrushWidth: (width: number) => void
  setSettingsOpen: (open: boolean) => void
  setBatchDialogOpen: (open: boolean) => void
  startBatch: (weights: string, skipExisting: boolean) => Promise<void>
  cancelBatch: () => Promise<void>
  applyBatchProgress: (jobId: string | undefined, done: number, total: number, name: string) => void
  applyBatchDone: (result: AnnoBatchResult) => Promise<void>
  applyBatchFailed: (message: string) => void
  applyBatchCancelled: () => void
  runReview: () => Promise<void>
  acceptReview: (indices: number[]) => void
  closeReview: () => void
  showNotice: (text: string, tone?: 'info' | 'error') => void
  clearNotice: () => void
  setAiBanner: (banner: AnnotAiBanner | null) => void
  patchAiUi: (patch: Partial<AnnotAiUi>) => void
  setSamInfo: (models: SamModelEntry[], backend: string) => void
  addShapes: (items: AnnotShape[]) => void
  setActiveLabel: (label: string | null) => void
  setTreeFilter: (filter: TreeFilter) => void
  setTreeSearch: (search: string) => void
  setClassFilter: (label: string | null) => void
  setViewOpts: (patch: Partial<AnnotViewOpts>) => void
  setAutoSave: (on: boolean) => void
  setZoomInfo: (pct: number) => void
  setCursorInfo: (cursor: { x: number; y: number } | null, rgb: string) => void
  selectOnly: (index: number | null) => void
  toggleSelect: (index: number) => void
  clearSelection: () => void
  requestFit: () => void
  requestActual: () => void
  requestWidth: () => void
  requestZoomIn: () => void
  requestZoomOut: () => void
  setError: (message: string | null) => void

  pushHistory: () => void
  undo: () => void
  redo: () => void
  addShape: (shape: AnnotShape) => void
  commitShapes: (shapes: AnnotShape[]) => void
  replaceShape: (index: number, shape: AnnotShape) => void
  deleteShapes: (indices: number[]) => void
  reorderShape: (from: number, to: number) => void
  copySelection: () => boolean
  paste: () => void
  duplicateSelection: () => void
  toggleHidden: (index: number) => void
  toggleAllVisibility: () => void

  loadList: (root: string) => Promise<void>
  pickRoot: () => Promise<void>
  requestOpen: (path: string) => Promise<boolean>
  openFile: (path: string) => Promise<boolean>
  openNext: (copyShapes: boolean) => Promise<void>
  openPrev: (copyShapes: boolean) => Promise<void>
  saveCurrent: () => Promise<AnnotSaveOutcome>
  applySavedEvent: (path: string, labeled: boolean) => void
  addClass: (name: string) => Promise<'added' | 'exists' | 'empty' | 'error'>
  addClassQuiet: (name: string) => Promise<'added' | 'exists' | 'empty' | 'error'>
  removeClass: (name: string) => Promise<'removed' | 'error'>
  renameClass: (oldName: string, newName: string) => Promise<'renamed' | 'exists' | 'empty' | 'error'>
  guardAccept: () => Promise<void>
  guardDiscard: () => Promise<void>
  guardCancel: () => void
}

let openSeq = 0
let noticeSeq = 0
let noticeTimer = 0

export const useAnnotateStore = create<AnnotateState>((set, get) => ({
  root: '',
  files: [],
  classes: [],
  activeLabel: null,
  currentPath: null,
  image: null,
  imageFlags: {},
  imageOtherData: {},
  shapes: [],
  shapesVersion: 0,
  selected: [],
  hidden: [],
  clipboard: [],
  past: [],
  future: [],
  tool: 'select',
  viewOpts: {
    showLabels: true, showFill: true, grayscale: false,
    brightness: 1, contrast: 1, zoomMode: 'fit',
  },
  treeFilter: 'all',
  treeSearch: '',
  classFilter: null,
  autoSave: true,
  zoomPct: 0,
  cursor: null,
  rgb: '',
  dirty: false,
  saving: false,
  savedAt: null,
  loading: false,
  error: null,
  fitRequest: 0,
  actualRequest: 0,
  widthRequest: 0,
  zoomInRequest: 0,
  zoomOutRequest: 0,
  guard: null,
  brushWidth: 24,
  brushPending: null,
  settingsOpen: false,
  notice: null,
  aiBanner: null,
  aiUi: {
    active: false, anchorCount: 0, pending: false,
    hasPreview: false, busy: false, labelPending: false,
  },
  samModels: [],
  samBackend: '',
  batch: null,
  batchDialogOpen: false,
  reviewBusy: false,
  reviewSuspects: null,

  setTool: (tool) => set({ tool }),
  setBrushWidth: (width) => set({ brushWidth: Math.min(256, Math.max(2, Math.round(width))) }),
  setSettingsOpen: (settingsOpen) => set({ settingsOpen }),
  showNotice: (text, tone = 'info') => {
    const id = ++noticeSeq
    set({ notice: { id, text, tone } })
    if (noticeTimer) window.clearTimeout(noticeTimer)
    noticeTimer = window.setTimeout(() => {
      if (get().notice?.id === id) set({ notice: null })
    }, 3200)
  },
  clearNotice: () => set({ notice: null }),
  setAiBanner: (aiBanner) => set({ aiBanner }),
  patchAiUi: (patch) => set((s) => ({ aiUi: { ...s.aiUi, ...patch } })),
  setSamInfo: (samModels, samBackend) => set({ samModels, samBackend }),

  // ---------- 批量预标注（anno.batch_* 桥命令 + 进度事件） ----------
  setBatchDialogOpen: (batchDialogOpen) => set({ batchDialogOpen }),

  startBatch: async (weights, skipExisting) => {
    const s = get()
    if (!s.root) {
      s.showNotice(i18next.t('annotate:batch.noRoot'), 'error')
      return
    }
    if (!weights) {
      s.showNotice(i18next.t('annotate:batch.noWeights'), 'error')
      return
    }
    // 批量会为图片写 sidecar：先把当前图的未保存编辑落盘，避免互相覆盖；
    // 保存失败即中止批量（旧缺陷忽略返回值，批量覆盖失败时未落盘的编辑）
    if (s.dirty && s.currentPath) {
      const saveRes = await s.saveCurrent()
      if (!saveRes.ok) {
        s.showNotice(i18next.t('annotate:batch.saveFailed', { err: saveRes.error }), 'error')
        return
      }
    }
    try {
      const res = await annotateApi.batchStart({ folder: s.root, weights, skipExisting })
      set({ batchDialogOpen: false, batch: { jobId: res.job_id, done: 0, total: 0, name: '' } })
    } catch (err) {
      get().showNotice(i18next.t('annotate:batch.failed', { err: errText(err) }), 'error')
    }
  },

  cancelBatch: async () => {
    try {
      await annotateApi.batchCancel()
    } catch {
      // 取消失败不阻塞：后端任务结束时会照常发 done/failed 事件
    }
  },

  applyBatchProgress: (jobId, done, total, name) => set((s) => {
    if (s.batch && jobId && s.batch.jobId !== jobId) return {}
    return { batch: { jobId: jobId ?? s.batch?.jobId ?? '', done, total, name } }
  }),

  applyBatchDone: async (result) => {
    set({ batch: null })
    get().showNotice(i18next.t('annotate:batch.done', {
      total: result.total ?? 0,
      annotated: result.annotated ?? 0,
      skipped: result.skipped ?? 0,
      failed: result.failed ?? 0,
    }), 'info')
    const cur = get().currentPath
    if (get().root) void get().loadList(get().root)
    // 批量为当前图新写了 sidecar：非脏时重开以显示批量结果
    const touched = Array.isArray(result.images)
      ? result.images.some((r) => r && !r.error && cur && r.image === baseName(cur))
      : (result.annotated ?? 0) > 0
    if (cur && !get().dirty && touched) await get().openFile(cur)
  },

  applyBatchFailed: (message) => {
    set({ batch: null })
    get().showNotice(i18next.t('annotate:batch.failed', { err: message }), 'error')
  },

  applyBatchCancelled: () => {
    set({ batch: null })
    get().showNotice(i18next.t('annotate:batch.cancelled'), 'info')
    if (get().root) void get().loadList(get().root)
  },

  // ---------- AI 复核（漏标检查：模型检出与现有标注不重叠即疑似漏标） ----------
  runReview: async () => {
    const s = get()
    if (!s.root || !s.currentPath || !s.image) {
      s.showNotice(i18next.t('annotate:review.noImage'), 'error')
      return
    }
    let weights = getAnnotPrefs().ai.review_weights || getAnnotPrefs().ai.smart_weights
    if (!weights) {
      try {
        const picked = await systemApi.pickFile('weights')
        if (!picked.path) return
        weights = picked.path
        setAnnotPrefs({ ai: { ...getAnnotPrefs().ai, review_weights: weights } })
      } catch (err) {
        get().showNotice(i18next.t('annotate:review.failed', { err: errText(err) }), 'error')
        return
      }
    }
    const pathAt = s.currentPath
    set({ reviewBusy: true })
    try {
      const res = await annotateApi.smartSingle({
        path: pathAt, weights,
        conf: getAnnotPrefs().ai.review_conf, iou: REVIEW_NMS_IOU,
      })
      const st = get()
      if (st.currentPath !== pathAt) return
      const suspects = findMissedShapes(res.shapes, st.shapes)
      set({ reviewSuspects: suspects.length ? suspects : null })
      if (!suspects.length) st.showNotice(i18next.t('annotate:review.none'), 'info')
    } catch (err) {
      const st = get()
      if (st.currentPath === pathAt) {
        st.showNotice(i18next.t('annotate:review.failed', { err: errText(err) }), 'error')
      }
    } finally {
      if (get().reviewBusy) set({ reviewBusy: false })
    }
  },

  acceptReview: (indices) => {
    const s = get()
    const suspects = s.reviewSuspects
    if (!suspects) return
    const shapes = indices
      .filter((i) => i >= 0 && i < suspects.length)
      .map((i) => cloneShapes([suspects[i].shape])[0])
    set({ reviewSuspects: null })
    if (!shapes.length) return
    const st = get()
    const labels = Array.from(new Set(shapes.map((sh) => sh.label).filter(Boolean)))
    for (const label of labels) {
      if (!st.classes.includes(label)) void st.addClassQuiet(label)
    }
    st.addShapes(shapes)
    st.showNotice(i18next.t('annotate:review.accepted', { n: shapes.length }), 'info')
  },

  closeReview: () => set({ reviewSuspects: null }),

  addShapes: (items) => set((s) => {
    if (!items.length) return {}
    const past = [...s.past, { shapes: cloneShapes(s.shapes), hidden: [...s.hidden] }]
    const start = s.shapes.length
    const shapes = [...s.shapes, ...items.map((it) => JSON.parse(JSON.stringify(it)) as AnnotShape)]
    return {
      past: past.length > HISTORY_LIMIT ? past.slice(past.length - HISTORY_LIMIT) : past,
      future: [],
      shapes,
      shapesVersion: s.shapesVersion + 1,
      selected: items.map((_, i) => start + i),
      dirty: true,
    }
  }),
  setActiveLabel: (activeLabel) => set({ activeLabel }),
  setTreeFilter: (treeFilter) => set({ treeFilter }),
  setTreeSearch: (treeSearch) => set({ treeSearch }),
  setClassFilter: (classFilter) => set({ classFilter }),
  setViewOpts: (patch) => set((s) => ({ viewOpts: { ...s.viewOpts, ...patch } })),
  setAutoSave: (autoSave) => set({ autoSave }),
  setZoomInfo: (zoomPct) => set((s) => (s.zoomPct === zoomPct ? {} : { zoomPct })),
  setCursorInfo: (cursor, rgb) => set({ cursor, rgb }),
  selectOnly: (index) => set({ selected: index === null ? [] : [index] }),
  toggleSelect: (index) => set((s) => ({
    selected: s.selected.includes(index)
      ? s.selected.filter((i) => i !== index)
      : [...s.selected, index].sort((a, b) => a - b),
  })),
  clearSelection: () => set({ selected: [] }),
  requestFit: () => set((s) => ({ fitRequest: s.fitRequest + 1 })),
  requestActual: () => set((s) => ({ actualRequest: s.actualRequest + 1 })),
  requestWidth: () => set((s) => ({ widthRequest: s.widthRequest + 1 })),
  requestZoomIn: () => set((s) => ({ zoomInRequest: s.zoomInRequest + 1 })),
  requestZoomOut: () => set((s) => ({ zoomOutRequest: s.zoomOutRequest + 1 })),
  setError: (error) => set({ error }),

  pushHistory: () => set((s) => {
    const entry: HistoryEntry = { shapes: cloneShapes(s.shapes), hidden: [...s.hidden] }
    const past = [...s.past, entry]
    return { past: past.length > HISTORY_LIMIT ? past.slice(past.length - HISTORY_LIMIT) : past, future: [] }
  }),

  undo: () => set((s) => {
    if (!s.past.length) return {}
    const prev = s.past[s.past.length - 1]
    const cur: HistoryEntry = { shapes: cloneShapes(s.shapes), hidden: [...s.hidden] }
    const shapes = cloneShapes(prev.shapes)
    return {
      past: s.past.slice(0, -1),
      future: [...s.future, cur],
      shapes,
      hidden: [...prev.hidden],
      shapesVersion: s.shapesVersion + 1,
      selected: s.selected.filter((i) => i < shapes.length),
      dirty: true,
    }
  }),

  redo: () => set((s) => {
    if (!s.future.length) return {}
    const next = s.future[s.future.length - 1]
    const cur: HistoryEntry = { shapes: cloneShapes(s.shapes), hidden: [...s.hidden] }
    const shapes = cloneShapes(next.shapes)
    return {
      future: s.future.slice(0, -1),
      past: [...s.past, cur],
      shapes,
      hidden: [...next.hidden],
      shapesVersion: s.shapesVersion + 1,
      selected: s.selected.filter((i) => i < shapes.length),
      dirty: true,
    }
  }),

  addShape: (shape) => set((s) => {
    const past = [...s.past, { shapes: cloneShapes(s.shapes), hidden: [...s.hidden] }]
    return {
      past: past.length > HISTORY_LIMIT ? past.slice(past.length - HISTORY_LIMIT) : past,
      future: [],
      shapes: [...s.shapes, shape],
      shapesVersion: s.shapesVersion + 1,
      selected: [s.shapes.length],
      dirty: true,
    }
  }),

  commitShapes: (shapes) => set((s) => ({
    shapes,
    shapesVersion: s.shapesVersion + 1,
    selected: s.selected.filter((i) => i < shapes.length),
    dirty: true,
  })),

  replaceShape: (index, shape) => set((s) => {
    if (index < 0 || index >= s.shapes.length) return {}
    const past = [...s.past, { shapes: cloneShapes(s.shapes), hidden: [...s.hidden] }]
    const shapes = s.shapes.slice()
    shapes[index] = shape
    return {
      past: past.length > HISTORY_LIMIT ? past.slice(past.length - HISTORY_LIMIT) : past,
      future: [],
      shapes,
      shapesVersion: s.shapesVersion + 1,
      dirty: true,
    }
  }),

  deleteShapes: (indices) => set((s) => {
    const valid = indices.filter((i) => i >= 0 && i < s.shapes.length)
    if (!valid.length) return {}
    const past = [...s.past, { shapes: cloneShapes(s.shapes), hidden: [...s.hidden] }]
    const drop = new Set(valid)
    const shapes = s.shapes.filter((_, i) => !drop.has(i))
    const remap = new Map<number, number>()
    let next = 0
    for (let i = 0; i < s.shapes.length; i++) {
      if (!drop.has(i)) remap.set(i, next++)
    }
    return {
      past: past.length > HISTORY_LIMIT ? past.slice(past.length - HISTORY_LIMIT) : past,
      future: [],
      shapes,
      hidden: s.hidden.filter((i) => !drop.has(i)).map((i) => remap.get(i)).filter(
        (v): v is number => v !== undefined,
      ),
      selected: [],
      shapesVersion: s.shapesVersion + 1,
      dirty: true,
    }
  }),

  reorderShape: (from, to) => set((s) => {
    if (from === to || from < 0 || to < 0 || from >= s.shapes.length || to >= s.shapes.length) return {}
    const past = [...s.past, { shapes: cloneShapes(s.shapes), hidden: [...s.hidden] }]
    const order = s.shapes.map((_, i) => i)
    const [moved] = order.splice(from, 1)
    order.splice(to, 0, moved)
    const remap = new Map<number, number>()
    order.forEach((oldIdx, newIdx) => remap.set(oldIdx, newIdx))
    const shapes = order.map((oldIdx) => s.shapes[oldIdx])
    const mapIdx = (i: number) => remap.get(i)
    return {
      past: past.length > HISTORY_LIMIT ? past.slice(past.length - HISTORY_LIMIT) : past,
      future: [],
      shapes,
      hidden: s.hidden.map(mapIdx).filter((v): v is number => v !== undefined),
      selected: s.selected.map(mapIdx).filter((v): v is number => v !== undefined),
      shapesVersion: s.shapesVersion + 1,
      dirty: true,
    }
  }),

  copySelection: () => {
    const s = get()
    const picked = s.selected.filter((i) => i >= 0 && i < s.shapes.length)
    if (!picked.length) return false
    set({ clipboard: picked.map((i) => JSON.parse(JSON.stringify(s.shapes[i])) as AnnotShape) })
    return true
  },

  paste: () => set((s) => {
    if (!s.clipboard.length) return {}
    const past = [...s.past, { shapes: cloneShapes(s.shapes), hidden: [...s.hidden] }]
    const offset = 8 / Math.max((s.zoomPct || 100) / 100, 0.01)
    const shapes = s.shapes.slice()
    const startIdx = shapes.length
    for (const shape of s.clipboard) {
      shapes.push({
        ...JSON.parse(JSON.stringify(shape)) as AnnotShape,
        points: (shape.points ?? []).map((p) => [p[0] + offset, p[1] + offset]),
      })
    }
    return {
      past: past.length > HISTORY_LIMIT ? past.slice(past.length - HISTORY_LIMIT) : past,
      future: [],
      shapes,
      shapesVersion: s.shapesVersion + 1,
      selected: shapes.map((_, i) => i).filter((i) => i >= startIdx),
      dirty: true,
    }
  }),

  duplicateSelection: () => {
    const s = get()
    if (!s.copySelection()) return
    get().paste()
  },

  toggleHidden: (index) => set((s) => ({
    hidden: s.hidden.includes(index)
      ? s.hidden.filter((i) => i !== index)
      : [...s.hidden, index],
    shapesVersion: s.shapesVersion + 1,
  })),

  toggleAllVisibility: () => set((s) => {
    const allHidden = s.hidden.length >= s.shapes.length && s.shapes.length > 0
    return { hidden: allHidden ? [] : s.shapes.map((_, i) => i), shapesVersion: s.shapesVersion + 1 }
  }),

  loadList: async (root) => {
    if (!root) return
    const seq = ++loadListSeq
    set({ loading: true, error: null })
    try {
      const res = await annotateApi.list(root)
      if (seq !== loadListSeq) return   // 乱序响应：迟到的旧目录列表不再覆盖新目录（旧缺陷无守卫）
      set((s) => {
        const classes = mergeLabelLists(res.classes, s.classes)
        const active = s.activeLabel && classes.includes(s.activeLabel) ? s.activeLabel : null
        return { root, files: res.files, classes, activeLabel: active, loading: false }
      })
    } catch (err) {
      if (seq !== loadListSeq) return
      set({ loading: false, error: String((err as Error)?.message ?? err) })
    }
  },

  pickRoot: async () => {
    try {
      const res = await systemApi.pickDir()
      if (res.path) await get().loadList(res.path)
    } catch (err) {
      set({ error: String((err as Error)?.message ?? err) })
    }
  },

  requestOpen: async (path) => {
    const s = get()
    // 同路径但图片未加载成功（上次打开失败）允许重试；已加载/加载中才早退
    if (!s.root || (path === s.currentPath && (s.image || s.loading))) return false
    if (s.dirty && s.currentPath) {
      if (s.autoSave) {
        const res = await get().saveCurrent()
        if (res.ok) {
          return await get().openFile(path)
        }
        // 自动保存失败：交由用户决定（守卫弹窗）
        set({ guard: { path } })
        return false
      }
      set({ guard: { path } })
      return false
    }
    return await get().openFile(path)
  },

  openFile: async (path) => {
    const { root } = get()
    if (!root) return false
    const seq = ++openSeq
    set({ currentPath: path, loading: true, error: null })
    try {
      const res = await annotateApi.open(root, path)
      if (seq !== openSeq) return false
      set((s) => {
        const classes = mergeLabelLists(res.classes, s.classes)
        const active = s.activeLabel && classes.includes(s.activeLabel) ? s.activeLabel : null
        return {
          image: { width: res.width, height: res.height, data_url: res.data_url },
          imageFlags: res.flags ?? {},
          imageOtherData: res.other_data ?? {},
          shapes: normalizeShapes(res.shapes),
          shapesVersion: s.shapesVersion + 1,
          classes,
          activeLabel: active,
          selected: [],
          hidden: [],
          past: [],
          future: [],
          dirty: false,
          savedAt: null,
          loading: false,
          classFilter: null,
          brushPending: null,
          reviewSuspects: null,
        }
      })
      if (res.corrupt) get().showNotice(i18next.t('annotate:notice.corrupt'), 'error')
      return true
    } catch (err) {
      if (seq !== openSeq) return false
      set({
        image: null, shapes: [], selected: [], loading: false,
        error: String((err as Error)?.message ?? err),
      })
      return false
    }
  },

  openNext: async (copyShapes) => {
    const { files, currentPath } = get()
    if (!files.length) return
    const idx = files.findIndex((f) => f.path === currentPath)
    const target = idx >= 0 ? files[Math.min(files.length - 1, idx + 1)] : files[0]
    if (!target || target.path === currentPath) return
    const carried = copyShapes ? cloneShapes(get().shapes) : null
    const ok = await get().requestOpen(target.path)
    if (carried && ok && get().currentPath === target.path) {
      get().pushHistory()
      set((s) => ({
        shapes: carried,
        shapesVersion: s.shapesVersion + 1,
        dirty: true,
      }))
    }
  },

  openPrev: async (copyShapes) => {
    const { files, currentPath } = get()
    if (!files.length) return
    const idx = files.findIndex((f) => f.path === currentPath)
    const target = idx >= 0 ? files[Math.max(0, idx - 1)] : files[0]
    if (!target || target.path === currentPath) return
    const carried = copyShapes ? cloneShapes(get().shapes) : null
    const ok = await get().requestOpen(target.path)
    if (carried && ok && get().currentPath === target.path) {
      get().pushHistory()
      set((s) => ({
        shapes: carried,
        shapesVersion: s.shapesVersion + 1,
        dirty: true,
      }))
    }
  },

  saveCurrent: async () => {
    const { root, currentPath, image, shapes, classes, imageFlags, imageOtherData, shapesVersion } = get()
    if (!root || !currentPath || !image) return { ok: false, error: '' }
    set({ saving: true })
    try {
      const res = await annotateApi.save(root, currentPath, shapes, classes,
        imageFlags, imageOtherData)
      set((s) => ({
        saving: false,
        // 保存窗口内的新编辑/切图不得被标为已存（旧缺陷无条件 dirty:false，
        // 保存期间的编辑在导航时丢失）
        dirty: (s.shapesVersion !== shapesVersion || s.currentPath !== currentPath)
          ? s.dirty
          : false,
        savedAt: res.mtime || Date.now() / 1000,
        classes: mergeLabelLists(res.classes, s.classes),
        files: s.files.map((f) => (f.path === currentPath
          ? { ...f, labeled: res.labeled !== false }
          : f)),
      }))
      return { ok: true, bytes: res.bytes }
    } catch (err) {
      set({ saving: false })
      return { ok: false, error: String((err as Error)?.message ?? err) }
    }
  },

  applySavedEvent: (path, labeled) => set((s) => ({
    files: s.files.map((f) => (f.path === path ? { ...f, labeled } : f)),
  })),

  addClass: async (name) => {
    const clean = name.trim()
    if (!clean) return 'empty'
    const { classes, root } = get()
    if (classes.includes(clean)) return 'exists'
    const next = [...classes, clean]
    set({ classes: next, activeLabel: clean })
    if (root) {
      try {
        const res = await annotateApi.classes(root, next)
        set((s) => ({ classes: res.classes.length ? mergeLabelLists(res.classes, s.classes) : s.classes }))
      } catch {
        // 类别同步失败不回滚本地列表（保存时会再次同步）
      }
    }
    return 'added'
  },

  addClassQuiet: async (name) => {
    const clean = name.trim()
    if (!clean) return 'empty'
    const { classes, root } = get()
    if (classes.includes(clean)) return 'exists'
    const next = [...classes, clean]
    set({ classes: next })
    if (root) {
      try {
        const res = await annotateApi.classes(root, next)
        set((s) => ({ classes: res.classes.length ? mergeLabelLists(res.classes, s.classes) : s.classes }))
      } catch {
        // 类别同步失败不回滚本地列表（保存时会再次同步）
      }
    }
    return 'added'
  },

  removeClass: async (name) => {
    const clean = name.trim()
    const { classes, shapes, hidden, root, activeLabel, classFilter } = get()
    if (!clean || !classes.includes(clean)) return 'removed'
    const nextClasses = classes.filter((c) => c !== clean)
    // 级联移除当前图使用该类别的形状，进撤销栈可回滚
    const keep: number[] = []
    const nextShapes = shapes.filter((s, i) => {
      if (s.label === clean) return false
      keep.push(i)
      return true
    })
    const remap = new Map<number, number>()
    keep.forEach((old, idx) => remap.set(old, idx))
    get().pushHistory()
    set((s) => ({
      classes: nextClasses,
      shapes: nextShapes,
      shapesVersion: s.shapesVersion + 1,
      hidden: hidden.map((i) => remap.get(i)).filter((i): i is number => i !== undefined),
      selected: s.selected.map((i) => remap.get(i)).filter((i): i is number => i !== undefined),
      activeLabel: activeLabel === clean ? null : activeLabel,
      classFilter: classFilter === clean ? null : classFilter,
      dirty: true,
    }))
    if (root) {
      try {
        const res = await annotateApi.classes(root, nextClasses)
        // 后端为权威：删除须以返回值落定，不并回本地旧列表
        set({ classes: res.classes })
      } catch {
        return 'error'
      }
    }
    return 'removed'
  },

  renameClass: async (oldName, newName) => {
    const from = oldName.trim()
    const to = newName.trim()
    const { classes, root } = get()
    if (!to) return 'empty'
    if (!classes.includes(from)) return 'error'
    if (from === to) return 'renamed'
    if (classes.includes(to)) return 'exists'
    const nextClasses = classes.map((c) => (c === from ? to : c))
    get().pushHistory()
    set((s) => ({
      classes: nextClasses,
      shapes: s.shapes.map((shape) => (shape.label === from ? { ...shape, label: to } : shape)),
      shapesVersion: s.shapesVersion + 1,
      activeLabel: s.activeLabel === from ? to : s.activeLabel,
      classFilter: s.classFilter === from ? to : s.classFilter,
      dirty: true,
    }))
    if (root) {
      try {
        const res = await annotateApi.classes(root, nextClasses)
        set({ classes: res.classes })
      } catch {
        return 'error'
      }
    }
    return 'renamed'
  },

  guardAccept: async () => {
    const { guard } = get()
    if (!guard) return
    const path = guard.path
    const res = await get().saveCurrent()
    if (!res.ok) {
      set({ guard: { path } })
      return
    }
    set({ guard: null })
    await get().openFile(path)
  },

  guardDiscard: async () => {
    const { guard } = get()
    if (!guard) return
    const path = guard.path
    set({ guard: null, dirty: false })
    await get().openFile(path)
  },

  guardCancel: () => set({ guard: null }),
}))
