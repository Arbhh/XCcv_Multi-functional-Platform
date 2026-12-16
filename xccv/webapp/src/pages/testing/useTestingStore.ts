/** 测试平台标准页状态（模型 / 图片列表 / 阈值与显示开关 / 单图结果 / 批量）。 */
import { create } from 'zustand'
import { p } from '../../lib/punct'
import { projectApi, testingApi, type BatchStartArgs } from '../../bridge/api'
import type {
  BatchDoneEvent, ImageFile, ModelInfo, PredictionResult, ProjectDetail, ProjectSummary,
} from '../../bridge/contracts'

export const DEFAULT_CONF = 0.25
export const DEFAULT_IOU = 0.2
export const DEFAULT_SCORE = 3.0

/** 分数语义是否为置信度口径（其余按 1/conf−1 换算到分数轴） */
export function isConfLike(model: Pick<ModelInfo, 'score_semantics'> | null): boolean {
  return !model || (model.score_semantics?.key ?? 'conf') === 'conf'
}

export type ModelNotice =
  | { kind: 'error' | 'info'; text: string }
  /** 检出流程引用了模型没有的类别（文案键 + 参数，由界面层翻译） */
  | { kind: 'warn'; key: 'model.flowMismatch'; args: { classes: string } }

export interface BatchState {
  running: boolean
  done: number
  total: number
  name: string
}

interface TestingState {
  projects: ProjectSummary[]
  project: string
  projectDetail: ProjectDetail | null
  model: ModelInfo | null
  loadingModel: string
  notice: ModelNotice | null
  files: ImageFile[]
  root: string
  current: string | null
  conf: number
  iou: number
  /** 分数语义（非置信度）模型的分数阈值 */
  score: number
  tiled: boolean
  showLabels: boolean
  showMasks: boolean
  showArea: boolean
  classFilter: number | null
  prediction: PredictionResult | null
  predicting: boolean
  predictError: string | null
  batch: BatchState
  lastBatch: BatchDoneEvent | null

  loadProjects: () => Promise<void>
  selectProject: (name: string) => Promise<void>
  loadModel: (path: string) => Promise<ModelInfo>
  unloadModel: () => Promise<void>
  openFolder: (folder: string) => Promise<number>
  openImages: (paths: string[]) => void
  setCurrent: (path: string | null) => void
  setThresholds: (patch: Partial<Pick<TestingState, 'conf' | 'iou' | 'score' | 'tiled'>>) => void
  setDisplay: (patch: Partial<Pick<TestingState, 'showLabels' | 'showMasks' | 'showArea' | 'classFilter'>>) => void
  requestPredict: () => void
  acceptResult: (path: string, data?: PredictionResult, error?: string) => void
  startBatch: (args: BatchStartArgs) => Promise<void>
  cancelBatch: () => Promise<void>
  acceptBatchProgress: (done: number, total: number, name: string) => void
  acceptBatchDone: (event: BatchDoneEvent) => void
  acceptBatchFailed: (message: string) => void
}

export const effectiveConfOf = (s: Pick<TestingState, 'model' | 'conf' | 'score'>): number =>
  isConfLike(s.model) ? s.conf : 1 / (1 + Math.max(s.score, 1e-3))

export const useTestingStore = create<TestingState>()((set, get) => ({
  projects: [],
  project: '',
  projectDetail: null,
  model: null,
  loadingModel: '',
  notice: null,
  files: [],
  root: '',
  current: null,
  conf: DEFAULT_CONF,
  iou: DEFAULT_IOU,
  score: DEFAULT_SCORE,
  tiled: false,
  showLabels: true,
  showMasks: true,
  showArea: true,
  classFilter: null,
  prediction: null,
  predicting: false,
  predictError: null,
  batch: { running: false, done: 0, total: 0, name: '' },
  lastBatch: null,

  loadProjects: async () => {
    const { projects } = await projectApi.list()
    set({ projects })
  },

  selectProject: async (name) => {
    set({ project: name, projectDetail: null })
    if (!name) return
    try {
      set({ projectDetail: await projectApi.get(name) })
    } catch {
      // 项目记录损坏：提示由项目卡承担
    }
  },

  loadModel: async (path) => {
    const name = path.replace(/\\/g, '/').split('/').pop() ?? path
    set({ loadingModel: name, notice: null, prediction: null, predictError: null })
    try {
      const info = await testingApi.loadModel(path)
      set({
        model: info, loadingModel: '',
        // 阈值回默认（分数语义模型的滑条刻度随模型切换）
        conf: DEFAULT_CONF, iou: DEFAULT_IOU, score: DEFAULT_SCORE,
        classFilter: null, prediction: null, predicting: false,
        notice: info.flow.mismatch.length
          ? { kind: 'warn', key: 'model.flowMismatch', args: { classes: info.flow.mismatch.join(p('listSep')) } }
          : null,
      })
      return info
    } catch (err) {
      set({ loadingModel: '', notice: { kind: 'error', text: String((err as Error).message ?? err) } })
      throw err
    }
  },

  unloadModel: async () => {
    await testingApi.unloadModel()
    set({ model: null, prediction: null, predicting: false, classFilter: null, notice: null })
  },

  openFolder: async (folder) => {
    const { root, count, files } = await testingApi.listImages(folder)
    set({ files, root, current: files[0]?.path ?? null, prediction: null, predictError: null })
    return count
  },

  openImages: (paths) => {
    const files = paths.map((p) => {
      const norm = p.replace(/\\/g, '/')
      return { path: p, name: norm.slice(norm.lastIndexOf('/') + 1) || norm, rel_dir: '' }
    })
    set({ files, root: '', current: files[0]?.path ?? null, prediction: null, predictError: null })
  },

  setCurrent: (path) => set({ current: path, prediction: null, predictError: null }),

  setThresholds: (patch) => set(patch),
  setDisplay: (patch) => set(patch),

  requestPredict: () => {
    const st = get()
    if (!st.model || !st.current || st.loadingModel) return
    set({ predicting: true, predictError: null })
    const path = st.current
    testingApi.predict({ path, conf: effectiveConfOf(st), iou: st.iou, tiled: st.tiled })
      .catch((err: unknown) => set({ predicting: false, predictError: String((err as Error).message ?? err) }))
  },

  acceptResult: (path, data, error) => {
    const st = get()
    if (path !== st.current || !st.model) return   // 已切走的图片/已卸载
    set({ predicting: false, prediction: data ?? null, predictError: error ?? null })
  },

  startBatch: async (args) => {
    set({ batch: { running: true, done: 0, total: 0, name: '' }, lastBatch: null })
    try {
      await testingApi.batchStart(args)
    } catch (err) {
      set({
        batch: { running: false, done: 0, total: 0, name: '' },
        notice: { kind: 'error', text: String((err as Error).message ?? err) },
      })
      throw err
    }
  },

  cancelBatch: async () => {
    await testingApi.batchCancel()
  },

  acceptBatchProgress: (done, total, name) => set({ batch: { running: true, done, total, name } }),
  acceptBatchDone: (event) => set({ batch: { running: false, done: 0, total: 0, name: '' }, lastBatch: event }),
  acceptBatchFailed: (message) => set({
    batch: { running: false, done: 0, total: 0, name: '' },
    notice: { kind: 'error', text: message },
  }),
}))
