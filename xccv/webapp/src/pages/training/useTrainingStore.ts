/** 训练平台页状态：项目列表、参数草稿、训练会话与历史记录缓存。 */
import { create } from 'zustand'
import { projectApi, trainingApi } from '../../bridge/api'
import { useBridgeEvent } from '../../bridge/react'
import type {
  ModelSpec, ProjectDetail, ProjectSummary, TrainEpochLogs,
} from '../../bridge/contracts'

/** 训练事件流订阅（协议 v1 → store）。挂载于列表窗/项目窗页面顶层，
 * 页签切换不丢事件（曲线/进度状态在 store，与视图生命周期解耦）。 */
export function useTrainingEvents(): void {
  const applyEpoch = useTrainingStore((s) => s.applyEpoch)
  const applyStatus = useTrainingStore((s) => s.applyStatus)
  const applyBatch = useTrainingStore((s) => s.applyBatch)
  const finishDone = useTrainingStore((s) => s.finishDone)
  const finishFailed = useTrainingStore((s) => s.finishFailed)
  const finishCancelled = useTrainingStore((s) => s.finishCancelled)
  useBridgeEvent('training.epoch', (e) => applyEpoch(e))
  useBridgeEvent('training.status', (s) => applyStatus(s))
  useBridgeEvent('training.batch', (b) => applyBatch(b))
  useBridgeEvent('training.done', (d) => finishDone(d.name, d.run_dir))
  useBridgeEvent('training.failed', (d) => finishFailed(d.message))
  useBridgeEvent('training.cancelled', () => finishCancelled())
}

export interface TrainMessage {
  kind: 'error' | 'info' | 'warn' | 'success'
  text: string
}

/** 信息页参数草稿（project.save 白名单字段的页面侧载体） */
export type ParamDraft = Record<string, unknown>

interface TrainingStore {
  projects: ProjectSummary[]
  /** 当前项目窗打开的项目名（''=项目列表页） */
  selected: string
  detail: ProjectDetail | null
  models: ModelSpec[]
  /** 信息页参数草稿（project.get params 全量投影） */
  params: ParamDraft
  running: boolean
  /** 停止请求已发出、尚未收到结束事件（按钮禁用+「停止中…」反馈） */
  stopping: boolean
  runName: string
  runDir: string
  startAt: string
  epochs: TrainEpochLogs[]
  lastStatus: { text: string; frac: number | null }
  batchLine: { epoch: number; batch: number; total: number } | null
  message: TrainMessage | null

  loadProjects: () => Promise<void>
  openProject: (name: string) => Promise<void>
  closeProject: () => void
  loadModels: (task: string) => Promise<void>
  setParam: (key: string, value: unknown) => void
  setAugmentResize: (width: number, height: number) => void
  saveParams: () => Promise<number>
  createProject: (args: {
    name: string; dataset_dir: string; task: string
    model_dir?: string; model_name?: string
  }) => Promise<void>
  startTraining: () => Promise<void>
  stopTraining: () => Promise<void>
  /** 页面挂载/桥重连恢复：training.state 快照（运行中会话与已收轮次） */
  restore: () => Promise<void>
  applyEpoch: (e: TrainEpochLogs) => void
  applyStatus: (s: { text: string; frac: number | null }) => void
  applyBatch: (b: { epoch: number; batch: number; total: number }) => void
  finishDone: (name: string, runDir: string) => void
  finishFailed: (message: string) => void
  finishCancelled: () => void
  setMessage: (m: TrainMessage | null) => void
}

export const useTrainingStore = create<TrainingStore>()((set, get) => ({
  projects: [],
  selected: '',
  detail: null,
  models: [],
  params: {},
  running: false,
  stopping: false,
  runName: '',
  runDir: '',
  startAt: '',
  epochs: [],
  lastStatus: { text: '', frac: null },
  batchLine: null,
  message: null,

  loadProjects: async () => {
    try {
      const r = await projectApi.list()
      set({ projects: r.projects })
    } catch (e) {
      set({ message: { kind: 'error', text: (e as Error).message } })
    }
  },

  openProject: async (name) => {
    try {
      const d = await projectApi.get(name)
      set({ selected: name, detail: d, params: { ...(d.params ?? {}) } })
      if (d.project.task) void get().loadModels(d.project.task)
    } catch (e) {
      set({ message: { kind: 'error', text: (e as Error).message } })
    }
  },

  closeProject: () => {
    set({ selected: '', detail: null, params: {}, models: [] })
    void get().loadProjects()
  },

  loadModels: async (task) => {
    try {
      const r = await trainingApi.models(task)
      set({ models: r.models })
    } catch {
      set({ models: [] })
    }
  },

  setParam: (key, value) => {
    set({ params: { ...get().params, [key]: value } })
  },

  setAugmentResize: (width, height) => {
    const ops: Record<string, unknown> = {
      ...(get().params.augment_ops as Record<string, unknown> | undefined ?? {}),
    }
    ops.resize = { width, height }
    set({ params: { ...get().params, augment_ops: ops } })
  },

  saveParams: async () => {
    const name = get().selected
    if (!name) return 0
    const r = await projectApi.save(name, get().params)
    const d = get().detail
    if (d) set({ detail: { ...d, params: { ...get().params } } })
    return r.applied.length
  },

  createProject: async (args) => {
    // 只建项目并刷新列表：项目窗打开由调用方决定（宿主独立窗优先，
    // 浏览器态页内兜底）——对齐 Qt 列表窗常驻语义
    await projectApi.create(args)
    await get().loadProjects()
  },

  startTraining: async () => {
    const name = get().selected
    if (!name) return
    const st = get()
    if (st.running) return
    if (!String(st.params.model_name ?? '').trim()) return   // TrainView 侧提示
    try {
      const r = await trainingApi.start(name)
      set({
        running: true,
        stopping: false,
        runName: r.name,
        runDir: r.run_dir,
        startAt: new Date().toLocaleString(),
        epochs: [],
        batchLine: null,
        lastStatus: { text: '', frac: null },
        message: null,
      })
    } catch (e) {
      set({ message: { kind: 'error', text: (e as Error).message } })
    }
  },

  stopTraining: async () => {
    // 置「停止中」反馈：按钮禁用+状态行提示；完成/取消/失败事件复位
    set({ stopping: true })
    try {
      await trainingApi.stop()
    } catch (e) {
      set({ stopping: false, message: { kind: 'error', text: (e as Error).message } })
    }
  },

  restore: async () => {
    try {
      const s = await trainingApi.state()
      if (s.running) {
        set({
          running: true,
          runName: s.name,
          runDir: s.run_dir,
          epochs: s.epochs ?? [],
          lastStatus: s.last_status ?? { text: '', frac: null },
        })
      }
    } catch {
      // 桥未就绪：useBridgeReadyEffect 会在重连后重试
    }
  },

  applyEpoch: (e) => {
    const epochs = get().epochs
    const last = epochs[epochs.length - 1]
    // Qt _on_epoch：轮次开始后清掉下载/阶段提示（进度条只由轮次/批次驱动）
    set({ epochs: last && last.epoch === e.epoch
      ? [...epochs.slice(0, -1), e]
      : [...epochs, e],
    lastStatus: { text: '', frac: null } })
  },

  applyStatus: (s) => set({ lastStatus: s }),

  applyBatch: (b) => set({ batchLine: b, lastStatus: { text: '', frac: null } }),

  finishDone: (name, runDir) => {
    set({ running: false, stopping: false, runDir, runName: name, batchLine: null })
    void get().loadProjects()
    if (get().selected === name) void get().openProject(name)
  },

  finishFailed: (message) => {
    set({ running: false, stopping: false, batchLine: null, message: { kind: 'error', text: message } })
    void get().loadProjects()
  },

  finishCancelled: () => {
    set({ running: false, stopping: false, batchLine: null })
    const name = get().runName
    void get().loadProjects()
    if (name && get().selected === name) void get().openProject(name)
  },

  setMessage: (m) => set({ message: m }),
}))
