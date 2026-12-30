/** 项目复盘页状态：复盘作业、阈值面板状态与派生数据（分组/曲线/指标）。 */
import { create } from 'zustand'
import { projectApi, reviewApi, type DimThresholds } from '../../bridge/api'
import type {
  CompareReply, GroupsResult, MetricsResult, ProjectDetail, ProjectSummary,
  ReviewSummary, SweepResult, VerdictStatus, VerdictsResult,
} from '../../bridge/contracts'

export interface DimState {
  [dim: string]: { thr: number; enabled: boolean }
}

export type Scope = 'evaluated' | 'unjudged'

export interface ReviewMessage {
  kind: 'error' | 'info' | 'warn' | 'success'
  text: string
}

interface ReviewState {
  projects: ProjectSummary[]
  project: string
  detail: ProjectDetail | null
  run: string
  dataset: string
  conf: number
  iou: number
  running: boolean
  progress: { done: number; total: number; name: string }
  summary: ReviewSummary | null
  dimState: DimState
  currentDim: string
  scope: Scope
  sweep: SweepResult | null
  metrics: MetricsResult | null
  groups: GroupsResult | null
  message: ReviewMessage | null
  /** 复判快照（复判.json：by_path 人工覆盖 + 四状态统计） */
  verdicts: VerdictsResult | null
  /** A/B 比对在途与结果 */
  comparing: boolean
  compareProgress: { done: number; total: number; name: string }
  compare: CompareReply | null

  loadProjects: () => Promise<void>
  selectProject: (name: string) => Promise<void>
  setRun: (runDir: string) => void
  setDataset: (dir: string) => void
  setParams: (patch: { conf?: number; iou?: number }) => void
  restore: () => Promise<void>
  start: (args: { weights: string; dataset_dir: string; project_dir: string }) => Promise<void>
  cancel: () => Promise<void>
  setProgress: (done: number, total: number, name: string) => void
  setRunning: (running: boolean) => void
  setMessage: (message: ReviewMessage | null) => void
  setThreshold: (dim: string, thr: number) => void
  setEnabled: (dim: string, enabled: boolean) => void
  setCurrentDim: (dim: string) => void
  setScope: (scope: Scope) => void
  refreshGroups: () => Promise<void>
  refreshSweep: () => Promise<void>
  refreshMetrics: () => Promise<void>
  loadVerdicts: () => Promise<void>
  markVerdict: (path: string, status: VerdictStatus) => Promise<void>
  reflow: (paths: string[], group?: string) =>
    Promise<{ copied: number; errors: string[]; dst_dir: string;
      skipped?: { path: string; batch: string }[]; batch?: string }>
  applyVerdictSnapshot: (snap: VerdictsResult) => void
  startCompare: (weightsB: string) => Promise<'started' | 'cached'>
  setCompareProgress: (done: number, total: number, name: string) => void
  setCompareDone: (reply: CompareReply) => void
  setCompareFailed: (message: string) => void
}

/** 启用且阈值 > 0 的维度 → {dim: thr}（分组、扫描的联合过滤口径） */
export function enabledThresholds(state: DimState): DimThresholds {
  const out: DimThresholds = {}
  for (const [dim, v] of Object.entries(state)) {
    if (v.enabled && v.thr > 0) out[dim] = v.thr
  }
  return out
}

/** 当前维度之外的其他启用维度阈值（联合过滤口径） */
export function fixedThresholds(state: DimState, currentDim: string): DimThresholds {
  const out: DimThresholds = {}
  for (const [dim, v] of Object.entries(state)) {
    if (dim !== currentDim && v.enabled && v.thr > 0) out[dim] = v.thr
  }
  return out
}

const seq = { groups: 0, sweep: 0, metrics: 0, run: 0, project: 0 }

export const useReviewStore = create<ReviewState>()((set, get) => ({
  projects: [],
  project: '',
  detail: null,
  run: '',
  dataset: '',
  conf: 0.25,
  iou: 0.2,
  running: false,
  progress: { done: 0, total: 0, name: '' },
  summary: null,
  dimState: {},
  currentDim: 'score',
  scope: 'evaluated',
  sweep: null,
  metrics: null,
  groups: null,
  message: null,
  verdicts: null,
  comparing: false,
  compareProgress: { done: 0, total: 0, name: '' },
  compare: null,

  loadProjects: async () => {
    const { projects } = await projectApi.list()
    set({ projects })
    const st = get()
    if (!st.project && projects[0]) await st.selectProject(projects[0].name)
  },

  selectProject: async (name) => {
    seq.groups += 1
    seq.sweep += 1
    seq.metrics += 1
    seq.run += 1
    const ticket = ++seq.project
    set({
      project: name, detail: null, run: '', dataset: '',
      summary: null, dimState: {}, currentDim: 'score', scope: 'evaluated',
      sweep: null, metrics: null, groups: null, message: null,
      verdicts: null, comparing: false,
      compareProgress: { done: 0, total: 0, name: '' }, compare: null,
      progress: { done: 0, total: 0, name: '' },
    })
    if (!name) return
    try {
      const detail = await projectApi.get(name)
      if (ticket !== seq.project) return   // 乱序响应：快速切项目时旧详情不覆盖（旧缺陷无守卫）
      const latest = detail.runs.find((r) => r.has_best) ?? detail.runs[0]
      set({
        detail,
        run: latest?.run_dir ?? '',
        dataset: detail.project.dataset_dir,
      })
    } catch {
      // 项目记录损坏：下拉保留空记录，提示由表单承担
    }
  },

  setRun: (runDir) => set({ run: runDir }),
  setDataset: (dir) => set({ dataset: dir }),
  setParams: (patch) => set(patch),

  restore: async () => {
    // 发起序号守卫：请求在途期间若又发起了新复盘，过期结果不得覆盖进行中的状态
    const ticket = seq.run
    try {
      const { review, running } = await reviewApi.state()
      if (ticket !== seq.run) return
      if (review) {
        set({
          summary: review, dimState: review.dim_state, running,
          currentDim: 'score', scope: 'evaluated',
        })
      } else {
        set({ summary: null, groups: null, sweep: null, metrics: null, running })
      }
    } catch (err) {
      set({ message: { kind: 'error', text: (err as Error).message } })
    }
  },

  start: async (args) => {
    seq.run += 1
    set({ running: true, progress: { done: 0, total: 0, name: '' }, message: null, summary: null, groups: null, sweep: null, metrics: null })
    try {
      await reviewApi.start({ ...args, conf: get().conf, iou: get().iou })
    } catch (err) {
      set({ running: false, message: { kind: 'error', text: (err as Error).message } })
    }
  },

  cancel: async () => {
    await reviewApi.cancel()
  },

  setProgress: (done, total, name) => set({ running: true, progress: { done, total, name } }),
  setRunning: (running: boolean) => set({ running }),
  setMessage: (message) => set({ message }),

  setThreshold: (dim, thr) => set((s) => ({
    dimState: { ...s.dimState, [dim]: { thr, enabled: true } },
  })),
  setEnabled: (dim, enabled) => set((s) => ({
    dimState: { ...s.dimState, [dim]: { thr: s.dimState[dim]?.thr ?? 0, enabled } },
  })),
  setCurrentDim: (dim) => set({ currentDim: dim }),
  setScope: (scope) => set({ scope }),

  refreshGroups: async () => {
    const st = get()
    if (!st.summary) return
    const mine = ++seq.groups
    try {
      const groups = await reviewApi.groups(enabledThresholds(st.dimState), st.scope)
      if (mine === seq.groups) set({ groups })
    } catch (err) {
      if (mine === seq.groups) set({ message: { kind: 'error', text: (err as Error).message } })
    }
  },

  refreshSweep: async () => {
    const st = get()
    if (!st.summary) return
    const mine = ++seq.sweep
    try {
      const sweep = await reviewApi.sweep(st.currentDim, st.scope, fixedThresholds(st.dimState, st.currentDim))
      if (mine === seq.sweep) set({ sweep })
    } catch (err) {
      if (mine === seq.sweep) set({ message: { kind: 'error', text: (err as Error).message } })
    }
  },

  refreshMetrics: async () => {
    const st = get()
    if (!st.summary) return
    const mine = ++seq.metrics
    const thr = st.dimState[st.currentDim]?.thr ?? 0
    try {
      const metrics = await reviewApi.metrics(st.currentDim, thr, st.scope, fixedThresholds(st.dimState, st.currentDim))
      if (mine === seq.metrics) set({ metrics })
    } catch (err) {
      if (mine === seq.metrics) set({ message: { kind: 'error', text: (err as Error).message } })
    }
  },

  // ---- 复判与回流、模型 A/B 比对 ----

  loadVerdicts: async () => {
    try {
      const verdicts = await reviewApi.verdicts()
      set({ verdicts })
    } catch {
      set({ verdicts: null })   // 复盘未开始等场景静默（入口按钮已守卫）
    }
  },

  applyVerdictSnapshot: (snap) => set({ verdicts: snap }),

  markVerdict: async (path, status) => {
    const snap = await reviewApi.verdict(path, status)
    set({ verdicts: { review_path: snap.review_path, by_path: snap.by_path, stats: snap.stats } })
  },

  reflow: async (paths, group) => {
    const r = await reviewApi.reflow(paths, group)
    return { copied: r.copied, errors: r.errors, dst_dir: r.dst_dir,
      skipped: r.skipped, batch: r.batch }
  },

  startCompare: async (weightsB) => {
    set({ comparing: true, compareProgress: { done: 0, total: 0, name: '' }, compare: null, message: null })
    try {
      const st = get()
      const reply = await reviewApi.compare(weightsB, st.conf, st.iou)
      if (reply.started) return 'started'
      // 缓存命中：同步返回完整比对
      set({ comparing: false, compare: reply })
      return 'cached'
    } catch (err) {
      set({ comparing: false, message: { kind: 'error', text: (err as Error).message } })
      throw err
    }
  },

  setCompareProgress: (done, total, name) => set({ comparing: true, compareProgress: { done, total, name } }),
  setCompareDone: (reply) => set({ comparing: false, compare: reply }),
  setCompareFailed: (message) => set({ comparing: false, message: { kind: 'error', text: message } }),
}))
