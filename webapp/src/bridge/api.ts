import type {
  BatchDoneEvent, BatchSummary, BootstrapInfo, GroupsResult, ImageFile,
  ImagePayload, MatchStatsLite, MetricsResult, ModelInfo, PredictionResult, ProjectDetail,
  ProjectSummary, ResultEntry, ReviewDoneEvent, ReviewSummary, SweepResult,
  VerdictsResult, VerdictStatus, CompareReply, CompareRecord,
} from './contracts'
export type { VerdictsResult, VerdictStatus, CompareReply, CompareRecord }
import type { CommandName, EventName } from './commands'
import type { Unsubscribe } from './types'
import { getBridge } from './index'

function call<T>(cmd: CommandName, args?: Record<string, unknown>): Promise<T> {
  return getBridge().invoke<T>(cmd, args)
}

export const systemApi = {
  bootstrap: () => call<BootstrapInfo>('system.bootstrap'),
  setLang: (lang: 'zh' | 'en') => call<{ lang: string }>('system.set_lang', { lang }),
  setTheme: (theme: 'light' | 'dark') => call<{ theme: string }>('system.set_theme', { theme }),
  pickDir: (path?: string) =>
    call<{ path: string | null }>('system.pick_dir', path ? { path } : {}),
  pickFile: (kind: 'weights' | 'image' | 'flow', path?: string) =>
    call<{ path: string | null }>('system.pick_file', path ? { kind, path } : { kind }),
  openPath: (path: string) => call<{ opened: boolean; error?: string }>('system.open_path', { path }),
  /** 在系统文件管理器中定位文件（打开文件所在位置） */
  revealPath: (path: string) => call<{ opened: boolean }>('system.reveal_path', { path }),
}

export const imageApi = {
  /** max_side=0 原尺寸；>0 限长边（缩略图，带缓存） */
  load: (path: string, maxSide = 0, quality = 85) =>
    call<ImagePayload>('image.load', { path, max_side: maxSide, quality }),
}

export const projectApi = {
  list: () => call<{ projects: ProjectSummary[] }>('project.list'),
  get: (name: string) => call<ProjectDetail>('project.get', { name }),
}

export interface BatchStartArgs {
  paths?: string[]
  folder?: string
  root?: string
  conf: number
  iou: number
  tiled?: boolean
  outDir?: string
  saveJson?: boolean
  jsonFormat?: 'xcv' | 'labelme' | 'coco'
  saveImages?: boolean
  jpgQuality?: number
}

export const testingApi = {
  listImages: (folder: string) =>
    call<{ root: string; count: number; files: ImageFile[] }>('testing.list_images', { folder }),
  loadModel: (path: string) => call<ModelInfo>('testing.load_model', { path }),
  modelInfo: () => call<{ info: ModelInfo | null; active: boolean }>('testing.model_info'),
  unloadModel: () => call<Record<string, never>>('testing.unload_model'),
  predict: (args: { path: string; conf: number; iou: number; tiled?: boolean }) =>
    call<{ request_id: string }>('testing.predict', { ...args }),
  batchStart: (args: BatchStartArgs) => {
    const { outDir, saveJson, jsonFormat, saveImages, jpgQuality, ...rest } = args
    return call<{ request_id: string }>('testing.batch_start', {
      ...rest,
      ...(outDir ? { out_dir: outDir } : {}),
      ...(saveJson !== undefined ? { save_json: saveJson } : {}),
      ...(jsonFormat ? { json_format: jsonFormat } : {}),
      ...(saveImages !== undefined ? { save_images: saveImages } : {}),
      ...(jpgQuality !== undefined ? { jpg_quality: jpgQuality } : {}),
    })
  },
  batchCancel: () => call<{ cancelled: boolean }>('testing.batch_cancel'),
}

export interface DimThresholds {
  [dim: string]: number
}

export const reviewApi = {
  start: (args: { weights: string; dataset_dir: string; project_dir: string; conf: number; iou: number }) =>
    call<{ pid: number | null }>('review.start', args),
  cancel: () => call<{ cancelled: boolean }>('review.cancel'),
  state: () => call<{ review: ReviewSummary | null; running: boolean }>('review.state'),
  groups: (thresholds: DimThresholds, scope: 'evaluated' | 'unjudged') =>
    call<GroupsResult>('review.groups', { thresholds, scope }),
  sweep: (dim: string, scope: 'evaluated' | 'unjudged', fixed: DimThresholds = {}) =>
    call<SweepResult>('review.sweep', { dim, scope, fixed }),
  metrics: (dim: string, thr: number, scope: 'evaluated' | 'unjudged', fixed: DimThresholds = {}) =>
    call<MetricsResult>('review.metrics', { dim, thr, scope, fixed }),
  result: (path: string, thresholds: DimThresholds) =>
    call<{ entry: ResultEntry; passed: boolean[] }>('review.result', { path, thresholds }),
  applyConf: (conf: number) =>
    call<{ flow_path: string; label: string; conf: number; mismatch: string[]; applied_live: boolean }>(
      'review.apply_conf', { conf }),
  generateFlow: (dims: DimThresholds) =>
    call<{ path: string; dims: DimThresholds }>('review.generate_flow', { dims }),
  /** 全部复判状态与四状态统计（复判.json） */
  verdicts: () =>
    call<VerdictsResult>('review.verdicts'),
  /** 标记单图复判状态（未判=清除覆盖） */
  verdict: (path: string, status: VerdictStatus) =>
    call<VerdictsResult & { path: string; status: VerdictStatus }>('review.verdict', { path, status }),
  /** 回流所选图到数据集「待标注」 */
  reflow: (paths: string[]) =>
    call<{ copied: number; requested: number; errors: string[]; dst_dir: string }>(
      'review.reflow', { paths }),
  /** 模型 A/B 比对：B 权重复推（缓存命中同步返回，否则异步作业+事件） */
  compare: (weightsB: string, conf?: number, iou?: number) =>
    call<CompareReply>('review.compare',
      { weights_b: weightsB, ...(conf !== undefined ? { conf } : {}), ...(iou !== undefined ? { iou } : {}) }),
}

/** 事件载荷 */
export interface EventPayloads {
  'system.language': { lang: 'zh' | 'en' }
  'system.theme': { theme: 'light' | 'dark' }
  'system.navigate': { route: string }
  'engine.status': { text: string; frac: number | null }
  'testing.result': { path: string; data?: PredictionResult; error?: string; code?: string }
  'testing.batch_progress': { done: number; total: number; name: string; frac: number | null }
  'testing.batch_done': BatchDoneEvent
  'testing.batch_failed': { message: string; code?: string }
  'review.progress': { done: number; total: number; name: string; frac: number | null }
  'review.done': ReviewDoneEvent
  'review.failed': { message: string }
  'review.cancelled': Record<string, never>
  'review.verdicts_changed': VerdictsResult & { path: string; status: VerdictStatus }
  'review.compare_progress': { done: number; total: number; name: string; frac: number | null }
  'review.compare_done': { summary: CompareReply['summary']; records: CompareRecord[]; model_a: string; model_b: string; path: string }
  'review.compare_failed': { message: string }
}

export function onEvent<E extends EventName>(
  event: E, handler: (data: EventPayloads[E]) => void,
): Unsubscribe {
  return getBridge().on<EventPayloads[E]>(event, handler)
}

export type { BatchSummary, MatchStatsLite }
