import type {
  AugmentPreview, BatchDoneEvent, BatchSummary, BootstrapInfo, CompareData, DataOpResult, DatasetStats,
  DatasetHealth, DeployModels, DeployStatus, DevOptions, GridResult, GroupsResult, ImageFile, ImagePayload,
  MatchStatsLite, MetricsResult, ModelInfo, ModelSpec, PredictionResult, ProjectDetail, ProjectSummary,
  RecommendItem, ResultEntry, ReviewDoneEvent, ReviewSummary, SweepResult, ToolsState, TrainEpochLogs, TrainingHistory,
  TrainingState, VerdictsResult, VerdictStatus, CompareReply, CompareRecord,
  CustomOpDef, FlowBatchDone, FlowBatchState, FlowFileInfo, FlowImageList, FlowNodeLibrary,
  FlowPreviewResult, FlowRunResult, FlowStepInput,
  AnnotArchiveResult, AnnotClassesResult, AnnotListResult, AnnotOkDirResult,
  AnnotOpenResult, AnnotPrefsResult, AnnotSaveResult, AnnotShape,
  AnnotSmartSingleResult, AnnoBatchResult, AnnoBatchStartResult,
  SamDecodeResult, SamEncodeResult, SamModelsResult, SamParams, SamParamsResult,
} from './contracts'
export type { VerdictsResult, VerdictStatus, CompareReply, CompareRecord }
import type { CommandName, EventName } from './commands'
import type { Unsubscribe } from './types'
import { getBridge } from './index'

function call<T>(cmd: CommandName, args?: Record<string, unknown>, timeoutMs?: number): Promise<T> {
  return getBridge().invoke<T>(cmd, args, timeoutMs)
}

export const systemApi = {
  bootstrap: () => call<BootstrapInfo>('system.bootstrap'),
  setLang: (lang: 'zh' | 'en') => call<{ lang: string }>('system.set_lang', { lang }),
  setTheme: (theme: 'light' | 'dark') => call<{ theme: string }>('system.set_theme', { theme }),
  /** 桌面壳界面偏好（灵动岛开关/位置），落 platform_data/ui_prefs.json */
  setPrefs: (key: 'island_enabled' | 'island_pos', value: unknown) =>
    call<{ key: string; value: unknown }>('system.set_prefs', { key, value }),
  pickDir: (path?: string) =>
    call<{ path: string | null }>('system.pick_dir', path ? { path } : {}),
  pickFile: (kind: 'weights' | 'image' | 'flow' | 'xcvop', path?: string) =>
    call<{ path: string | null }>('system.pick_file', path ? { kind, path } : { kind }),
  openPath: (path: string) => call<{ opened: boolean; error?: string }>('system.open_path', { path }),
  /** 在系统文件管理器中定位文件（打开文件所在位置） */
  revealPath: (path: string) => call<{ opened: boolean }>('system.reveal_path', { path }),
  /** 拉起标注平台并定位到数据集目录（数据体检「去标注平台处理」闭环） */
  launchAnnotation: (dataset?: string) =>
    call<{ opened: boolean; error?: string }>(
      'system.launch_annotation', dataset ? { dataset } : {}),
  /** 拉起平台独立进程（主界面分发枢纽；key=launcher 平台键） */
  launchPlatform: (key: string, arg?: string) =>
    call<{ opened: boolean; error?: string }>(
      'system.launch_platform', { key, ...(arg ? { arg } : {}) }),
}

/** 主界面（对齐 Qt HomeWindow：最近项目直读 platform_data/projects） */
export const homeApi = {
  recentProjects: (limit?: number) =>
    call<{ projects: Array<{ name: string; task: string; mtime: number }> }>(
      'home.recent_projects', limit ? { limit } : {}),
}

export const imageApi = {
  /** max_side=0 原尺寸；>0 限长边（缩略图，带缓存） */
  load: (path: string, maxSide = 0, quality = 85) =>
    call<ImagePayload>('image.load', { path, max_side: maxSide, quality }),
}

export const projectApi = {
  list: () => call<{ projects: ProjectSummary[] }>('project.list'),
  get: (name: string) => call<ProjectDetail>('project.get', { name }),
  /** 创建训练项目（模型名给定按推荐学习率带入） */
  create: (args: { name: string; dataset_dir: string; task: string; model_dir?: string; model_name?: string }) =>
    call<{ project: ProjectSummary }>('project.create', args),
  /** 保存训练项目参数（白名单字段，类型由后端按 Project 字段归一） */
  save: (name: string, params: Record<string, unknown>) =>
    call<{ project: ProjectSummary; applied: string[] }>('project.save', { name, params }),
  /** 删除训练项目（项目目录连同 project.json 与训练记录一并删除） */
  delete: (name: string) => call<{ deleted: string }>('project.delete', { name }),
}

export const trainingApi = {
  /** 任务类型的内置模型清单 */
  models: (task: string) => call<{ models: ModelSpec[] }>('training.models', { task }),
  /** 启动训练（引擎子进程；train 类全局互斥） */
  start: (name: string) =>
    call<{ name: string; run_dir: string; pid: number }>('training.start', { name }),
  /** 请求停止（优雅路径，宽限期后强杀） */
  stop: () => call<{ stopped: boolean }>('training.stop'),
  /** 状态快照（刷新与桥重连恢复曲线用） */
  state: () => call<TrainingState>('training.state'),
  /** 宿主另开独立项目窗（对齐 Qt 多开；浏览器态无宿主钩子走页内兜底） */
  openProjectWindow: (name: string) =>
    call<{ opened: boolean; already?: boolean; error?: string }>(
      'training.open_project_window', { name }),
  /** 训练记录详情（metrics.json 投影，含混淆矩阵/类别） */
  history: (runDir: string) => call<TrainingHistory>('training.history', { run_dir: runDir }),
  /** 删除单条训练记录（run 目录连同权重/指标一并删除，不可恢复） */
  deleteRun: (runDir: string) => call<{ deleted: string }>('training.delete_run', { run_dir: runDir }),
  /** 训练前预检（启动前提示/警告，不阻止训练） */
  preflight: (name: string) =>
    call<{ findings: { level: string; code: string; message: string; field: string; value: unknown; apply_text: string }[]; warning: boolean }>(
      'training.preflight', { name }),
  /** 数据集统计（信息页数据集可视化三图数据源） */
  stats: (name: string) => call<DatasetStats>('dataset.stats', { name }),
  /** 增强效果预览（随机数据集图按算子概率掷硬币；ops 缺省用项目已保存口径） */
  augmentPreview: (name: string, ops?: Record<string, unknown>, refresh?: boolean) =>
    call<AugmentPreview>('augment.preview', { name, ops, refresh: !!refresh }),
  /** 智能推荐配置（数据集事实 + 环境探测 → 键/值/理由） */
  recommend: (name: string) =>
    call<{ recommendations: RecommendItem[] }>('recommend.settings', { name }),
  /** 数据集体检（提示/警告两档报告，Qt「数据体检」同口径） */
  health: (name: string) => call<DatasetHealth>('dataset.health', { name }),
}

/** 开发者选项（数据体检/预检阈值与开关，训练平台齿轮入口） */
export const devApi = {
  get: () => call<{ options: DevOptions }>('training.dev_options_get'),
  save: (options: DevOptions) =>
    call<{ options: DevOptions }>('training.dev_options_save', { options }),
}

/** 数据网格与实验对比 */
export const gridApi = {
  entries: (datasetDir: string, filters: {
    label?: string; onlyOk?: boolean; onlyUnlabeled?: boolean; onlyIgnore?: boolean
    task?: string
  } = {}) => call<GridResult>('dataset.grid', {
    dataset_dir: datasetDir,
    ...(filters.label ? { label: filters.label } : {}),
    ...(filters.onlyOk ? { only_ok: true } : {}),
    ...(filters.onlyUnlabeled ? { only_unlabeled: true } : {}),
    ...(filters.onlyIgnore ? { only_ignore: true } : {}),
    ...(filters.task ? { task: filters.task } : {}),
  }),
}

export const compareApi = {
  data: (project: string, runDirs: string[]) =>
    call<CompareData>('compare.data', { project, run_dirs: runDirs }),
  openWindow: (project: string, runDirs: string[]) =>
    call<{ opened: boolean; already?: boolean; error?: string }>(
      'training.open_compare_window', { project, run_dirs: runDirs }),
}

/** 部署平台（系统能力留壳侧，页面只消费） */
export const deployApi = {
  status: () => call<DeployStatus>('deploy.status'),
  start: (host?: string, port?: number) =>
    call<{ ok: boolean; message: string }>('deploy.start', { ...(host ? { host } : {}), ...(port ? { port } : {}) }),
  stop: () => call<{ ok: boolean; message: string }>('deploy.stop'),
  config: (host: string, port: number) =>
    call<{ ok: boolean; message: string }>('deploy.config', { host, port }),
  regenKey: () => call<{ ok: boolean; api_key: string; message: string }>('deploy.regen_key'),
  apis: () => call<{ api_list: string[]; message?: string }>('deploy.apis'),
  metrics: () => call<{ text: string; message?: string }>('deploy.metrics'),
  models: () => call<DeployModels>('deploy.models'),
  loadModel: (path: string, alias = '', device = 'auto', warmup = true) =>
    call<{ ok: boolean; message: string; model_id?: string }>(
      'deploy.model_load', { path, alias, device, warmup }, 135_000),
  unloadModel: (id: string, kind: 'model' | 'flow') =>
    call<{ ok: boolean; message: string }>('deploy.model_unload', { id, kind }, 30_000),
  consistency: (weights: string, image: string) =>
    call<{ ok: boolean; message: string }>('deploy.consistency', { weights, image }, 135_000),
  csharp: () => call<{ ok: boolean; message: string }>('deploy.csharp', {}, 195_000),
  openWindow: (view: 'service' | 'models' | 'csharp') =>
    call<{ opened: boolean; already?: boolean; error?: string }>('deploy.open_window', { view }),
  /** 灵动岛开关（宿主创建/关闭悬浮窗并持久化） */
  setIsland: (enabled: boolean) =>
    call<{ ok: boolean; enabled: boolean }>('deploy.island', { enabled }),
}

/** 模型工具（剪枝/导出 jobs + 数据工具区） */
export const toolsApi = {
  state: () => call<ToolsState>('tools.state'),
  prune: (args: { mode: 'pre' | 'post'; ratio: number; project?: string; run_dir?: string; model_name?: string }) =>
    call<{ started: boolean; message?: string }>('tools.prune', args),
  export: (args: { backend: 'engine' | 'ovir' | 'onnx'; src: string; dst: string; imgsz: string | number; half: boolean }) =>
    call<{ started: boolean; message?: string }>('tools.export', args),
  cancel: (kind: 'prune' | 'export') => call<{ cancelled: boolean }>('tools.cancel', { kind }),
  dataop: (tool: string, action: string, args: Record<string, unknown> = {}) =>
    call<DataOpResult>('tools.dataop', { tool, action, args }),
  openWindow: (tool: 'prune' | 'accel' | 'toolbox' | 'defectgen' | `toolbox:${string}`) =>
    call<{ opened: boolean; already?: boolean; error?: string }>('tools.open_window', { tool }),
}

/** 流程图 / 算子工作台（flow.* 命令族） */
export const flowApi = {
  /** 算子节点库 + 端口类型表（工作台左栏/参数表单渲染源） */
  nodeLibrary: () => call<FlowNodeLibrary>('flow.node_library'),
  /** 自定义算子：列表 / 模板 / 读取 / 保存 / 导入 / 热重载 */
  customList: () => call<{ ops: string[] }>('flow.custom_list'),
  customTemplate: (kind: 'script' | 'composite' = 'script') =>
    call<{ definition: CustomOpDef }>('flow.custom_template', { kind }),
  customLoad: (opId: string) =>
    call<{ definition: CustomOpDef }>('flow.custom_load', { op_id: opId }),
  customSave: (definition: CustomOpDef) =>
    call<{ id: string }>('flow.custom_save', { definition }),
  customImport: (path: string) =>
    call<{ id: string }>('flow.custom_import', { path }),
  customReload: () =>
    call<{ count: number; loaded: string[]; errors: string[]; message?: string }>('flow.custom_reload'),
  /** 单算子试跑（image_loader + 算子临时图） */
  opRun: (op: string, image: string, params?: Record<string, unknown>) =>
    call<FlowRunResult>('flow.op_run', { op, image, ...(params ? { params } : {}) }),
  /** 组合链试跑（按端口类型自动串链） */
  chainRun: (steps: FlowStepInput[], image: string) =>
    call<FlowRunResult>('flow.chain_run', { steps, image }),
  /** 单节点预览 + 快照（组合链点选链行回看该步） */
  preview: (nodeId: number) =>
    call<FlowPreviewResult>('flow.preview', { node_id: nodeId }),
  /** 模型目录一层内的流程文件 */
  listFlows: (dir: string) =>
    call<{ flows: FlowFileInfo[] }>('flow.list_flows', { dir }),
  /** 数据路径下图片相对路径（递归 + 搜索过滤） */
  listImages: (dir: string, search?: string) =>
    call<FlowImageList>('flow.list_images', { dir, ...(search ? { search } : {}) }),
  /** 本地图片 → data URL（长边 1600 降采样） */
  imageData: (path: string) =>
    call<{ data_url: string }>('flow.image_data', { path }),
  /** 运行流程（旧链流程 unsupported 显式报错） */
  run: (flowPath: string, image: string) =>
    call<FlowRunResult>('flow.run', { flow_path: flowPath, image }),
  /** 流程批量（后台线程；进度 flow.batch_progress / 结束 done / 失败 failed） */
  batch: (flowPath: string, folder: string, opts: { saveJson?: boolean; saveImages?: boolean; jpgQuality?: number } = {}) =>
    call<{ started: boolean; total: number; out_dir: string }>('flow.batch', {
      flow_path: flowPath, folder,
      ...(opts.saveJson !== undefined ? { save_json: opts.saveJson } : {}),
      ...(opts.saveImages !== undefined ? { save_images: opts.saveImages } : {}),
      ...(opts.jpgQuality !== undefined ? { jpg_quality: opts.jpgQuality } : {}),
    }),
  batchStop: () => call<{ stopped: boolean }>('flow.batch_stop'),
  batchState: () => call<FlowBatchState>('flow.batch_state'),
  /** 打包 .xvap（同目录同名；校验不过返回 problems 不产出坏包） */
  pack: (flowPath: string) =>
    call<{ ok: boolean; message: string; problems?: string[]; path?: string }>(
      'flow.pack', { flow_path: flowPath }),
  /** 解包 .xvap 到同级 */
  unpack: (path: string) =>
    call<{ flow_path: string; flow_dir: string; notices?: string[] }>(
      'flow.unpack', { path }),
  /** 新建最小空图流程 JSON */
  newFlow: (dir: string) => call<{ path: string }>('flow.new_flow', { dir }),
  /** 打开流程画布窗（桌面壳开同进程子窗；浏览器态无宿主钩子） */
  openCanvas: (flowPath: string) =>
    call<{ opened: boolean; already?: boolean; error?: string }>(
      'flow.open_canvas', { flow_path: flowPath }),
  /**
   * 流程画布页动作（画布页自己经回环桥直连，不经本封装；此处仅保证命令族
   * 契约完整）。结果与通知经 flow.canvas_event 事件下发。
   */
  canvas: (action: string, args: Record<string, unknown> = {}) =>
    call<{ ok: boolean }>('flow.canvas', { action, ...args }),
}

/** 工作台页与流程页共用同一命令族（别名语义分组） */
export const workbenchApi = flowApi

/** 标注平台（annot.* 文件层 / sam.* 智能辅助 / anno.* 批量预标注） */
export const annotateApi = {
  list: (root: string) => call<AnnotListResult>('annot.list', { root }),
  open: (root: string, path: string) => call<AnnotOpenResult>('annot.open', { root, path }),
  save: (root: string, path: string, shapes: AnnotShape[], classes?: string[],
         flags?: Record<string, unknown>, otherData?: Record<string, unknown>) =>
    call<AnnotSaveResult>('annot.save', {
      root, path, shapes,
      ...(classes ? { classes } : {}),
      ...(flags ? { flags } : {}),
      ...(otherData ? { other_data: otherData } : {}),
    }),
  classes: (root: string, classes?: string[]) =>
    call<AnnotClassesResult>('annot.classes',
      { root, ...(classes !== undefined ? { classes } : {}) }),
  archive: (root: string, path: string, label: string) =>
    call<AnnotArchiveResult>('annot.archive', { root, path, label }),
  okDir: (root: string, path: string) =>
    call<AnnotOkDirResult>('annot.ok_dir', { root, path }),
  prefsGet: () => call<AnnotPrefsResult>('annot.prefs_get'),
  prefsSet: (prefs: Record<string, unknown>) =>
    call<AnnotPrefsResult>('annot.prefs_set', { prefs }),
  smartSingle: (args: { path: string; weights: string; conf?: number;
    iou?: number; device?: string }) =>
    call<AnnotSmartSingleResult>('annot.smart_single', { ...args }, 630_000),
  samModels: () => call<SamModelsResult>('sam.models'),
  samParams: (params?: Partial<SamParams>) =>
    call<SamParamsResult>('sam.params', { ...(params ?? {}) }),
  samEncode: (path: string, model?: string) =>
    call<SamEncodeResult>('sam.encode', { path, ...(model ? { model } : {}) }, 1_200_000),
  samDecode: (args: { token: string; points: number[][]; labels: number[];
    multimask?: boolean; maxPoints?: number; tolerance?: number; largestOnly?: boolean }) => {
    const { maxPoints, tolerance, largestOnly, ...rest } = args
    return call<SamDecodeResult>('sam.decode', {
      ...rest,
      ...(maxPoints !== undefined ? { max_points: maxPoints } : {}),
      ...(tolerance !== undefined ? { tolerance } : {}),
      ...(largestOnly !== undefined ? { largest_only: largestOnly } : {}),
    }, 630_000)
  },
  batchStart: (args: { folder: string; weights: string; conf?: number; iou?: number;
    device?: string; skipExisting?: boolean; epsRatio?: number }) => {
    const { skipExisting, epsRatio, ...rest } = args
    return call<AnnoBatchStartResult>('anno.batch_start', {
      ...rest,
      ...(skipExisting !== undefined ? { skip_existing: skipExisting } : {}),
      ...(epsRatio !== undefined ? { eps_ratio: epsRatio } : {}),
    })
  },
  batchCancel: () => call<{ cancelled: boolean }>('anno.batch_cancel'),
}

export type { TrainingState, TrainingHistory, TrainEpochLogs, ModelSpec, DeployStatus, DeployModels, ToolsState, GridResult, CompareData, DatasetHealth, DevOptions }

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
  loadModel: (path: string) => call<ModelInfo>('testing.load_model', { path }, 630_000),
  modelInfo: () => call<{ info: ModelInfo | null; active: boolean }>('testing.model_info'),
  unloadModel: () => call<Record<string, never>>('testing.unload_model', {}, 135_000),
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
      'review.apply_conf', { conf }, 75_000),
  generateFlow: (dims: DimThresholds) =>
    call<{ path: string; dims: DimThresholds }>('review.generate_flow', { dims }),
  /** 全部复判状态与四状态统计（复判.json） */
  verdicts: () =>
    call<VerdictsResult>('review.verdicts'),
  /** 标记单图复判状态（未判=清除覆盖） */
  verdict: (path: string, status: VerdictStatus) =>
    call<VerdictsResult & { path: string; status: VerdictStatus }>('review.verdict', { path, status }),
  /** 回流所选图到数据集「待标注」（sha1 台账防重复 + 批次记录） */
  reflow: (paths: string[], group?: string) =>
    call<{ copied: number; requested: number; errors: string[]; dst_dir: string;
      skipped?: { path: string; batch: string }[]; batch?: string }>(
      'review.reflow', { paths, ...(group ? { group } : {}) }),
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
  'training.status': { text: string; frac: number | null }
  'training.batch': { epoch: number; batch: number; total: number }
  'training.epoch': TrainEpochLogs
  'training.done': { ok: boolean; message: string; name: string; run_dir: string }
  'training.failed': { message: string; name: string; run_dir: string }
  'training.cancelled': { run_dir: string; name: string }
  'training.projects_changed': { name: string }
  'deploy.status_changed': DeployStatus
  'tools.progress': { kind: string; frac: number | null; text: string }
  'tools.done': { kind: string; result: string }
  'tools.failed': { kind: string; message: string }
  'flow.batch_progress': { done: number; total: number; name: string }
  'flow.batch_done': FlowBatchDone
  'flow.batch_failed': { message: string }
  'annot.saved': { path: string; mtime: number; labeled?: boolean }
  'annot.open_dir': { root: string }
  'sam.ready': { model: string; backend: string }
  'sam.backend_changed': { backend: string }
  'sam.progress': { model: string; frac: number | null }
  'anno.progress': { job_id?: string; done: number; total: number; name: string }
  'anno.done': { job_id?: string; result: AnnoBatchResult }
  'anno.failed': { job_id?: string; message: string }
  'anno.cancelled': { job_id?: string }
}

export function onEvent<E extends EventName>(
  event: E, handler: (data: EventPayloads[E]) => void,
): Unsubscribe {
  return getBridge().on<EventPayloads[E]>(event, handler)
}

export type { BatchSummary, MatchStatsLite }
