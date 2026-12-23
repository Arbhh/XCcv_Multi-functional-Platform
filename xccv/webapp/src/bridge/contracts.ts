/** 桥数据契约：命令的入参与结果类型（页面、模拟传输、测试共用）。 */

export interface ScoreSemantics {
  key: string
  name: string
  range: (number | null)[]
  higher: string
}

export interface BootstrapInfo {
  lang: 'zh' | 'en'
  theme: 'light' | 'dark'
  version: string
  host: 'ws' | 'dev'
  app_root: string
  engine_python: string
  engine_ready: boolean
  platform: string
  commands: string[]
}

export interface ProjectSummary {
  name: string
  task: string
  task_label: string
  dataset_dir: string
  model_dir: string
  model_name: string
  created_at: string
  /** 最近触达时间戳（project.json 与各次 metrics.json 最新 mtime；卡片「更新于」） */
  updated_at: number
  broken?: boolean
}

export interface RunInfo {
  name: string
  run_dir: string
  status: string
  status_text: string
  start_time: string
  end_time: string
  duration_sec: number | null
  epochs_done: number
  epochs_planned: number
  progress: number
  model_name: string
  has_best: boolean
}

export interface ProjectDetail {
  project: ProjectSummary
  /** 项目全量参数（Project dataclass 投影；训练信息页表单数据源） */
  params?: Record<string, unknown>
  runs: RunInfo[]
  has_flow: boolean
}

export interface ImageFile {
  path: string
  name: string
  rel_dir: string
}

export interface ImagePayload {
  path: string
  data_url: string
  width: number
  height: number
  orig_width: number
  orig_height: number
}

/** 已加载模型的信息 */
export interface ModelInfo {
  path: string
  name: string
  /** 模型架构名（arch/name；旧宿主缺省 undefined） */
  model_name?: string
  task: string
  task_label: string
  classes: string[]
  device: string
  score_semantics: ScoreSemantics
  /** pt=常规权重 / trt=TensorRT 引擎 / ov=OpenVINO 模型 / onnx=CPU ONNX 模型 */
  form: 'pt' | 'trt' | 'ov' | 'onnx'
  build_cc: number[] | null
  flow: { path: string; base: string; mismatch: string[] }
  engine_env: string
  load_ms: number
}

export interface Detection {
  label: string
  label_id: number
  score: number
  /** [x1, y1, x2, y2] 原图像素 */
  bbox: number[]
  bbox_area: number
  mask_area?: number
  text?: string
  /** 掩码轮廓环（扁平 [x0,y0,x1,y1,...]，奇偶填充） */
  rings?: number[][]
}

export interface Verdict {
  passed: boolean
  source: string
  detail: string
}

/** 单图推理结果（统一检出结果 + 显示扩展） */
export interface PredictionResult {
  schema_version: number
  task: string
  source: { file: string; path: string; width: number; height: number }
  model: { file: string; name: string }
  inference: {
    conf: number
    iou: number
    flow_applied: boolean
    flow_removed: number
    count_check: string | null
    timestamp: string
  }
  detections: Detection[]
  classifications: { label: string; label_id: number; score: number }[]
  verdict: Verdict | null
  error: string | null
  image_score?: number
  score_semantics?: ScoreSemantics
  cost_ms: number
  raw_count: number
  flow_error?: boolean
  probs?: number[]
}

export interface MatchStatsLite {
  gt_total: number
  n_gt_images: number
  n_ok_images: number
  gt_available: boolean
  gt_skipped_shapes?: number
  task: string
  score_semantics: ScoreSemantics
}

export interface BatchSummary {
  images: number
  detections: number
  per_class: Record<string, { count: number; avg_score: number }>
  latency_ms: { min_ms: number; p50_ms: number; avg_ms: number; max_ms: number } | null
  slow_outliers: { count: number; median_ms: number; threshold_ms: number } | null
  match_stats?: MatchStatsLite
  eval_iou?: number
  vram_mb?: { used: number; total: number }
}

export interface BatchDoneEvent {
  summary: BatchSummary | null
  out_dir: string
  stopped: boolean
  cancelled: boolean
}

export interface GroupEntry {
  file: string
  path: string
  gt: number | null
  missed: number | null
  fp: number | null
  fp_ok: number | null
  is_ok: boolean
  unjudged?: boolean
}

export interface GroupsResult {
  scope: 'evaluated' | 'unjudged'
  mode: string
  buckets: Record<'correct' | 'missed' | 'over' | 'ok' | 'ng', GroupEntry[]>
  counts: {
    correct: number
    missed: number
    over: number
    unjudged: number
    ok: number
    ng: number
    total: number
  }
}

export interface AxisInfo {
  x_max: number
  decimals: number
  step: number
  /** 维度显示名（中文，取自模型分数语义或维度规格） */
  label: string
  ticks: [number, string][]
}

export interface ReviewSummary {
  weights: string
  weights_name: string
  dataset_dir: string
  project_dir: string
  conf: number
  iou: number
  task: string
  score_semantics: ScoreSemantics
  gt_available: boolean
  gt_skipped_shapes: number
  images: number
  detections: number
  dim_state: Record<string, { thr: number; enabled: boolean }>
  axes: Record<string, AxisInfo>
}

export interface SweepResult {
  dim: string
  scope: 'evaluated' | 'unjudged'
  xs: number[]
  series: Record<'correct' | 'missed' | 'over' | 'ok' | 'ng', number[]>
  x_max: number
  y_max: number
  ticks: [number, string][]
  decimals: number
  step: number
  label: string
  no_gt: boolean
}

export interface MetricsResult {
  scope: 'evaluated' | 'unjudged'
  precision?: number | null
  recall?: number | null
  ok_fp_per_img?: number | null
  tp?: number
  fp?: number
  ng_img?: number
  ok_img?: number
}

export interface ResultEntry {
  file: string
  path: string
  width: number
  height: number
  detections: Detection[]
  image_score?: number
  classifications?: { label: string; score: number }[]
  /** 分数语义（异常 z 等；统一结果 JSON 追加键，旧结果缺省 undefined） */
  score_semantics?: ScoreSemantics
}

export interface ReviewDoneEvent {
  images: number
  detections: number
  task: string
  gt_available: boolean
  gt_skipped_shapes: number
}

/** 复判四状态（与桌面端 batch_review 同口径；值=后端 JSON 契约值，
 * 展示文案经 testing:verdict.label.* 映射，勿直接上屏） */
export const VERDICTS = {
  unjudged: '未判',
  ok: '正常',
  missed: '漏检',
  over: '过检',
  unsure: '存疑',
} as const

export type VerdictStatus = (typeof VERDICTS)[keyof typeof VERDICTS]

export interface VerdictStatsEntry {
  count: number
  rate: number
}

export interface VerdictsResult {
  review_path: string
  /** 图片路径 → {status, time}（仅人工覆盖过的图） */
  by_path: Record<string, { status: VerdictStatus; time: string }>
  /** 四状态计数与占比 + _total */
  stats: Record<string, VerdictStatsEntry | number>
}

/** A/B 比对结论（后端 JSON 契约值，展示经 testing:compare.* 映射） */
export const COMPARE_VERDICTS = {
  agree: '一致',
  aBetter: 'A优',
  bBetter: 'B优',
  unjudged: '未评估',
} as const

export type CompareVerdict = (typeof COMPARE_VERDICTS)[keyof typeof COMPARE_VERDICTS]

export interface CompareRecord {
  path: string
  file: string
  gt: number
  gt_available: boolean
  verdict: CompareVerdict
  a: { n: number; hit: number; fp: number }
  b: { n: number; hit: number; fp: number }
}

export interface CompareReply {
  cached?: boolean
  started?: boolean
  pid?: number | null
  summary: { counts: Record<string, number>; samples: Record<string, string[]> }
  records: CompareRecord[]
  model_a: string
  model_b: string
  path: string
}

/** 内置模型条目（training.models；训练表单模型下拉数据源） */
export interface ModelSpec {
  name: string
  task: string
  desc: string
  train_mode: string
  support_k_shot: boolean
  /** 建议学习率（preflight.DEFAULT_LR 同源；free 模型无此键） */
  default_lr?: number
}

/** 逐轮训练日志（引擎 epoch 事件 / metrics.json history 同构） */
export interface TrainEpochLogs {
  epoch: number
  logs: Record<string, number>
}

/** 训练状态快照（training.state；刷新与桥重连恢复用） */
export interface TrainingState {
  running: boolean
  name: string
  run_dir: string
  project?: ProjectSummary
  epochs?: TrainEpochLogs[]
  last_status?: { text: string; frac: number | null }
}

/** 训练记录详情（training.history；metrics.json 投影） */
export interface TrainingHistory {
  run_dir: string
  status: string
  config: Record<string, unknown>
  history: Record<string, number>[]
  final: Record<string, number>
  /** 运行级元数据（memory_patches/ok_source/charset_size 等，旧宿主缺省） */
  meta?: Record<string, unknown>
  /** Loss 曲线自动判读一句话（免训练范式为空，旧宿主缺省） */
  loss_diagnosis?: string
  /** 混淆矩阵（行=真实、列=预测；含背景行列时形状=len(classes)+1） */
  confusion_matrix?: number[][] | null
  classes?: string[]
  error?: string
}

/** 数据集统计（dataset.stats；信息页数据集可视化数据源） */
export interface DatasetStats {
  classes: string[]
  class_counts: Record<string, number>
  n_images: number
  n_labeled: number
  n_ok: number
  n_ignore: number
  widths: number[]
  heights: number[]
  /** 资产统计增强：目标覆盖 + 标注质量（旧宿主缺省 undefined） */
  n_annotated?: number
  n_shapes?: number
  n_small_shapes?: number
  vertex_hist?: Record<string, number>
  vertex_avg?: number
}

/** 增强效果预览（augment.preview；随机数据集图按算子概率掷硬币） */
export interface AugmentPreview {
  data_url: string
  info: { file: string; src_w: number; src_h: number; out_w: number; out_h: number; applied: string[] }
}

/** 智能推荐条目（recommend.settings；宁可不推荐也不能推荐错） */
export interface RecommendItem {
  key: string
  value: unknown
  reason: string
}

/** 数据体检结论（dataset.health；仅提示/警告两档，不阻止训练） */
export interface HealthIssueItem {
  level: 'info' | 'warn'
  code: string
  title: string
  detail: string
  suggestion: string
}

export interface DatasetHealth {
  issues: HealthIssueItem[]
  n_images: number
  classes: string[]
  thresholds: {
    imbalance_share: number
    min_cls_samples: number
    min_det_instances: number
    dup_hamming: number
    dup_scan_cap: number
    size_outlier_mad: number
  }
}

/** 开发者选项（dev.options.get/save；体检与预检阈值，齿轮对话框） */
export interface DevOptions {
  imbalance_share: number
  min_cls_samples: number
  min_det_instances: number
  dup_hamming: number
  dup_scan_cap: number
  size_outlier_mad: number
  preflight_enabled: boolean
  preflight_info_popup: boolean
}

/** 数据网格（dataset.grid；对齐 Qt data_grid 的筛选与状态口径） */
export interface GridEntry {
  path: string
  file: string
  state: 'labeled' | 'clean' | 'unlabeled'
  badge: string
  labels: string[]
  n_ignore: number
  is_ok: boolean
}

export interface GridResult {
  dataset_dir: string
  entries: GridEntry[]
  labels: string[]
  total: number
  visible: number
  error?: string
}

/** 实验对比（compare.data；Qt CompareWindow 四块内容的数据投影） */
export interface CompareData {
  project: string
  records: {
    caption: string
    run_dir: string
    color: string
    config: Record<string, unknown>
    final: Record<string, number>
    history: Record<string, number>[]
    confusion_matrix?: number[][] | null
    classes?: string[]
    duration_text: string
    status: string
    status_text?: string
  }[]
  warnings: string[]
}

/** 推理服务状态（deploy.status；对齐 Qt ServicePanel 状态机） */
export interface DeployStatus {
  status: 'running' | 'starting' | 'stopping' | 'stopped'
  status_text: string
  tip: string
  base_url: string
  host: string
  port: number
  api_key: string
  island_enabled: boolean
  /** 灵动岛上次位置（逻辑像素 [x, y]；从未拖动过为 null） */
  island_pos?: [number, number] | null
  gpu_line: string
  gpu_pct: number | null
  gpu_text: string
  api_list: string[]
  health: Record<string, unknown> | null
  message?: string
}

export interface DeployModelEntry {
  id: string
  alias: string
  kind: 'model' | 'flow'
  device: string
  task: string
  path: string
}

/** 模型加载窗（deploy.models） */
export interface DeployModels {
  running: boolean
  status_text: string
  base_url: string
  models: DeployModelEntry[]
  flows: DeployModelEntry[]
  message?: string
}

/** 模型工具作业状态（tools.state；jobs v1 事件投影） */
export interface ToolsState {
  running: boolean
  kind: string
  frac: number | null
  text: string
  result: string
  error: string
}

/** 数据工具预览/执行返回（tools.dataop） */
export interface DataOpResult {
  ok: boolean
  message: string
  rows?: Record<string, unknown>[]
  count?: number
  result?: Record<string, unknown>
}

// ---- 流程图 / 算子工作台（flow.* 命令族）----

/** 端口定义（flow.node_library nodes.inputs/outputs 元素） */
export interface FlowPortSpec {
  type: string
  required?: boolean
}

/** 参数 schema（节点注册表下发；工作台参数表单渲染源） */
export interface FlowParamSpec {
  label: string
  type: 'int' | 'float' | 'bool' | 'enum' | 'str' | string
  default: unknown
  tooltip?: string
  range?: [number, number] | null
  options?: unknown[] | null
}

/** 算子节点定义 */
export interface FlowNodeDef {
  name: string
  category: string
  desc: string
  inputs: FlowPortSpec[]
  outputs: FlowPortSpec[]
  params: Record<string, FlowParamSpec>
}

/** 自定义算子端口（op.json 的 inputs/outputs 带 name；节点库投影无 name） */
export interface CustomOpPort {
  name: string
  type: string
  required?: boolean
}

/** 自定义算子定义（platform_data/operators/<id>.op.json；对齐 custom_ops schema=1） */
export interface CustomOpDef {
  schema: number
  id: string
  title: string
  description: string
  kind: 'script' | 'composite'
  inputs: CustomOpPort[]
  outputs: CustomOpPort[]
  params: Record<string, FlowParamSpec>
  script?: { code: string }
  composite?: Record<string, unknown>
}

/** 节点库下发（flow.node_library） */
export interface FlowNodeLibrary {
  port_types: Record<string, string>
  nodes: FlowNodeDef[]
}

/** 运行预览（data_url 可为 null：无图可预览时只给说明） */
export interface FlowPreview {
  data_url: string | null
  note: string
}

/** 判定结果（数量判定/布尔判定等；无判定 = null） */
export interface FlowVerdict {
  passed: boolean
  source: string
  detail: string
}

/** 会话运行汇总（FlowSession._summarize 投影） */
export interface FlowRunSummary {
  focus: number | null
  errors: Record<string, string>
  ok_count: number
  total: number
  logs: string
  warnings: string[]
  snapshot_ids: number[]
  verdict: FlowVerdict | null
}

/** 试跑/运行聚合结果（flow.op_run / flow.chain_run / flow.run） */
export interface FlowRunResult {
  summary: FlowRunSummary
  preview: FlowPreview
  snapshot: Record<string, string>
  verdict: FlowVerdict | null
}

/** 组合链步骤入参 */
export interface FlowStepInput {
  op: string
  params?: Record<string, unknown>
}

/** 流程文件条目（flow.list_flows） */
export interface FlowFileInfo {
  name: string
  path: string
  is_xvap: boolean
}

/** 数据路径图片清单（flow.list_images；上限 8000 条截断置标） */
export interface FlowImageList {
  files: string[]
  truncated: boolean
}

/** 单节点预览 + 快照（flow.preview） */
export interface FlowPreviewResult extends FlowPreview {
  snapshot: Record<string, string>
}

/** 流程批量状态（flow.batch_state） */
export interface FlowBatchState {
  running: boolean
  done: number
  total: number
  name: string
  out_dir: string
  error: string
}

/** 流程批量完成事件载荷（flow.batch_done） */
export interface FlowBatchDone {
  out_dir: string
  summary: { total: number; stopped: boolean; failed: number }
}

// ---- 标注平台（annot.* / sam.* / anno.* 命令族）----

/** 单个标注形状 DTO（与 labelme JSON shapes 字段一一对应） */
export interface AnnotShape {
  label: string
  points: number[][]
  shape_type: string
  group_id?: number | null
  flags?: Record<string, unknown>
  description?: string | null
  mask?: string | null
  score?: number
}

/** 数据集清单条目（annot.list） */
export interface AnnotFileEntry {
  path: string
  name: string
  rel: string
  labeled: boolean
  ok: boolean
}

/** 数据集清单（annot.list） */
export interface AnnotListResult {
  root: string
  files: AnnotFileEntry[]
  classes: string[]
}

/** 打开单图结果（annot.open） */
export interface AnnotOpenResult {
  path: string
  width: number
  height: number
  data_url: string
  shapes: AnnotShape[]
  /** 图片级 flags（labelme JSON 顶层，round-trip 保留） */
  flags?: Record<string, unknown>
  /** 其余未知顶层字段（round-trip 保留） */
  other_data?: Record<string, unknown>
  classes: string[]
  /** sidecar 是否有内容（shapes 非空或 flags 任一为真） */
  labeled?: boolean
  corrupt?: boolean
}

/** 保存结果（annot.save） */
export interface AnnotSaveResult {
  ok: boolean
  bytes: number
  mtime: number
  classes: string[]
  /** 空标注保存：sidecar 已删除 */
  deleted?: boolean
  /** 保存后该图是否已标注 */
  labeled?: boolean
}

/** 类别表命令结果（annot.classes） */
export interface AnnotClassesResult {
  ok?: boolean
  classes: string[]
}

/** 归类归档结果（annot.archive） */
export interface AnnotArchiveResult {
  ok: boolean
  moved: boolean
  path: string
}

/** 设为 OK 目录结果（annot.ok_dir） */
export interface AnnotOkDirResult {
  ok: boolean
  renamed: boolean
  dir: string
}

/** SAM 模型条目（sam.models） */
export interface SamModelEntry {
  name: string
  title: string
  available: boolean
  message: string
}

/** SAM 模型清单与推理承载（sam.models） */
export interface SamModelsResult {
  models: SamModelEntry[]
  backend: string
}

/** 图像编码结果（sam.encode） */
export interface SamEncodeResult {
  token: string
  model: string
  width: number
  height: number
}

/** 点提示解码结果（sam.decode） */
export interface SamDecodeResult {
  mask_png_b64: string | null
  bbox: number[] | null
  score: number
  polygon: number[][]
  /** 全部外部轮廓（最大连通域优先；largest_only=false 时含多个） */
  polygons?: number[][][]
}

/** SAM 推理参数（sam.params） */
export interface SamParams {
  mask_threshold: number | null
  pick: 'auto' | 'anchor' | 'score'
  device: 'auto' | 'cpu' | 'cuda'
  half: boolean
}

/** SAM 参数读取/更新结果 */
export interface SamParamsResult {
  params: SamParams
}

/** 标注平台偏好（annot.prefs_get / annot.prefs_set） */
export interface AnnotPrefsResult {
  prefs: Record<string, unknown>
}

/** 单张智能标注结果（annot.smart_single） */
export interface AnnotSmartSingleResult {
  shapes: AnnotShape[]
  count: number
  task: string
}

/** 批量预标注启动结果（anno.batch_start） */
export interface AnnoBatchStartResult {
  job_id: string
}

/** 批量预标注作业结果（anno.done） */
export interface AnnoBatchResult {
  total?: number
  annotated?: number
  skipped?: number
  cancelled?: boolean
  failed?: number
  /** 逐图摘要（后端 annotate 透传；前端判断当前图是否被批量更新） */
  images?: { image: string; shapes: number; error: string }[]
}
