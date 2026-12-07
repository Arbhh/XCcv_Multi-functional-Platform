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
  host: 'qt' | 'dev'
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
  task: string
  task_label: string
  classes: string[]
  device: string
  score_semantics: ScoreSemantics
  /** pt=常规权重 / trt=TensorRT 引擎 / ov=OpenVINO 模型 */
  form: 'pt' | 'trt' | 'ov'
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
}

export interface ReviewDoneEvent {
  images: number
  detections: number
  task: string
  gt_available: boolean
  gt_skipped_shapes: number
}

/** 复判四状态（与桌面端 batch_review 同口径） */
export type VerdictStatus = '未判' | '正常' | '漏检' | '过检' | '存疑'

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

export interface CompareRecord {
  path: string
  file: string
  gt: number
  gt_available: boolean
  verdict: '一致' | 'A优' | 'B优' | '未评估'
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
