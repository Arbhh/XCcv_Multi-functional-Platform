/**
 * 模拟传输：浏览器内实现桥命令契约（无本地应用时的开发与端到端验证）。
 *
 * 经 ?bridge=mock 启用。命令集、事件名与信封形态与真实桥一致，数据为
 * 确定性合成值——仅作页面交互的测试替身。
 */
import type { CommandName } from '../commands'
import { COMMAND_NAMES } from '../commands'
import type { CompareRecord, ModelInfo, PredictionResult, ScoreSemantics, VerdictStatus } from '../contracts'
import type { BridgeError, Transport, TransportHooks } from '../types'
import { renderMockImage } from './images'
import {
  MOCK_CLASSES, MOCK_IMAGE_ROOT, MOCK_PROJECTS, MOCK_REVIEW_ROOT, MOCK_RUNS, MOCK_WEIGHTS,
  classFor, mockImageFiles, mockReviewPaths, objectsFor,
} from './scene'

/** 性能探针用 4K 图（仅标注数据集末尾可见，不进其它域数据） */
const MOCK_ANNOT_4K = `${MOCK_IMAGE_ROOT}/perf_4k.png`
import { buildMockStats, mockGroups, mockMetrics, mockSummary, mockSweep, type MockDet, type MockStats } from './stats'

type Emit = (name: string, data: unknown) => void
type Args = Record<string, unknown>

const sleep = (ms: number) => new Promise<void>((resolve) => window.setTimeout(resolve, ms))

class MockFail extends Error {
  code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
  }
}

const CONF_SEMANTICS: ScoreSemantics = { key: 'conf', name: '置信度', range: [0, 1], higher: '分数越高越可信' }
const Z_SEMANTICS: ScoreSemantics = { key: 'z', name: '图像分数', range: [0, null], higher: '分数越高越异常' }

const STATUS_TEXT: Record<string, string> = {
  completed: '已完成', interrupted: '已中断', failed: '失败', running: '训练中', unknown: '未知',
}

const TASK_LABELS: Record<string, string> = {
  detection: '目标检测', segmentation: '实例分割', classification: '图像分类',
  anomaly: '无监督异常检测', ocr: '文字识别',
}

/** 训练模拟模型清单（按任务；训练表单下拉数据源） */
const MOCK_MODELS: Record<string, {
  name: string; task: string; desc: string; train_mode: string; support_k_shot: boolean
  default_lr?: number
}[]> = {
  detection: [
    { name: 'yolo11n', task: 'detection', desc: 'YOLO11n 目标检测（轻量）', train_mode: 'epoch', support_k_shot: false, default_lr: 0.01 },
    { name: 'fasterrcnn', task: 'detection', desc: 'Faster R-CNN（工业优化）', train_mode: 'epoch', support_k_shot: false, default_lr: 0.005 },
  ],
  segmentation: [
    { name: 'yolo11n-seg', task: 'segmentation', desc: 'YOLO11n-seg 实例分割', train_mode: 'epoch', support_k_shot: false, default_lr: 0.01 },
    { name: 'maskrcnn18', task: 'segmentation', desc: 'Mask R-CNN 18（工业优化）', train_mode: 'epoch', support_k_shot: false, default_lr: 0.005 },
  ],
  classification: [
    { name: 'resnet18', task: 'classification', desc: 'ResNet18 图像分类', train_mode: 'epoch', support_k_shot: false, default_lr: 0.001 },
  ],
  anomaly: [
    { name: 'patchcore', task: 'anomaly', desc: 'PatchCore 异常检测（无监督，OK 图训练）', train_mode: 'free', support_k_shot: false },
    { name: 'cif', task: 'anomaly', desc: 'CIF 异常检测（少样本超图，DINO 特征）', train_mode: 'free', support_k_shot: false },
    { name: 'subspacead', task: 'anomaly', desc: 'SubspaceAD 无监督异常检测（免训练范式）', train_mode: 'free', support_k_shot: true },
  ],
  ocr: [
    { name: 'crnn', task: 'ocr', desc: 'CRNN 文字识别', train_mode: 'epoch', support_k_shot: false, default_lr: 0.001 },
  ],
}

/** 项目全量参数默认值（project.get params 投影；与 Project dataclass 缺省对齐） */
function mockDefaultParams(): Record<string, unknown> {
  return {
    model_name: '', augment_ops: { resize: { width: 640, height: 640 } }, augment_probs: {},
    val_ratio: 0.2, train_ratio: 0.8, multiply_factor: 1, batch_size: 8, epochs: 50,
    learning_rate: 0.001, weight_decay: 0.0001, eval_interval: 1, device: 'auto', workers: 4,
    use_pretrained: true, industrial_opt: true, transfer_file: '', patience: 10,
    freeze_backbone: false, rpn_reduced: false, use_amp: true, mask_head_light: false,
    slim_head: false, anchor_small: false, rcnn_optimizer: 'adamw', rcnn_learning_rate: 0,
    rcnn_weight_decay: 0.05, train_input: 0, tiling: false, tile_size: 640,
    group_split: false, use_negatives: true, p2_head: false, color_mode: 'color',
    deterministic: false, tf32: true, save_epoch_weights: true, k_shot: 4, aug_count: 30,
  }
}

/** 合成训练历史（历史详情；曲线收敛形态，与实时模拟同公式）。
 * 含评估指标六键（YOLO/R-CNN 口径）——图表元素下拉框选项数据源。 */
function fabricateHistory(n: number): Record<string, number>[] {
  const out: Record<string, number>[] = []
  for (let e = 1; e <= n; e++) {
    const q = (x: number): number => Math.round(x * 10000) / 10000
    out.push({
      epoch: e,
      train_loss: Math.max(0.02, 2.2 / (1 + e * 0.55)),
      val_loss: Math.max(0.05, 1.8 / (1 + e * 0.5)),
      val_top1: Math.min(0.97, Math.round((0.35 + e * 0.06) * 10000) / 10000),
      map_loose: q(Math.min(0.9, 0.2 + e * 0.045)),
      mar_loose: q(Math.min(0.85, 0.15 + e * 0.04)),
      map50: q(Math.min(0.92, 0.25 + e * 0.042)),
      map50_95: q(Math.min(0.7, 0.12 + e * 0.033)),
      precision: q(Math.min(0.95, 0.3 + e * 0.04)),
      recall: q(Math.min(0.88, 0.18 + e * 0.038)),
    })
  }
  return out
}

/** 复判四状态统计（建议状态兜底未标记的图；与桌面端 review_stats 同口径） */
function mockVerdictStats(
  per_image: MockStats['per_image'],
  verdicts: Record<string, { status: VerdictStatus }>,
): Record<string, { count: number; rate: number } | number> {
  const order: VerdictStatus[] = ['未判', '正常', '漏检', '过检', '存疑']
  const counts: Record<string, number> = Object.fromEntries(order.map((s) => [s, 0]))
  for (const p of per_image) {
    const marked = verdicts[p.path]?.status
    let status = marked
    if (!status) {
      const gt = p.gt ?? 0
      const missed = p.missed ?? 0
      const fp = p.fp ?? 0
      status = !gt ? '未判' : missed ? '漏检' : fp ? '过检' : '正常'
    }
    counts[status] = (counts[status] ?? 0) + 1
  }
  const total = per_image.length
  const out: Record<string, { count: number; rate: number } | number> = { _total: total }
  for (const s of order) out[s] = { count: counts[s], rate: total ? Math.round((counts[s] / total) * 10000) / 10000 : 0 }
  return out
}

function taskOf(path: string): 'segmentation' | 'classification' | 'anomaly' {
  if (/anom/i.test(path)) return 'anomaly'
  if (/cls|resnet/i.test(path)) return 'classification'
  return 'segmentation'
}

/** 椭圆轮廓环（扁平坐标数组） */
function ellipseRings(cx: number, cy: number, w: number, h: number): number[][] {
  const pts: number[] = []
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2
    pts.push(Math.round(cx + (Math.cos(a) * w) / 2), Math.round(cy + (Math.sin(a) * h) / 2))
  }
  return [pts]
}

const MOCK_PREFS_KEY = 'xccv.mock.prefs'

export class MockState {
  lang: 'zh' | 'en' = 'zh'
  theme: 'light' | 'dark' = 'light'
  model: ModelInfo | null = null

  constructor() {
    // 平台共享偏好跨窗口/重启持久；mock 以 sessionStorage 同语义恢复——
    // 否则 reload 后 bootstrap 返回工厂默认，会把本地已切换的偏好覆盖回去
    try {
      const raw = window.sessionStorage.getItem(MOCK_PREFS_KEY)
      if (raw) {
        const p = JSON.parse(raw) as { lang?: string; theme?: string }
        if (p.lang === 'zh' || p.lang === 'en') this.lang = p.lang
        if (p.theme === 'light' || p.theme === 'dark') this.theme = p.theme
      }
    } catch {
      // 存储不可用：按工厂默认
    }
  }

  /** 壳界面偏好（system.set_prefs 写入的键，与会话内 theme/lang 分开存放） */
  private shellPrefs: Record<string, unknown> = {}

  private savePrefs(): void {
    try {
      window.sessionStorage.setItem(
        MOCK_PREFS_KEY, JSON.stringify({ lang: this.lang, theme: this.theme }))
    } catch {
      // 同上
    }
  }
  private images = mockImageFiles()
  /** 标注模拟：内存形状库（path → shapes）、类别表、SAM token 与批量作业 */
  private annotShapes: Record<string, Record<string, unknown>[]> = {}
  private annotClasses: string[] = ['黑点', '毛丝']
  private annotPrefs: Record<string, unknown> = {}
  private samParamState: Record<string, unknown> = {
    mask_threshold: 0.0, pick: 'auto', device: 'auto', half: true,
  }
  private samTokens: Record<string, { model: string; width: number; height: number }> = {}
  // 模拟“未下载权重”：首次选用时由 sam.encode 补齐（对齐桥端自动下载口径）
  private samDownloaded = new Set<string>(['Sam2 (balanced)', 'Sam2.1-S (精度+)'])
  private annoBatchTimer: number | null = null
  private annoBatchJobId = ''
  private batchRunning = false
  private batchTimer: number | null = null
  private reviewRunning = false
  private reviewTimer: number | null = null
  private predictTimer: number | null = null
  private stats: MockStats | null = null
  private reviewMeta = { weights: '', dataset: '', project: '', conf: 0.25, iou: 0.2 }
  private verdicts: Record<string, { status: VerdictStatus; time: string }> = {}
  private projects = MOCK_PROJECTS.map((p, i) => ({
    ...p,
    created_at: (p as { created_at?: string }).created_at ?? `2026-11-${20 - i} 10:00:00`,
    updated_at: (p as { updated_at?: number }).updated_at ?? Math.floor(Date.now() / 1000) - (i + 1) * 86400,
  }))
  private projectParams: Record<string, Record<string, unknown>> = {}
  private trainTimer: number | null = null
  private trainState: {
    name: string; runDir: string; epoch: number; planned: number
    history: Record<string, number>[]
  } | null = null
  private trainHistories: Record<string, {
    status: string; config: Record<string, unknown>
    history: Record<string, number>[]; final: Record<string, number>
  }> = {}
  private deployRunning = false
  private deployHost = '127.0.0.1'
  /** 开发者选项（training.dev_options_get/save 往返载体） */
  private devOptions = {
    imbalance_share: 0.05, min_cls_samples: 15, min_det_instances: 30,
    dup_hamming: 4, dup_scan_cap: 2000, size_outlier_mad: 3.0,
    preflight_enabled: true, preflight_info_popup: true,
  }
  private deployPort = 8600
  private deployKey = 'mock-xccv-key'
  private deployModels: { id: string; alias: string; kind: 'model' | 'flow'; device: string; task: string; path: string }[] = []
  private toolsJob = { running: false, kind: '', frac: 0 as number | null, text: '', result: '', error: '' }
  /** 流程批量模拟（flow.batch；进度事件 + 完成事件） */
  private flowBatchRunning = false
  private flowBatchTimer: number | null = null

  /** 自定义算子内存态（flow.custom_*；模拟 platform_data/operators） */
  private customOps: Record<string, Record<string, unknown>> = {}

  /** 流程画布/工作台假节点库（含 int/bool 参数 schema） */
  private static flowNodes() {
    return [
      {
        name: 'image_loader', category: '图像源', desc: '读入图片（流程图像来源）',
        inputs: [], outputs: [{ type: 'image' }],
        params: {
          path: { label: '图片路径', type: 'str', default: '', tooltip: '待读入图片路径' },
          is_grayscale: { label: '灰度读入', type: 'bool', default: false, tooltip: '按灰度读入' },
        },
      },
      {
        name: 'binarize', category: '预处理', desc: '灰度二值化（global/otsu/adaptive）',
        inputs: [{ type: 'image', required: true }], outputs: [{ type: 'image' }],
        params: {
          block: { label: '块大小', type: 'int', default: 31, tooltip: '自适应阈值块大小', range: [3, 255], options: null },
          invert: { label: '反相', type: 'bool', default: false, tooltip: '黑白反转' },
        },
      },
      {
        name: 'region_area', category: '测量', desc: '区域面积测量（输出数值结果）',
        inputs: [{ type: 'image', required: true }], outputs: [{ type: 'number' }],
        params: {},
      },
    ]
  }

  /** 假运行结果（预览用 mock 渲染图；summary 全 ok） */
  private static flowResult(path: string) {
    const src = renderMockImage(path || `${MOCK_IMAGE_ROOT}/1_pred.jpg`, 0, 85)
    return {
      summary: {
        focus: null, errors: {}, ok_count: 2, total: 2,
        logs: '[binarize(#2)] 模拟运行完成', warnings: [], snapshot_ids: [2],
        verdict: { passed: true, source: 'count_check', detail: '数量判定 OK' },
      },
      preview: { data_url: src.data_url, note: '输出图像「out」 1600×1200' },
      snapshot: {},
      verdict: { passed: true, source: 'count_check', detail: '数量判定 OK' },
    }
  }


  /** 训练模拟收尾：落"metrics"并按语义发事件（done/failed/cancelled） */
  private finishTraining(
    kind: 'done' | 'failed' | 'cancelled', emit: Emit,
  ): void {
    if (this.trainTimer !== null) {
      window.clearInterval(this.trainTimer)
      this.trainTimer = null
    }
    const st = this.trainState
    this.trainState = null
    if (!st) return
    this.trainHistories[st.runDir] = {
      status: kind === 'cancelled' ? 'interrupted' : kind === 'done' ? 'completed' : 'failed',
      config: { model_name: 'resnet18', epochs: st.planned, batch_size: 8, learning_rate: 0.001 },
      history: st.history,
      final: st.history.length
        ? { final_val_top1: st.history[st.history.length - 1].val_top1 ?? 0 }
        : {},
    }
    if (kind === 'done') {
      emit('training.done', { ok: true, message: '', name: st.name, run_dir: st.runDir })
    } else if (kind === 'failed') {
      emit('training.failed', { message: '训练失败', name: st.name, run_dir: st.runDir })
    } else {
      emit('training.cancelled', { run_dir: st.runDir, name: st.name })
    }
  }

  async handle(cmd: string, args: Args, emit: Emit): Promise<unknown> {
    await sleep(15 + Math.random() * 35)
    switch (cmd as CommandName) {
      case 'system.bootstrap':
        return {
          lang: this.lang, theme: this.theme, version: '0.8.11-mock', host: 'dev' as const,
          app_root: 'E:/demo', engine_python: 'E:/demo/venv-engine/Scripts/python.exe',
          engine_ready: true, platform: 'win32', commands: [...COMMAND_NAMES],
        }
      case 'system.set_lang': {
        const lang = args.lang
        if (lang !== 'zh' && lang !== 'en') throw new MockFail('bad_args', '语言须为 zh 或 en')
        this.lang = lang
        this.savePrefs()
        emit('system.language', { lang })
        return { lang }
      }
      case 'system.set_theme': {
        const theme = args.theme
        if (theme !== 'light' && theme !== 'dark') throw new MockFail('bad_args', '主题须为 light 或 dark')
        this.theme = theme
        this.savePrefs()
        emit('system.theme', { theme })
        return { theme }
      }
      case 'system.set_prefs': {
        if (args.key !== 'island_enabled' && args.key !== 'island_pos') {
          throw new MockFail('bad_args', '不支持的偏好键')
        }
        this.shellPrefs[String(args.key)] = args.value
        return { key: args.key, value: args.value }
      }
      case 'system.pick_dir':
        await sleep(150)
        return { path: MOCK_IMAGE_ROOT }
      case 'system.pick_file': {
        await sleep(150)
        const kind = args.kind
        if (kind === 'weights') return { path: MOCK_WEIGHTS.seg }
        if (kind === 'image') return { path: this.images[0].path }
        return { path: null }
      }
      case 'system.open_path':
        return { opened: true }
      case 'image.load': {
        const maxSide = Number(args.max_side ?? 0)
        return renderMockImage(String(args.path ?? ''), Number.isFinite(maxSide) ? maxSide : 0, Number(args.quality ?? 85))
      }
      case 'dataset.grid': {
        const ds = String(args.dataset_dir ?? '')
        const all = this.images.map((f, i) => ({
          path: f.path, file: f.name,
          state: i % 5 === 0 ? 'unlabeled' : i % 7 === 0 ? 'clean' : 'labeled',
          badge: i % 7 === 0 ? '[OK]' : i % 11 === 0 ? '⊘2' : '',
          labels: i % 5 === 0 ? [] : ['defect_a'], n_ignore: i % 11 === 0 ? 2 : 0,
          is_ok: i % 7 === 0,
        }))
        const shown = all.filter((e) => {
          if (args.label && !e.labels.includes(String(args.label))) return false
          if (args.only_ok && !e.is_ok) return false
          if (args.only_unlabeled && e.state !== 'unlabeled') return false
          if (args.only_ignore && e.n_ignore <= 0) return false
          return true
        })
        return { dataset_dir: ds, entries: shown, labels: ['defect_a', 'defect_b'],
                 total: all.length, visible: shown.length }
      }
      case 'compare.data': {
        const dirs = (args.run_dirs as string[]) ?? []
        const colors = ['#11809c', '#e8853d', '#2e8b57']
        return {
          project: String(args.project ?? ''),
          records: dirs.map((d, i) => ({
            caption: `${d.split('/').pop()}`, run_dir: d, color: colors[i % colors.length],
            config: { model_name: d.split('_').pop() ?? 'yolo11n', epochs: 15, batch_size: 8,
                      learning_rate: 0.001, train_ratio: 0.8, val_ratio: 0.2 },
            final: { final_val_top1: 0.91, map_loose: 0.88, mar_loose: 0.84 },
            history: fabricateHistory(15), confusion_matrix: [[8, 1], [2, 9]], classes: ['a', 'b'],
            duration_text: '31 分钟', status: 'completed',
          })),
          warnings: [],
        }
      }
      case 'deploy.status':
        return {
          status: this.deployRunning ? 'running' : 'stopped',
          status_text: this.deployRunning
            ? `● 运行中：http://${this.deployHost}:${this.deployPort}`
            : '○ 未运行（启动后供 C# 上位机调用）',
          tip: '', base_url: `http://${this.deployHost}:${this.deployPort}`,
          host: this.deployHost, port: this.deployPort, api_key: this.deployKey,
          island_enabled: true, gpu_line: 'GPU：—', gpu_pct: null, gpu_text: '无 GPU 信息',
          api_list: ['GET  /v1/health', 'POST /v1/infer/image', 'GET  /docs'], health: null,
        }
      case 'deploy.start':
        this.deployRunning = true
        return { ok: true, message: '推理服务已启动' }
      case 'deploy.stop':
        this.deployRunning = false
        return { ok: true, message: '推理服务已停止' }
      case 'deploy.config':
        this.deployHost = String(args.host ?? this.deployHost)
        this.deployPort = Number(args.port ?? this.deployPort)
        return { ok: true, message: '监听配置已保存' }
      case 'deploy.regen_key':
        this.deployKey = `mock-key-${Math.floor(Math.random() * 1e6)}`
        return { ok: true, api_key: this.deployKey, message: 'API Key 已重新生成' }
      case 'deploy.apis':
        return { api_list: ['GET  /v1/health', 'POST /v1/infer/image', 'GET  /docs'] }
      case 'deploy.metrics':
        return { text: '# HELP xccv_requests_total\nrequests_total 128' }
      case 'deploy.models':
        return {
          running: this.deployRunning,
          status_text: this.deployRunning ? '● 推理服务运行中' : '○ 推理服务未运行',
          base_url: `http://${this.deployHost}:${this.deployPort}`,
          models: this.deployModels.filter((m) => m.kind === 'model'),
          flows: this.deployModels.filter((m) => m.kind === 'flow'),
        }
      case 'deploy.model_load': {
        const path = String(args.path ?? '')
        const kind: 'model' | 'flow' = /\.(xvap|json)$/i.test(path) ? 'flow' : 'model'
        const entry = { id: `api-${this.deployModels.length + 1}`,
                        alias: String(args.alias ?? '') || (path.split('/').pop() ?? ''),
                        kind, device: String(args.device ?? 'auto'), task: 'detection', path }
        this.deployModels.push(entry)
        emit('deploy.status_changed', {
          status: this.deployRunning ? 'running' : 'stopped', status_text: '', tip: '',
          base_url: '', host: this.deployHost, port: this.deployPort, api_key: this.deployKey,
          island_enabled: true, gpu_line: '', gpu_pct: null, gpu_text: '', api_list: [], health: null,
        })
        return { ok: true, message: `已加载 ${entry.id}`, model_id: entry.id }
      }
      case 'deploy.model_unload':
        this.deployModels = this.deployModels.filter((m) => m.id !== String(args.id ?? ''))
        return { ok: true, message: '已卸载' }
      case 'deploy.consistency':
        return { ok: true, message: '✔ 一致：本地与服务均 3 个检出（IoU≥0.98、同类别、分数差<0.02）' }
      case 'deploy.csharp':
        return { ok: this.deployRunning, message: this.deployRunning ? 'C# Demo 已启动' : '推理服务未运行' }
      case 'deploy.open_window':
      case 'deploy.island':
      case 'tools.open_window':
      case 'training.open_project_window':
      case 'training.open_compare_window':
      case 'flow.open_canvas':
        return { opened: false, error: '浏览器态无宿主窗' }
      case 'flow.canvas':
        // 画布页仅在桌面壳内使用（自己连回环桥）；模拟态没有画布动作
        return { ok: false }
      case 'flow.node_library': {
        // 自定义算子保存/导入后进入节点库「自定义」分类（与真实桥热重载同口径）
        const customNodes = Object.keys(this.customOps).map((id) => ({
          name: `custom/${id}`, category: '自定义', desc: `自定义算子 ${id}`,
          inputs: [{ type: 'image', required: true }], outputs: [{ type: 'image' }], params: {},
        }))
        return { port_types: { image: '图像', number: '数值' },
                 nodes: [...MockState.flowNodes(), ...customNodes] }
      }
      case 'flow.custom_list':
        return { ops: Object.keys(this.customOps) }
      case 'flow.custom_template': {
        const kind = args.kind === 'composite' ? 'composite' : 'script'
        const def = {
          schema: 1, id: 'my_op', title: '我的算子', description: '自定义算子：请在此描述功能', kind,
          inputs: [{ name: 'image', type: 'image', required: true }],
          outputs: [{ name: 'image', type: 'image' }],
          params: { k: { label: '核数', type: 'int', default: 5, range: [1, 31] } },
          ...(kind === 'script'
            ? { script: { code: 'def run(inputs, params, ctx):\n    return {"image": inputs["image"]}' } }
            : { composite: { graph: { nodes: [], links: [] }, input_map: {}, output_map: {} } }),
        }
        return { definition: def }
      }
      case 'flow.custom_load': {
        const def = this.customOps[String(args.op_id ?? '')]
        if (!def) throw new MockFail('not_found', '自定义算子不存在')
        return { definition: def }
      }
      case 'flow.custom_save': {
        const def = args.definition as Record<string, unknown> | undefined
        if (!def || !def.id) throw new MockFail('bad_args', '算子定义缺少 id')
        this.customOps[String(def.id)] = def
        return { id: String(def.id) }
      }
      case 'flow.custom_import': {
        const name = String(args.path ?? `${MOCK_IMAGE_ROOT}/my_imported_op.xcvop`).split(/[\\/]/).pop() ?? 'custom_op'
        const id = name.replace(/\.xcvop$/i, '')
        this.customOps[id] = {
          schema: 1, id, title: id, description: '导入的自定义算子', kind: 'script',
          inputs: [{ name: 'image', type: 'image', required: true }],
          outputs: [{ name: 'image', type: 'image' }], params: {},
          script: { code: 'def run(inputs, params, ctx):\n    return {"image": inputs["image"]}' },
        }
        return { id }
      }
      case 'flow.custom_reload':
        return { count: Object.keys(this.customOps).length,
                 loaded: Object.keys(this.customOps), errors: [] }
      case 'flow.op_run':
      case 'flow.chain_run':
        return MockState.flowResult(String(args.image ?? ''))
      case 'flow.preview':
        return {
          data_url: renderMockImage(`${MOCK_IMAGE_ROOT}/1_pred.jpg`, 0, 85).data_url,
          note: '输出图像「out」 1600×1200', snapshot: {},
        }
      case 'flow.list_flows':
        return { flows: [
          { name: '检出流程.json', path: 'E:/demo/flow/检出流程.json', is_xvap: false },
          { name: 'flow_20261209.xvap', path: 'E:/demo/flow/flow_20261209.xvap', is_xvap: true },
        ] }
      case 'flow.list_images': {
        const query = String(args.search ?? '').toLowerCase()
        const files = this.images
          .map((f) => `${f.rel_dir ? `${f.rel_dir}/` : ''}${f.name}`)
          .filter((rel) => !query || rel.toLowerCase().includes(query))
        return { files, truncated: false }
      }
      case 'flow.image_data':
        return { data_url: renderMockImage(String(args.path ?? ''), 1600, 85).data_url }
      case 'flow.run':
        return MockState.flowResult(String(args.image ?? ''))
      case 'flow.batch': {
        if (this.flowBatchRunning) throw new MockFail('busy', '批量运行正在进行中')
        const total = 6
        const outDir = `E:/demo/flow/批量结果_${new Date().toISOString().slice(0, 19).replace(/[-:T]/g, '')}`
        this.flowBatchRunning = true
        let done = 0
        const tick = () => {
          if (!this.flowBatchRunning) return
          done += 1
          emit('flow.batch_progress', { done, total, name: `IMG_${done}.jpg` })
          if (done >= total) {
            this.flowBatchRunning = false
            this.flowBatchTimer = null
            emit('flow.batch_done', {
              out_dir: outDir,
              summary: { total, stopped: false, failed: 0 },
            })
            return
          }
          this.flowBatchTimer = window.setTimeout(tick, 120)
        }
        this.flowBatchTimer = window.setTimeout(tick, 200)
        return { started: true, total, out_dir: outDir }
      }
      case 'flow.batch_stop': {
        if (!this.flowBatchRunning) return { stopped: false }
        this.flowBatchRunning = false
        if (this.flowBatchTimer !== null) window.clearTimeout(this.flowBatchTimer)
        this.flowBatchTimer = null
        emit('flow.batch_done', {
          out_dir: 'E:/demo/flow', summary: { total: 0, stopped: true, failed: 0 },
        })
        return { stopped: true }
      }
      case 'flow.batch_state':
        return this.flowBatchRunning
          ? { running: true, done: 1, total: 6, name: 'IMG_1.jpg', out_dir: 'E:/demo/flow', error: '' }
          : { running: false, done: 0, total: 0, name: '', out_dir: '', error: '' }
      case 'flow.pack':
        return { ok: true, message: '已打包 flow.xvap（纯算子流程，不含模型）', path: 'E:/demo/flow/flow.xvap' }
      case 'flow.unpack':
        return { flow_path: 'E:/demo/flow/flow_20261209.json', flow_dir: 'E:/demo/flow/流程模型' }
      case 'flow.new_flow': {
        const stamp = new Date().toISOString().slice(0, 19).replace(/[-:T]/g, '')
        return { path: `${String(args.dir ?? 'E:/demo/flow')}/flow_${stamp}.json` }
      }
      case 'tools.state':
        return { ...this.toolsJob }
      case 'tools.prune':
      case 'tools.export': {
        if (this.toolsJob.running) throw new MockFail('busy', '同类工具任务已在运行')
        const kind = cmd === 'tools.prune' ? 'prune' : 'export'
        this.toolsJob = { running: true, kind, frac: 0, text: '准备中', result: '', error: '' }
        let step = 0
        if (kind === 'export') {
          // TRT 构建哨兵：桥层把引擎层 frac=-1 转 null（不确定时长）
          // —— UI 应显示"构建中…"动画条而非 0%（回归锁）
          window.setTimeout(() => {
            this.toolsJob.frac = null
            this.toolsJob.text = 'TensorRT 引擎构建中（1~10 分钟，取决于模型规模）…'
            emit('tools.progress', { kind, frac: null, text: this.toolsJob.text })
          }, 60)
        }
        const timer = window.setInterval(() => {
          step += 1
          this.toolsJob.frac = step / 5
          this.toolsJob.text = `处理中 ${step}/5`
          emit('tools.progress', { kind, frac: this.toolsJob.frac, text: this.toolsJob.text })
          if (step >= 5) {
            window.clearInterval(timer)
            this.toolsJob = { running: false, kind, frac: 1, text: '完成', result: '工具任务已完成', error: '' }
            emit('tools.done', { kind, result: this.toolsJob.result })
          }
        }, kind === 'export' ? 400 : 220)
        return { started: true }
      }
      case 'tools.cancel':
        this.toolsJob = { running: false, kind: this.toolsJob.kind, frac: null, text: '已取消', result: '', error: '' }
        return { cancelled: true }
      case 'tools.dataop': {
        const action = String(args.action ?? 'preview')
        const rows = [{ file: 'demo_1.jpg', label: '划痕', count: 3 }]
        if (action === 'preview') return { ok: true, message: `预览 ${rows.length} 条`, rows, count: rows.length }
        return { ok: true, message: '执行完成：1 个文件 / 3 处命中', count: 1, result: { files: 1 } }
      }
      case 'project.list':
        return { projects: this.projects }
      case 'project.delete': {
        const name = String(args.name ?? '')
        const idx = this.projects.findIndex((p) => p.name === name)
        if (idx < 0) throw new MockFail('not_found', `项目读取失败：${name}`)
        this.projects.splice(idx, 1)
        delete this.projectParams[name]
        return { deleted: name }
      }
      case 'dataset.stats': {
        const name = String(args.name ?? '')
        if (!this.projects.some((p) => p.name === name)) {
          throw new MockFail('not_found', `项目读取失败：${name}`)
        }
        return {
          classes: MOCK_CLASSES.segmentation ?? [],
          class_counts: { defect_a: 48, defect_b: 22, defect_c: 15 },
          n_images: 96, n_labeled: 85, n_ok: 11, n_ignore: 3,
          widths: [640, 640, 800, 600, 640, 720],
          heights: [480, 480, 600, 450, 480, 540],
          n_annotated: 72, n_shapes: 85, n_small_shapes: 9,
          vertex_hist: { '2': 21, '3-4': 14, '5-6': 30, '7-8': 12, '9-12': 6, '13+': 2 },
          vertex_avg: 5.4,
        }
      }
      case 'dataset.health': {
        const name = String(args.name ?? '')
        if (!this.projects.some((p) => p.name === name)) {
          throw new MockFail('not_found', `项目读取失败：${name}`)
        }
        return {
          issues: [
            { level: 'warn', code: 'imbalance', title: '类别数量不均衡',
              detail: '最少类「defect_c」15 个，仅占整体 12.4%（阈值 5% 界内示例）。',
              suggestion: '工业场景建议开启「工业场景优化」；可能时补充稀少类别样本。' },
            { level: 'info', code: 'duplicates', title: '疑似重复图',
              detail: '2 张图片高度相似（1_pred.jpg ↔ 4_pred.jpg）。',
              suggestion: '确认冗余后删除副本可降低过拟合风险。' },
          ],
          n_images: 96, classes: MOCK_CLASSES.segmentation ?? [],
          thresholds: {
            imbalance_share: 0.05, min_cls_samples: 15, min_det_instances: 30,
            dup_hamming: 4, dup_scan_cap: 2000, size_outlier_mad: 3.0,
          },
        }
      }
      case 'training.dev_options_get':
        return { options: { ...this.devOptions } }
      case 'training.dev_options_save': {
        const raw = (args.options ?? {}) as Record<string, unknown>
        const merged = { ...this.devOptions }
        for (const k of Object.keys(merged) as (keyof typeof merged)[]) {
          if (k in raw) (merged as Record<string, unknown>)[k] = raw[k]
        }
        this.devOptions = merged
        return { options: { ...merged } }
      }
      case 'system.launch_annotation':
      case 'system.launch_platform':
        return { opened: false, error: '浏览器态无宿主窗' }
      case 'home.recent_projects': {
        const now = Date.now() / 1000
        return {
          projects: [
            { name: '示例-金属板检测', task: 'detection', mtime: now - 86400 },
            { name: 'test', task: 'segmentation', mtime: now - 86400 * 3 },
          ],
        }
      }
      case 'augment.preview': {
        const src = renderMockImage(`${MOCK_IMAGE_ROOT}/1_pred.jpg`, 0, 85)
        return {
          data_url: src.data_url,
          info: { file: '1_pred.jpg', src_w: src.orig_width, src_h: src.orig_height,
                  out_w: 640, out_h: 480, applied: ['resize', 'random_flip_h'] },
        }
      }
      case 'training.preflight': {
        // 默认无提示/警告：启动直接放行（预检交互由专项用例覆盖）
        return { findings: [], warning: false }
      }
      case 'recommend.settings': {
        const name = String(args.name ?? '')
        if (!this.projects.some((p) => p.name === name)) {
          throw new MockFail('not_found', `项目读取失败：${name}`)
        }
        return { recommendations: [
          { key: 'freeze_backbone', value: true, reason: '最大类别样本仅 48（<500）：冻结骨干可降低过拟合并提速 40~60%' },
          { key: 'industrial_opt', value: true, reason: '小样本工业场景建议开启工业优化（注意力 + 改进损失）' },
        ] }
      }
      case 'project.get': {
        const name = String(args.name ?? '')
        const project = this.projects.find((p) => p.name === name)
        if (!project) throw new MockFail('not_found', `项目读取失败：${name}`)
        return {
          project, has_flow: true,
          // 既有项目参数：默认模板 + 卡片自带模型名（信息页模型下拉回显）
          params: { ...mockDefaultParams(), model_name: project.model_name },
          runs: MOCK_RUNS.map((r, i) => ({
            name: r.name, run_dir: `${project.model_dir}/${r.name}`, status: r.status,
            status_text: STATUS_TEXT[r.status] ?? r.status, start_time: r.start_time, end_time: r.end_time,
            duration_sec: r.status === 'completed' ? 1872 : r.status === 'interrupted' ? 866 : null,
            epochs_done: r.epochs_done, epochs_planned: r.epochs_planned,
            progress: r.status === 'completed' ? 1 : r.epochs_done / r.epochs_planned,
            model_name: r.name.split('_').slice(2).join('_'), has_best: i !== 2,
          })),
        }
      }
      case 'project.create': {
        const name = String(args.name ?? '').trim()
        if (!name || this.projects.some((p) => p.name === name)) {
          throw new MockFail('bad_args', '项目名称不能为空，或已存在同名项目')
        }
        const task = String(args.task ?? 'detection')
        const modelDir = String(args.model_dir ?? '') || `E:/demo/projects/${name}/models`
        const project = {
          name, task,
          task_label: TASK_LABELS[task] ?? task,
          dataset_dir: String(args.dataset_dir ?? ''),
          model_dir: modelDir,
          model_name: String(args.model_name ?? ''),
          created_at: new Date().toLocaleString(),
          updated_at: Math.floor(Date.now() / 1000),
        }
        this.projects.unshift(project)
        if (project.model_name) {
          this.projectParams[name] = { ...mockDefaultParams(), model_name: project.model_name }
        }
        return { project }
      }
      case 'project.save': {
        const name = String(args.name ?? '')
        if (!this.projects.some((p) => p.name === name)) {
          throw new MockFail('not_found', `项目读取失败：${name}`)
        }
        const params = (args.params ?? {}) as Record<string, unknown>
        const prev = this.projectParams[name] ?? mockDefaultParams()
        this.projectParams[name] = { ...prev, ...params }
        const proj = this.projects.find((p) => p.name === name)
        if (proj && typeof params.model_name === 'string') proj.model_name = params.model_name
        return { project: proj, applied: Object.keys(params) }
      }
      case 'training.models': {
        const task = String(args.task ?? 'detection')
        return { models: MOCK_MODELS[task] ?? [] }
      }
      case 'training.start': {
        const name = String(args.name ?? '')
        const proj = this.projects.find((p) => p.name === name)
        if (!proj) throw new MockFail('not_found', `项目读取失败：${name}`)
        if (this.trainTimer !== null) {
          throw new MockFail('busy', '已有训练任务在运行（并发互斥），请等待其结束后再开始')
        }
        const planned = 12
        const runDir = `${proj.model_dir}/20261208_100000_${proj.model_name || 'resnet18'}`
        this.trainState = { name, runDir, epoch: 0, planned, history: [] }
        // 开发态模拟「未下载权重先下载再训练」：下载阶段 status.frac 到 100%
        // 后暂停，再发轮次事件——用于验证进度条不把下载进度当训练进度。
        const simulateDownload = new URLSearchParams(window.location.search)
          .get('mockTrainDownload') === '1'
        const startTraining = () => {
          this.trainTimer = window.setInterval(() => {
            const st = this.trainState
            if (!st) return
            st.epoch += 1
            const logs = {
              train_loss: Math.max(0.02, 2.2 / (1 + st.epoch * 0.55)),
              val_loss: Math.max(0.05, 1.8 / (1 + st.epoch * 0.5)),
              map50: Math.min(0.97, Math.round((0.35 + st.epoch * 0.06) * 10000) / 10000),
              recall: Math.min(0.95, Math.round((0.25 + st.epoch * 0.05) * 10000) / 10000),
            }
            st.history.push({ epoch: st.epoch, ...logs })
            emit('training.status', { text: '', frac: st.epoch / st.planned })
            emit('training.epoch', { epoch: st.epoch, logs })
            if (st.epoch >= st.planned) this.finishTraining('done', emit)
          }, 260)
        }
        if (simulateDownload) {
          emit('training.status', { text: '正在下载预训练权重', frac: 0.4 })
          window.setTimeout(
            () => emit('training.status', { text: '正在下载预训练权重', frac: 1 }),
            200)
          window.setTimeout(startTraining, 1200)
        } else {
          startTraining()
        }
        return { name, run_dir: runDir, pid: 4321 }
      }
      case 'training.stop': {
        if (this.trainTimer === null) return { stopped: false }
        this.finishTraining('cancelled', emit)
        return { stopped: true }
      }
      case 'training.delete_run':
        return { deleted: String(args.run_dir ?? '') }
      case 'training.state': {
        const st = this.trainState
        if (!st) return { running: false, name: '', run_dir: '', epochs: [] }
        return {
          running: true, name: st.name, run_dir: st.runDir,
          epochs: st.history.map((h, i) => ({ epoch: i + 1, logs: h })),
          last_status: { text: '', frac: st.epoch / st.planned },
        }
      }
      case 'training.history': {
        const runDir = String(args.run_dir ?? '')
        const own = this.trainHistories[runDir]
        if (own) return { run_dir: runDir, ...own }
        return {
          run_dir: runDir, status: 'completed',
          config: { model_name: 'resnet18', epochs: 15, batch_size: 8, learning_rate: 0.001 },
          history: fabricateHistory(15),
          final: { final_val_top1: 0.912, best_val_top1: 0.927,
                   map50: 0.562, map_loose: 0.481, map50_95: 0.397, mar_loose: 0.5,
                   precision: 0.892, recall: 0.333 },
          confusion_matrix: [[3, 9], [2, 46]],
          classes: ['磨伤'],
          error: '',
        }
      }
      case 'testing.list_images': {
        const folder = String(args.folder ?? '')
        if (folder.startsWith(MOCK_IMAGE_ROOT)) {
          return { root: MOCK_IMAGE_ROOT, count: this.images.length, files: this.images }
        }
        if (!folder) throw new MockFail('bad_args', `文件夹不存在：${folder}`)
        const files = Array.from({ length: 12 }, (_, i) => ({
          path: `${folder}/IMG_${String(i + 1).padStart(4, '0')}.jpg`, name: `IMG_${String(i + 1).padStart(4, '0')}.jpg`, rel_dir: '',
        }))
        return { root: folder, count: files.length, files }
      }
      case 'testing.load_model': {
        await sleep(650)
        const path = String(args.path ?? '')
        const task = taskOf(path)
        const name = path.split('/').pop() ?? path
        const info: ModelInfo = {
          path, name, task,
          task_label: task === 'segmentation' ? '实例分割' : task === 'classification' ? '图像分类' : '无监督异常检测',
          classes: task === 'anomaly' ? ['异常'] : MOCK_CLASSES[task], device: 'cuda',
          score_semantics: task === 'anomaly' ? Z_SEMANTICS : CONF_SEMANTICS,
          form: path.endsWith('.engine') ? 'trt' : path.endsWith('.ovir') ? 'ov' : path.endsWith('.onnx') ? 'onnx' : 'pt',
          build_cc: path.endsWith('.engine') ? [7, 5] : null,
          flow: { path: '', base: '', mismatch: [] },
          engine_env: 'venv-engine · torch 2.7.1+cu128 · CUDA（Mock GPU）',
          load_ms: 880,
        }
        this.model = info
        return info
      }
      case 'testing.model_info':
        return { info: this.model, active: this.model !== null }
      case 'testing.unload_model':
        this.model = null
        return {}
      case 'testing.predict': {
        if (!this.model) throw new MockFail('bad_args', '请先加载模型')
        const path = String(args.path ?? '')
        const conf = Number(args.conf ?? 0.25)
        // 与真实会话同语义：连续切图只发最新一条；过期/已卸载的定时器不再回包
        const requestTimer = window.setTimeout(() => {
          if (this.predictTimer !== requestTimer || !this.model) return
          this.predictTimer = null
          emit('testing.result', { path, data: this.predictFor(path, conf) })
        }, 120 + Math.random() * 260)
        if (this.predictTimer !== null) window.clearTimeout(this.predictTimer)
        this.predictTimer = requestTimer
        return { request_id: `mock-${Date.now()}` }
      }
      case 'testing.batch_start': {
        if (this.batchRunning) throw new MockFail('busy', '批量推理正在进行中')
        if (!this.model) throw new MockFail('bad_args', '请先加载模型')
        const list = Array.isArray(args.paths) && args.paths.length
          ? (args.paths as string[]).map((p) => ({ path: p, name: p.split('/').pop() ?? p }))
          : this.images
        this.batchRunning = true
        const total = list.length
        let done = 0
        const results: { detections: MockDet[] }[] = []
        await new Promise<void>((resolve) => {
          const tick = () => {
            if (!this.batchRunning) {
              resolve()
              return
            }
            const item = list[done]
            done += 1
            results.push({ detections: this.detsFor(item.path, Number(args.conf ?? 0.25)) })
            emit('testing.batch_progress', { done, total, name: item.name, frac: done / total })
            if (done >= total) {
              resolve()
              return
            }
            this.batchTimer = window.setTimeout(tick, 45)
          }
          this.batchTimer = window.setTimeout(tick, 200)
        })
        this.batchTimer = null
        if (!this.batchRunning) return { request_id: '' }
        this.batchRunning = false
        const nDet = results.reduce((s, r) => s + r.detections.length, 0)
        emit('testing.batch_done', {
          out_dir: String(args.out_dir ?? MOCK_IMAGE_ROOT), stopped: false, cancelled: false,
          summary: {
            images: total, detections: nDet,
            per_class: { 凹点: { count: Math.round(nDet * 0.6), avg_score: 0.71 }, 流纹: { count: nDet - Math.round(nDet * 0.6), avg_score: 0.64 } },
            latency_ms: { min_ms: 118.2, p50_ms: 156.4, avg_ms: 161.0, max_ms: 402.7 },
            slow_outliers: { count: 1, median_ms: 156.4, threshold_ms: 469.2 },
            match_stats: { gt_total: 0, n_gt_images: 0, n_ok_images: 0, gt_available: false, task: this.model.task, score_semantics: this.model.score_semantics },
            eval_iou: 0.5,
          },
        })
        return { request_id: `mock-batch-${Date.now()}` }
      }
      case 'testing.batch_cancel': {
        if (!this.batchRunning) return { cancelled: false }
        this.batchRunning = false
        if (this.batchTimer !== null) window.clearTimeout(this.batchTimer)
        emit('testing.batch_done', { summary: null, out_dir: '', stopped: true, cancelled: true })
        return { cancelled: true }
      }
      case 'review.start': {
        if (this.reviewRunning) throw new MockFail('busy', '复盘正在进行中')
        this.reviewRunning = true
        const paths = mockReviewPaths()
        const total = paths.length
        const conf = Number(args.conf ?? 0.25)
        this.reviewMeta = {
          weights: String(args.weights ?? MOCK_WEIGHTS.seg), dataset: String(args.dataset_dir ?? MOCK_REVIEW_ROOT),
          project: String(args.project_dir ?? MOCK_PROJECTS[0].model_dir), conf, iou: Number(args.iou ?? 0.2),
        }
        let done = 0
        await new Promise<void>((resolve) => {
          const tick = () => {
            if (!this.reviewRunning) {
              resolve()
              return
            }
            done += 1
            emit('review.progress', { done, total, name: paths[done - 1].path.split('/').pop() ?? '', frac: done / total })
            if (done >= total) {
              resolve()
              return
            }
            this.reviewTimer = window.setTimeout(tick, 25)
          }
          this.reviewTimer = window.setTimeout(tick, 300)
        })
        this.reviewTimer = null
        if (!this.reviewRunning) return { pid: null }
        this.reviewRunning = false
        this.stats = buildMockStats()
        const st = this.stats
        emit('review.done', {
          images: st.per_image.length,
          detections: st.per_image.reduce((s, img) => s + img.dets.length, 0),
          task: st.task, gt_available: st.gt_available, gt_skipped_shapes: st.gt_skipped_shapes,
        })
        return { pid: 4242 }
      }
      case 'review.cancel': {
        if (!this.reviewRunning) return { cancelled: false }
        this.reviewRunning = false
        if (this.reviewTimer !== null) window.clearTimeout(this.reviewTimer)
        emit('review.cancelled', {})
        return { cancelled: true }
      }
      case 'review.state':
        return {
          running: this.reviewRunning,
          review: this.stats
            ? mockSummary(this.stats, this.reviewMeta.weights, this.reviewMeta.dataset, this.reviewMeta.project, this.reviewMeta.conf, this.reviewMeta.iou)
            : null,
        }
      case 'review.groups':
        return this.withStats((st) => mockGroups(st, this.numMap(args.thresholds), this.scope(args)))
      case 'review.sweep':
        return this.withStats((st) => mockSweep(st, String(args.dim ?? 'score'), this.scope(args), this.numMap(args.fixed)))
      case 'review.metrics':
        return this.withStats((st) => mockMetrics(st, String(args.dim ?? 'score'), Number(args.thr ?? 0), this.scope(args), this.numMap(args.fixed)))
      case 'review.result': {
        return this.withStats((st) => {
          const img = st.per_image.find((p) => p.path === args.path)
          if (!img) throw new MockFail('not_found', '该图不在本次复盘结果中')
          const thresholds = this.numMap(args.thresholds)
          return {
            entry: {
              file: img.file, path: img.path, width: 1600, height: 1200, detections: img.dets,
            },
            passed: img.dets.map((d) => Object.entries(thresholds).every(([dim, thr]) => {
              const v = dim === 'score' ? d.score : (d._dims as unknown as Record<string, number>)[dim] ?? 0
              return v >= thr
            })),
          }
        })
      }
      case 'review.apply_conf': {
        const conf = Number(args.conf ?? 0)
        const project = this.reviewMeta.project || MOCK_PROJECTS[0].model_dir
        return {
          flow_path: `${project}/检出流程.json`, label: 'conf', conf, mismatch: [],
          applied_live: this.model !== null && this.model.path === (this.reviewMeta.weights || MOCK_WEIGHTS.seg),
        }
      }
      case 'review.generate_flow': {
        const dims = this.numMap(args.dims)
        if (!Object.values(dims).some((v) => v > 0)) throw new MockFail('bad_args', '请先拖动阈值线或键入阈值启用至少一个维度')
        const project = this.reviewMeta.project || MOCK_PROJECTS[0].model_dir
        return { path: `${project}/flow/20261205_101500_best.json`, dims }
      }
      case 'review.verdicts':
        return this.withStats((st) => ({
          review_path: `${this.reviewMeta.project || MOCK_PROJECTS[0].model_dir}/检出结果/复判.json`,
          by_path: this.verdicts,
          stats: mockVerdictStats(st.per_image, this.verdicts),
        }))
      case 'review.verdict': {
        const path = String(args.path ?? '')
        const status = String(args.status ?? '未判')
        return this.withStats((st) => {
          if (!st.per_image.some((p) => p.path === path)) throw new MockFail('not_found', '该图不在本次复盘结果中')
          if (status === '未判') delete this.verdicts[path]
          else this.verdicts[path] = { status: status as VerdictStatus, time: new Date().toISOString().slice(0, 19).replace('T', ' ') }
          const snap = {
            review_path: `${this.reviewMeta.project || MOCK_PROJECTS[0].model_dir}/检出结果/复判.json`,
            by_path: this.verdicts,
            stats: mockVerdictStats(st.per_image, this.verdicts),
          }
          emit('review.verdicts_changed', { ...snap, path, status: status as VerdictStatus })
          return { ...snap, path, status: status as VerdictStatus }
        })
      }
      case 'review.reflow':
        return this.withStats(() => ({
          copied: Array.isArray(args.paths) ? args.paths.length : 0,
          requested: Array.isArray(args.paths) ? args.paths.length : 0,
          errors: [],
          dst_dir: 'E:/demo/seg/数据集/待标注',
          skipped: [],
          batch: 'B20261211_120000',
        }))
      case 'review.compare': {
        const wb = String(args.weights_b ?? '')
        return this.withStats((st) => {
          const records: CompareRecord[] = st.per_image.slice(0, 24).map((p, i) => {
            const afp = p.fp ?? 0
            const hit = (p.gt ?? 0) - (p.missed ?? 0)
            const bfp = Math.max(0, afp + (i % 3) - 1)
            const bhit = Math.max(0, hit + ((i + 1) % 4) - 1)
            const aScore = hit - afp
            const bScore = bhit - bfp
            const gt = p.gt ?? 0
            const verdict: CompareRecord['verdict'] = !gt
              ? (afp === bfp ? '一致' : afp < bfp ? 'A优' : 'B优')
              : (aScore === bScore ? '一致' : aScore > bScore ? 'A优' : 'B优')
            return {
              path: p.path, file: p.file, gt, gt_available: true, verdict,
              a: { n: hit + afp, hit, fp: afp }, b: { n: bhit + bfp, hit: bhit, fp: bfp },
            }
          })
          const counts: Record<string, number> = { 一致: 0, A优: 0, B优: 0, 未评估: 0 }
          const samples: Record<string, string[]> = { 一致: [], A优: [], B优: [], 未评估: [] }
          for (const r of records) { counts[r.verdict] += 1; if (samples[r.verdict].length < 50) samples[r.verdict].push(r.file) }
          return {
            cached: false, summary: { counts, samples },
            records,
            model_a: 'best-A.pt', model_b: wb.split('/').pop() ?? wb,
            path: 'E:/demo/seg/模型/检出结果/比对.json',
          }
        })
      }
      case 'system.reveal_path':
        return { opened: true }
      case 'annot.list': {
        const root = String(args.root ?? '') || MOCK_IMAGE_ROOT
        const files = this.images.map((f, i) => {
          const shapes = this.annotShapes[f.path] ?? (i % 6 === 0 ? this.seedAnnotShapes(f.path) : [])
          return {
            path: f.path,
            name: f.name,
            rel: `${f.rel_dir ? `${f.rel_dir}/` : ''}${f.name}`,
            labeled: shapes.length > 0,
            ok: /\/OK\//i.test(f.path) || i % 13 === 0,
          }
        })
        files.push({
          path: MOCK_ANNOT_4K,
          name: MOCK_ANNOT_4K.split('/').pop() ?? 'perf_4k.png',
          rel: MOCK_ANNOT_4K.split('/').pop() ?? 'perf_4k.png',
          labeled: (this.annotShapes[MOCK_ANNOT_4K] ?? []).length > 0,
          ok: false,
        })
        return { root, files, classes: this.annotClasses }
      }
      case 'annot.open': {
        const path = String(args.path ?? '')
        if (!path) throw new MockFail('bad_args', '缺少图片路径')
        const idx = this.images.findIndex((f) => f.path === path)
        if (this.annotShapes[path] === undefined && idx >= 0 && idx % 6 === 0) {
          this.annotShapes[path] = this.seedAnnotShapes(path)
        }
        const src = renderMockImage(path, 0, 90)
        const shapes = this.annotShapes[path] ?? []
        const shapeLabels = shapes.map((s) => String((s as { label?: unknown }).label ?? '')).filter(Boolean)
        return {
          path,
          width: src.orig_width,
          height: src.orig_height,
          data_url: src.data_url,
          shapes,
          flags: {},
          other_data: {},
          classes: Array.from(new Set([...this.annotClasses, ...shapeLabels])).sort(),
          labeled: shapes.length > 0,
          corrupt: false,
        }
      }
      case 'annot.save': {
        const path = String(args.path ?? '')
        const shapes = args.shapes
        if (!path || !Array.isArray(shapes)) throw new MockFail('bad_args', '缺少图片路径或形状列表')
        const list = shapes as Record<string, unknown>[]
        this.annotShapes[path] = list
        const labels = list
          .map((s) => String(s && s.label != null ? s.label : '')).filter(Boolean)
        const extra = Array.isArray(args.classes) ? args.classes.map(String) : []
        this.annotClasses = Array.from(new Set([...this.annotClasses, ...extra, ...labels])).sort()
        // 空标注保存语义与后端一致：删除 sidecar（内存态即清空），该图回到未标注
        const deleted = list.length === 0
        const bytes = deleted ? 0 : JSON.stringify(list).length
        const mtime = deleted ? 0 : Math.floor(Date.now() / 1000)
        emit('annot.saved', { path, mtime, labeled: !deleted })
        return { ok: true, bytes, mtime, classes: this.annotClasses, deleted, labeled: !deleted }
      }
      case 'annot.classes': {
        if (Array.isArray(args.classes)) {
          this.annotClasses = Array.from(new Set(args.classes.map(String).filter(Boolean))).sort()
          return { ok: true, classes: this.annotClasses }
        }
        return { ok: true, classes: this.annotClasses }
      }
      case 'annot.archive': {
        const path = String(args.path ?? '')
        const label = String(args.label ?? '').trim()
        const root = String(args.root ?? '') || MOCK_IMAGE_ROOT
        if (!path || !label) throw new MockFail('bad_args', '缺少图片路径或类别名')
        if (/[\\/]/.test(label) || label === '.' || label === '..') {
          throw new MockFail('bad_args', '类别名不能包含路径分隔符')
        }
        const name = path.split('/').pop() ?? path
        const dst = `${root}/${label}/${name}`
        if (this.annotShapes[path] !== undefined) {
          this.annotShapes[dst] = this.annotShapes[path]
          delete this.annotShapes[path]
        }
        return { ok: true, moved: true, path: dst }
      }
      case 'annot.ok_dir': {
        const path = String(args.path ?? '')
        if (!path) throw new MockFail('bad_args', '缺少图片路径')
        const dir = path.split('/').slice(0, -2).join('/') || MOCK_IMAGE_ROOT
        return { ok: true, renamed: true, dir: `${dir}/OK` }
      }
      case 'annot.prefs_get':
        return { prefs: this.annotPrefs }
      case 'annot.prefs_set': {
        const patch = args.prefs
        if (!patch || typeof patch !== 'object' || Array.isArray(patch)) {
          throw new MockFail('bad_args', '偏好设置格式不合法')
        }
        this.annotPrefs = { ...this.annotPrefs, ...(patch as Record<string, unknown>) }
        return { prefs: this.annotPrefs }
      }
      case 'annot.smart_single': {
        const path = String(args.path ?? '')
        const weights = String(args.weights ?? '')
        if (!path || !weights) throw new MockFail('bad_args', '缺少图片路径或权重')
        const objs = objectsFor(path).slice(0, 2)
        const shapes = objs.map((o) => ({
          label: this.annotClasses[o.cls % this.annotClasses.length] ?? this.annotClasses[0],
          shape_type: 'rectangle',
          points: [
            [Math.round(o.cx - o.w / 2), Math.round(o.cy - o.h / 2)],
            [Math.round(o.cx + o.w / 2), Math.round(o.cy + o.h / 2)],
          ],
          group_id: null,
          flags: {},
          description: null,
          score: Math.round(o.score * 10000) / 10000,
        }))
        return { shapes, count: shapes.length, task: 'detection' }
      }
      case 'sam.models': {
        emit('sam.backend_changed', { backend: 'worker' })
        const defs = [
          { name: 'Sam2 (balanced)', title: 'SAM2.1-T 均衡（默认）' },
          { name: 'Sam2.1-S (精度+)', title: 'SAM2.1-S 精度更高' },
          { name: 'MobileSAM (轻量)', title: 'MobileSAM 轻量' },
        ]
        return {
          backend: 'worker',
          models: defs.map((m) => ({
            ...m,
            available: this.samDownloaded.has(m.name),
            message: this.samDownloaded.has(m.name) ? '' : '缺少权重文件（首次使用时自动下载）',
          })),
        }
      }
      case 'sam.params': {
        for (const key of ['mask_threshold', 'pick', 'device', 'half']) {
          if (args[key] !== undefined) this.samParamState[key] = args[key]
        }
        return { params: { ...this.samParamState } }
      }
      case 'sam.encode': {
        const path = String(args.path ?? '')
        if (!path) throw new MockFail('bad_args', '缺少图片路径')
        const model = String(args.model ?? '') || 'Sam2 (balanced)'
        if (!this.samDownloaded.has(model)) {
          emit('sam.progress', { model, frac: 0.35 })
          await sleep(300)
          emit('sam.progress', { model, frac: 1 })
          await sleep(150)
          this.samDownloaded.add(model)
        }
        const token = `mock-${path.split('/').pop() ?? 'img'}-${Date.now().toString(36)}`
        this.samTokens[token] = { model, width: 1600, height: 1200 }
        emit('sam.ready', { model, backend: 'worker' })
        return { token, model, width: 1600, height: 1200 }
      }
      case 'sam.decode': {
        const token = String(args.token ?? '')
        if (!token || !this.samTokens[token]) throw new MockFail('bad_args', 'SAM 会话不可用')
        const pts = Array.isArray(args.points) ? args.points as number[][] : []
        const labs = Array.isArray(args.labels) ? args.labels as number[] : []
        const positives = pts.filter((_, i) => labs[i] !== 0)
        const pool = positives.length ? positives : pts
        const px = pool.length ? Number(pool[0][0]) : 400
        const py = pool.length ? Number(pool[0][1]) : 300
        const x1 = Math.max(0, Math.round(px - 80))
        const y1 = Math.max(0, Math.round(py - 60))
        const x2 = Math.round(px + 80)
        const y2 = Math.round(py + 60)
        const polygon = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        return {
          mask_png_b64: null,
          bbox: [x1, y1, x2, y2],
          score: 0.93,
          polygon,
          polygons: [polygon],
        }
      }
      case 'anno.batch_start': {
        const folder = String(args.folder ?? '')
        const weights = String(args.weights ?? '')
        if (!folder || !weights) throw new MockFail('bad_args', '缺少目录或权重')
        if (this.annoBatchTimer !== null) throw new MockFail('busy', '批量预标注正在进行中')
        const jobId = `mock-batch-${Date.now().toString(36)}`
        this.annoBatchJobId = jobId
        const total = 6
        let done = 0
        this.annoBatchTimer = window.setInterval(() => {
          done += 1
          emit('anno.progress', { job_id: jobId, done, total, name: `IMG_${done}.jpg` })
          if (done >= total) {
            if (this.annoBatchTimer !== null) window.clearInterval(this.annoBatchTimer)
            this.annoBatchTimer = null
            emit('anno.done', { job_id: jobId,
              result: { total, annotated: total, skipped: 0, failed: 0, cancelled: false } })
          }
        }, 200)
        return { job_id: jobId }
      }
      case 'anno.batch_cancel': {
        if (this.annoBatchTimer === null) return { cancelled: false }
        window.clearInterval(this.annoBatchTimer)
        this.annoBatchTimer = null
        emit('anno.cancelled', { job_id: this.annoBatchJobId })
        return { cancelled: true }
      }
      default:
        throw new MockFail('unknown_command', `未知命令：${cmd}`)
    }
  }

  private seedAnnotShapes(path: string): Record<string, unknown>[] {
    const objs = objectsFor(path).slice(0, 2)
    return objs.map((o) => ({
      label: this.annotClasses[o.cls % this.annotClasses.length] ?? this.annotClasses[0],
      shape_type: 'rectangle',
      points: [
        [Math.round(o.cx - o.w / 2), Math.round(o.cy - o.h / 2)],
        [Math.round(o.cx + o.w / 2), Math.round(o.cy + o.h / 2)],
      ],
      group_id: null,
      flags: {},
      description: null,
    }))
  }

  private scope(args: Args): 'evaluated' | 'unjudged' {
    return args.scope === 'unjudged' ? 'unjudged' : 'evaluated'
  }

  private numMap(value: unknown): Record<string, number> {
    const out: Record<string, number> = {}
    if (value && typeof value === 'object') {
      for (const [k, v] of Object.entries(value as Record<string, unknown>)) out[k] = Number(v)
    }
    return out
  }

  private withStats<T>(fn: (st: MockStats) => T): T {
    if (!this.stats) throw new MockFail('bad_args', '请先开始复盘')
    return fn(this.stats)
  }

  private detsFor(path: string, conf: number): MockDet[] {
    return objectsFor(path).filter((o) => o.score >= conf).map((o) => {
      const classes = this.model?.classes ?? MOCK_CLASSES.segmentation
      return {
        label: classes[o.cls] ?? String(o.cls), label_id: o.cls,
        score: Math.round(o.score * 10000) / 10000,
        bbox: [o.cx - o.w / 2, o.cy - o.h / 2, o.cx + o.w / 2, o.cy + o.h / 2],
        bbox_area: Math.round(o.w * o.h),
        _dims: { area: Math.round(o.w * o.h), short: Math.round(Math.min(o.w, o.h)), long: Math.round(Math.max(o.w, o.h)), fg_ratio: 0.4, gray_diff: 30 },
      }
    })
  }

  private predictFor(path: string, conf: number): PredictionResult {
    const model = this.model
    if (!model) throw new MockFail('bad_args', '请先加载模型')
    const base = {
      schema_version: 1, task: model.task,
      source: { file: path.split('/').pop() ?? path, path, width: 1600, height: 1200 },
      model: { file: model.name, name: model.name },
      inference: { conf, iou: 0.2, flow_applied: false, flow_removed: 0, count_check: null, timestamp: new Date().toISOString() },
      verdict: null, error: null, cost_ms: Math.round(120 + Math.random() * 300),
    }
    if (model.task === 'classification') {
      const ng = classFor(path) === 1
      const pNg = ng ? 0.82 + Math.random() * 0.15 : 0.03 + Math.random() * 0.12
      const probs = [1 - pNg, pNg]
      return {
        ...base, detections: [], probs, raw_count: 0,
        classifications: model.classes.map((label, label_id) => ({ label, label_id, score: Math.round(probs[label_id] * 10000) / 10000 }))
          .sort((a, b) => b.score - a.score),
      }
    }
    if (model.task === 'anomaly') {
      const z = Math.round((1 / Math.max(conf, 0.001) - 1 + (classFor(path) === 1 ? 2.5 : -1.2) + Math.random()) * 100) / 100
      return {
        ...base, detections: [], classifications: [], raw_count: 0, image_score: z,
        score_semantics: Z_SEMANTICS,
      }
    }
    const all = objectsFor(path)
    const detections = this.detsFor(path, conf).map((d) => {
      const o = all.find((c) => Math.abs((c.cx - c.w / 2) - d.bbox[0]) < 0.01)
      return o
        ? { ...d, mask_area: Math.round(Math.PI * o.w * o.h / 4), rings: ellipseRings(o.cx, o.cy, o.w, o.h) }
        : d
    })
    return { ...base, detections, classifications: [], raw_count: all.length }
  }
}

export class MockTransport implements Transport {
  readonly kind = 'mock' as const
  private hooks: TransportHooks | null = null
  private state = new MockState()

  async connect(hooks: TransportHooks): Promise<void> {
    this.hooks = hooks
    await sleep(30)
  }

  send(id: string, cmd: string, args: Args | undefined): void {
    void this.state.handle(cmd, args ?? {}, (name, data) => this.hooks?.onEvent(name, data))
      .then(
        (data) => this.hooks?.onResponse({ id, ok: true, data }),
        (err: unknown) => {
          const e = err as Partial<BridgeError>
          this.hooks?.onResponse({
            id, ok: false,
            error: { code: e?.code ?? 'internal', message: String(e?.message ?? err) },
          })
        },
      )
  }
}
