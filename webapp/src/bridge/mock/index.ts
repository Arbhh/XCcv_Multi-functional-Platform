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

export class MockState {
  lang: 'zh' | 'en' = 'zh'
  theme: 'light' | 'dark' = 'light'
  model: ModelInfo | null = null
  private images = mockImageFiles()
  private batchRunning = false
  private batchTimer: number | null = null
  private reviewRunning = false
  private reviewTimer: number | null = null
  private predictTimer: number | null = null
  private stats: MockStats | null = null
  private reviewMeta = { weights: '', dataset: '', project: '', conf: 0.25, iou: 0.2 }
  private verdicts: Record<string, { status: VerdictStatus; time: string }> = {}

  async handle(cmd: string, args: Args, emit: Emit): Promise<unknown> {
    await sleep(15 + Math.random() * 35)
    switch (cmd as CommandName) {
      case 'system.bootstrap':
        return {
          lang: this.lang, theme: this.theme, version: '0.8.7-mock', host: 'dev' as const,
          app_root: 'E:/demo', engine_python: 'E:/demo/venv-engine/Scripts/python.exe',
          engine_ready: true, platform: 'win32', commands: [...COMMAND_NAMES],
        }
      case 'system.set_lang': {
        const lang = args.lang
        if (lang !== 'zh' && lang !== 'en') throw new MockFail('bad_args', '语言须为 zh 或 en')
        this.lang = lang
        emit('system.language', { lang })
        return { lang }
      }
      case 'system.set_theme': {
        const theme = args.theme
        if (theme !== 'light' && theme !== 'dark') throw new MockFail('bad_args', '主题须为 light 或 dark')
        this.theme = theme
        emit('system.theme', { theme })
        return { theme }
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
      case 'project.list':
        return { projects: MOCK_PROJECTS }
      case 'project.get': {
        const name = String(args.name ?? '')
        const project = MOCK_PROJECTS.find((p) => p.name === name)
        if (!project) throw new MockFail('not_found', `项目读取失败：${name}`)
        return {
          project, has_flow: true,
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
          form: path.endsWith('.engine') ? 'trt' : path.endsWith('.ovir') ? 'ov' : 'pt',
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
      default:
        throw new MockFail('unknown_command', `未知命令：${cmd}`)
    }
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
