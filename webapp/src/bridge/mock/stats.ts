/**
 * 模拟复盘统计：合成逐图检出，并按本地应用同款口径计算分组/扫描/指标。
 *
 * 只是测试替身：保证页面各交互的数据流成立，数值口径以本地应用实现为准。
 */
import type { GroupsResult, MetricsResult, ReviewSummary, SweepResult } from '../contracts'
import { hashString, mockReviewPaths, mulberry32 } from './scene'

export interface MockDet {
  label: string
  label_id: number
  score: number
  bbox: number[]
  bbox_area: number
  _dims: { area: number; short: number; long: number; fg_ratio: number; gray_diff: number }
}

export interface MockPerImage {
  path: string
  file: string
  kind: 'ng' | 'ok' | 'prod'
  gt: number | null
  gt_available: boolean
  ok_dir: boolean
  dets: MockDet[]
  /** GT 匹配口径（默认 conf=0.25 的命中/误检，供复判建议与 A/B 比对） */
  missed: number
  fp: number
}

export interface MockStats {
  gt_total: number
  n_gt_images: number
  n_ok_images: number
  gt_available: boolean
  gt_skipped_shapes: number
  task: string
  per_image: MockPerImage[]
}

const DIMS = ['area', 'short', 'long', 'gray_diff']
const DIM_DECIMALS: Record<string, number> = { score: 2, area: 0, short: 0, long: 0, gray_diff: 2 }
const DIM_DEFAULTS: Record<string, number> = { area: 0, short: 0, long: 0, gray_diff: 15 }
const DIM_LABELS: Record<string, string> = {
  score: '置信度', area: '面积', short: '短边', long: '长边', gray_diff: '灰度差',
}
const round = (v: number, n = 4) => Math.round(v * 10 ** n) / 10 ** n

function dimValue(d: MockDet, dim: string): number {
  return dim === 'score' ? d.score : ((d._dims as unknown as Record<string, number>)[dim] ?? 0)
}

function niceCeil(v: number): number {
  if (v <= 0) return 0
  const exp = 10 ** Math.floor(Math.log10(v))
  for (const m of [1, 2, 2.5, 5, 10]) if (v <= m * exp) return m * exp
  return 10 * exp
}

function ticksOf(xmax: number, decimals: number): [number, string][] {
  const step = niceCeil(xmax / 6) || 1
  const out: [number, string][] = []
  for (let v = 0; v <= xmax + 1e-9; v += step) {
    out.push([Number(v.toFixed(decimals)), v.toFixed(decimals)])
  }
  return out
}

/** 分数 ≥0.5 的检出视为命中 GT（NG 图，贪心一对一）；其余为误检 */
function matchedFlags(img: MockPerImage): boolean[] {
  let left = img.gt ?? 0
  return img.dets.map((d) => {
    const hit = left > 0 && d.score >= 0.5
    if (hit) left -= 1
    return hit
  })
}

function passes(img: MockPerImage, k: number, thresholds: Record<string, number>): boolean {
  const d = img.dets[k]
  for (const [dim, thr] of Object.entries(thresholds)) {
    if (dimValue(d, dim) < thr) return false
  }
  return true
}

function counts(img: MockPerImage, thresholds: Record<string, number>) {
  const flags = matchedFlags(img)
  let hit = 0
  let det = 0
  img.dets.forEach((_d, k) => {
    if (!passes(img, k, thresholds)) return
    det += 1
    if (flags[k]) hit += 1
  })
  const gt = img.gt_available ? (img.gt ?? 0) : 0
  const isOk = img.gt_available && gt === 0
  return {
    gt, hit, det,
    missed: img.gt_available ? Math.max(0, gt - hit) : 0,
    fp: det - hit,
    fpOk: isOk ? det : 0,
  }
}

export function buildMockStats(): MockStats {
  const stats: MockStats = {
    gt_total: 0, n_gt_images: 0, n_ok_images: 0, gt_available: true,
    gt_skipped_shapes: 3, task: 'detection', per_image: [],
  }
  let i = 0
  for (const { path, kind } of mockReviewPaths()) {
    i += 1
    const rnd = mulberry32(hashString(path))
    const dets: MockDet[] = []
    const make = (score: number, label: string): MockDet => {
      const w = 60 + rnd() * 150
      const h = 50 + rnd() * 110
      const x1 = 200 + rnd() * 1100
      const y1 = 160 + rnd() * 800
      return {
        label, label_id: 0, score: round(score), bbox: [round(x1, 1), round(y1, 1), round(x1 + w, 1), round(y1 + h, 1)],
        bbox_area: Math.round(w * h),
        _dims: { area: round(w * h), short: round(Math.min(w, h)), long: round(Math.max(w, h)), fg_ratio: 0.25 + rnd() * 0.5, gray_diff: 15 + rnd() * 45 },
      }
    }
    const gtCount = kind === 'ng' ? 1 + (i % 2) : 0
    if (kind === 'ng') {
      stats.gt_total += gtCount
      stats.n_gt_images += 1
      for (let k = 0; k < gtCount; k++) {
        if (rnd() > 0.8) continue          // 约两成 GT 漏检
        dets.push(make(0.55 + rnd() * 0.43, '凹点'))
      }
      if (i % 5 === 0) dets.push(make(0.2 + rnd() * 0.27, '凹点'))   // 低分误检
    } else if (kind === 'ok') {
      stats.n_ok_images += 1
      if (i % 3 === 0) dets.push(make(0.15 + rnd() * 0.28, '流纹'))   // OK 图误检
    } else if (i % 2 === 0) {
      dets.push(make(0.3 + rnd() * 0.5, '凹点'))                       // 生产图有检出 → NG
    }
    // GT 匹配口径（missed/fp，默认 conf=0.25）：供复判建议与 A/B 比对
    const kept = dets.filter((d) => d.score >= 0.25)
    const hitN = Math.min(gtCount, kept.length)
    const missed = gtCount - hitN
    const fp = kept.length - hitN
    stats.per_image.push({
      path, file: path.split('/').pop() ?? path, kind,
      gt: kind === 'ng' ? gtCount : kind === 'ok' ? 0 : null,
      gt_available: kind !== 'prod', ok_dir: kind === 'ok', dets,
      missed, fp,
    })
  }
  return stats
}

function entry(img: MockPerImage, thresholds: Record<string, number>) {
  const c = counts(img, thresholds)
  return { file: img.file, path: img.path, gt: img.gt, missed: c.missed, fp: c.fp, fp_ok: c.fpOk, is_ok: img.ok_dir }
}

export function mockGroups(stats: MockStats, thresholds: Record<string, number>, scope: 'evaluated' | 'unjudged'): GroupsResult {
  const correct: ReturnType<typeof entry>[] = []
  const missed: ReturnType<typeof entry>[] = []
  const over: ReturnType<typeof entry>[] = []
  const ok: ReturnType<typeof entry>[] = []
  const ng: ReturnType<typeof entry>[] = []
  for (const img of stats.per_image) {
    const e = entry(img, thresholds)
    if (!img.gt_available) {
      ;(e.fp > 0 ? ng : ok).push(e)
      continue
    }
    if (e.fp > 0 || e.fp_ok > 0) over.push(e)
    else if (e.missed > 0) missed.push(e)
    else correct.push(e)
  }
  return {
    scope, mode: stats.task,
    buckets: scope === 'unjudged'
      ? { correct: [], missed: [], over: [], ok, ng }
      : { correct, missed, over, ok: [], ng: [] },
    counts: {
      correct: correct.length, missed: missed.length, over: over.length,
      unjudged: ok.length + ng.length, ok: ok.length, ng: ng.length,
      total: correct.length + missed.length + over.length + ok.length + ng.length,
    },
  }
}

function axisMax(stats: MockStats, dim: string): number {
  if (dim === 'score') return 1
  let top = 0
  for (const img of stats.per_image) for (const d of img.dets) top = Math.max(top, dimValue(d, dim))
  return niceCeil((top || 1) * 1.1)
}

export function mockSweep(stats: MockStats, dim: string, scope: 'evaluated' | 'unjudged', fixed: Record<string, number>): SweepResult {
  const xmax = axisMax(stats, dim)
  const dec = DIM_DECIMALS[dim] ?? 2
  const series: Record<string, number[]> = {}
  const step = dim === 'score' ? 0.05 : niceCeil(xmax / 20)
  for (let x = 0; x <= xmax + 1e-9; x += step) {
    const thresholds = { ...fixed, [dim]: x }
    let c = 0, m = 0, o = 0, okc = 0, ngc = 0
    for (const img of stats.per_image) {
      const e = entry(img, thresholds)
      if (!img.gt_available) {
        if (e.fp > 0) ngc += 1
        else okc += 1
        continue
      }
      if (e.fp > 0 || e.fp_ok > 0) o += 1
      else if (e.missed > 0) m += 1
      else c += 1
    }
    if (scope === 'unjudged') {
      series.ok = series.ok ?? []
      series.ng = series.ng ?? []
      series.ok.push(okc)
      series.ng.push(ngc)
    } else {
      series.correct = series.correct ?? []
      series.missed = series.missed ?? []
      series.over = series.over ?? []
      series.correct.push(c)
      series.missed.push(m)
      series.over.push(o)
    }
  }
    const top = Math.max(1, ...Object.values(series).flatMap((v) => v))
  return {
    dim, scope, xs: Object.values(series)[0].map((_v, k) => Number((k * step).toFixed(6))),
    series, no_gt: !stats.gt_available,
    x_max: xmax, y_max: Math.max(niceCeil(top * 1.15), 4),
    ticks: ticksOf(xmax, dec), decimals: dec, step,
    label: DIM_LABELS[dim] ?? dim,
  }
}

export function mockMetrics(stats: MockStats, dim: string, thr: number, scope: 'evaluated' | 'unjudged', fixed: Record<string, number>): MetricsResult {
  const thresholds = { ...fixed, [dim]: thr }
  if (scope === 'unjudged') {
    let ng = 0
    let total = 0
    for (const img of stats.per_image) {
      if (img.gt_available) continue
      total += 1
      if (img.dets.some((_d, k) => passes(img, k, thresholds))) ng += 1
    }
    return { scope, ng_img: ng, ok_img: Math.max(0, total - ng) }
  }
  let tp = 0
  let fp = 0
  let fpOk = 0
  for (const img of stats.per_image) {
    if (!img.gt_available) continue
    const flags = matchedFlags(img)
    img.dets.forEach((_d, k) => {
      if (!passes(img, k, thresholds)) return
      if (flags[k]) tp += 1
      else {
        fp += 1
        if (img.ok_dir) fpOk += 1
      }
    })
  }
  return {
    scope, tp, fp,
    precision: tp + fp ? round(tp / (tp + fp)) : null,
    recall: stats.gt_total ? round(tp / stats.gt_total) : null,
    ok_fp_per_img: stats.n_ok_images ? round(fpOk / stats.n_ok_images, 3) : null,
  }
}

export function mockSummary(stats: MockStats, weights: string, dataset: string, project: string, conf: number, iou: number): ReviewSummary {
  const dimState: Record<string, { thr: number; enabled: boolean }> = {
    score: { thr: conf, enabled: true },
  }
  const axes: ReviewSummary['axes'] = {}
  for (const dim of ['score', ...DIMS]) {
    if (dim !== 'score') dimState[dim] = { thr: DIM_DEFAULTS[dim] ?? 0, enabled: false }
    const xmax = axisMax(stats, dim)
    const dec = DIM_DECIMALS[dim] ?? 2
    axes[dim] = {
      x_max: xmax, decimals: dec, step: dim === 'score' ? 0.05 : niceCeil(xmax / 20),
      label: DIM_LABELS[dim] ?? dim, ticks: ticksOf(xmax, dec),
    }
  }
  return {
    weights, weights_name: weights.split('/').pop() ?? weights,
    dataset_dir: dataset, project_dir: project, conf, iou, task: stats.task,
    score_semantics: { key: 'conf', name: '置信度', range: [0, 1], higher: '分数越高越可信' },
    gt_available: stats.gt_available, gt_skipped_shapes: stats.gt_skipped_shapes,
    images: stats.per_image.length,
    detections: stats.per_image.reduce((s, img) => s + img.dets.length, 0),
    dim_state: dimState, axes,
  }
}
