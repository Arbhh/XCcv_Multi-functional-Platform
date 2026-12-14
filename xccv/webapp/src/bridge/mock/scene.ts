/**
 * 模拟数据：确定性伪随机与虚拟场景。
 *
 * 供无本地应用的浏览器开发与端到端验证使用——不是产品逻辑，只保证
 * 页面各交互有可复现的数据流（图片、检出、复盘统计）。
 */

export function hashString(s: string): number {
  let h = 2166136261
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  return h >>> 0
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export const MOCK_W = 1600
export const MOCK_H = 1200

export interface MockObject {
  cx: number
  cy: number
  w: number
  h: number
  cls: number
  score: number
}

/** 每张图的虚拟目标：位置/尺寸/类别/分数由路径哈希确定 */
export function objectsFor(path: string): MockObject[] {
  const rnd = mulberry32(hashString(path))
  const n = 2 + Math.floor(rnd() * 4)
  const out: MockObject[] = []
  for (let i = 0; i < n; i++) {
    const w = 90 + rnd() * 150
    const h = 70 + rnd() * 110
    out.push({
      cx: 170 + rnd() * 1260,
      cy: 150 + rnd() * 900,
      w,
      h,
      cls: Math.floor(rnd() * 2),
      score: 0.35 + rnd() * 0.6,
    })
  }
  return out
}

/** 分类图的虚拟预测类别（0=OK，1=NG） */
export function classFor(path: string): number {
  return hashString(path) % 3 === 0 ? 1 : 0
}

export const MOCK_PROJECTS = [
  {
    name: 'demo_seg',
    task: 'segmentation',
    task_label: '实例分割',
    dataset_dir: 'E:/demo/seg/数据集',
    model_dir: 'E:/demo/seg/模型',
    model_name: 'maskrcnn18',
  },
  {
    name: 'demo_cls',
    task: 'classification',
    task_label: '图像分类',
    dataset_dir: 'E:/demo/cls/数据集',
    model_dir: 'E:/demo/cls/模型',
    model_name: 'resnet18',
  },
]

export const MOCK_RUNS = [
  { name: '20261205_084058_maskrcnn18', status: 'completed', epochs_done: 12, epochs_planned: 50, start_time: '2026-12-05 08:40:58', end_time: '2026-12-05 09:12:10' },
  { name: '20261126_102536_maskrcnn', status: 'interrupted', epochs_done: 6, epochs_planned: 50, start_time: '2026-11-26 10:25:36', end_time: '2026-11-26 10:40:02' },
  { name: '20261116_090751_maskrcnn18', status: 'failed', epochs_done: 0, epochs_planned: 50, start_time: '2026-11-16 09:07:51', end_time: '' },
]

export const MOCK_IMAGE_ROOT = 'E:/demo/images'

/** 虚拟图片集：两个子目录共 48 张 */
export function mockImageFiles(): { path: string; name: string; rel_dir: string }[] {
  const out: { path: string; name: string; rel_dir: string }[] = []
  for (let i = 1; i <= 30; i++) {
    const name = `D1_${String(20260710000000 + i * 1543)}.jpg`
    out.push({ path: `${MOCK_IMAGE_ROOT}/压伤凹坑/${name}`, name, rel_dir: '压伤凹坑' })
  }
  for (let i = 1; i <= 18; i++) {
    const name = `D2_${String(20260711000000 + i * 911)}.jpg`
    out.push({ path: `${MOCK_IMAGE_ROOT}/流纹/${name}`, name, rel_dir: '流纹' })
  }
  return out
}

export const MOCK_WEIGHTS = {
  seg: 'E:/demo/seg/模型/20261205_084058_maskrcnn18/best.pt',
  cls: 'E:/demo/cls/模型/20261201_101500_resnet18/best.pt',
  trt: 'E:/demo/seg/模型/20261205_084058_maskrcnn18/best.engine',
}

export const MOCK_CLASSES: Record<string, string[]> = {
  segmentation: ['凹点', '流纹'],
  classification: ['OK', 'NG'],
}

/** 复盘数据集：OK/NG 两目录 */
export const MOCK_REVIEW_ROOT = 'E:/demo/seg/数据集'
export const REVIEW_NG = 26
export const REVIEW_OK = 14
export const REVIEW_PROD = 6

export type MockReviewKind = 'ng' | 'ok' | 'prod'

/** 复盘数据集：NG/OK 两个有真值目录 + 生产图目录（无 GT，进未评估组） */
export function mockReviewPaths(): { path: string; kind: MockReviewKind }[] {
  const out: { path: string; kind: MockReviewKind }[] = []
  for (let i = 1; i <= REVIEW_NG; i++) out.push({ path: `${MOCK_REVIEW_ROOT}/凹点/NG_${String(i).padStart(3, '0')}.jpg`, kind: 'ng' })
  for (let i = 1; i <= REVIEW_OK; i++) out.push({ path: `${MOCK_REVIEW_ROOT}/OK/OK_${String(i).padStart(3, '0')}.jpg`, kind: 'ok' })
  for (let i = 1; i <= REVIEW_PROD; i++) out.push({ path: `${MOCK_REVIEW_ROOT}/生产图/P_${String(i).padStart(3, '0')}.jpg`, kind: 'prod' })
  return out
}
