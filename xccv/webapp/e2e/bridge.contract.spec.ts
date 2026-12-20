import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'
import { test, expect } from '@playwright/test'
import { COMMAND_NAMES, contractDrift } from '../src/bridge/commands'
import { MockState } from '../src/bridge/mock/index'

const WEBAPP = fileURLToPath(new URL('..', import.meta.url))

function walk(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const full = join(dir, name)
    if (statSync(full).isDirectory()) walk(full, out)
    else if (/\.(ts|tsx)$/.test(name) && !name.endsWith('.d.ts')) out.push(full)
  }
  return out
}

const getPath = (obj: unknown, path: string): unknown =>
  path.split('.').reduce<unknown>((o, k) => (o == null ? undefined : (o as Record<string, unknown>)[k]), obj)

async function loadLocales(): Promise<Record<string, Record<string, unknown>>> {
  return {
    'zh.common': JSON.parse(readFileSync(join(WEBAPP, 'locales/zh/common.json'), 'utf8')),
    'zh.deploy': JSON.parse(readFileSync(join(WEBAPP, 'locales/zh/deploy.json'), 'utf8')),
    'zh.grid': JSON.parse(readFileSync(join(WEBAPP, 'locales/zh/grid.json'), 'utf8')),
    'zh.modeltools': JSON.parse(readFileSync(join(WEBAPP, 'locales/zh/modeltools.json'), 'utf8')),
    'zh.testing': JSON.parse(readFileSync(join(WEBAPP, 'locales/zh/testing.json'), 'utf8')),
    'zh.training': JSON.parse(readFileSync(join(WEBAPP, 'locales/zh/training.json'), 'utf8')),
    'zh.workbench': JSON.parse(readFileSync(join(WEBAPP, 'locales/zh/workbench.json'), 'utf8')),
    'zh.flow': JSON.parse(readFileSync(join(WEBAPP, 'locales/zh/flow.json'), 'utf8')),
    'zh.annotate': JSON.parse(readFileSync(join(WEBAPP, 'locales/zh/annotate.json'), 'utf8')),
    'en.common': JSON.parse(readFileSync(join(WEBAPP, 'locales/en/common.json'), 'utf8')),
    'en.deploy': JSON.parse(readFileSync(join(WEBAPP, 'locales/en/deploy.json'), 'utf8')),
    'en.grid': JSON.parse(readFileSync(join(WEBAPP, 'locales/en/grid.json'), 'utf8')),
    'en.modeltools': JSON.parse(readFileSync(join(WEBAPP, 'locales/en/modeltools.json'), 'utf8')),
    'en.testing': JSON.parse(readFileSync(join(WEBAPP, 'locales/en/testing.json'), 'utf8')),
    'en.training': JSON.parse(readFileSync(join(WEBAPP, 'locales/en/training.json'), 'utf8')),
    'en.workbench': JSON.parse(readFileSync(join(WEBAPP, 'locales/en/workbench.json'), 'utf8')),
    'en.flow': JSON.parse(readFileSync(join(WEBAPP, 'locales/en/flow.json'), 'utf8')),
    'en.annotate': JSON.parse(readFileSync(join(WEBAPP, 'locales/en/annotate.json'), 'utf8')),
  }
}

function flatKeys(obj: Record<string, unknown>, prefix = ''): string[] {
  return Object.entries(obj).flatMap(([k, v]) =>
    v && typeof v === 'object' ? flatKeys(v as Record<string, unknown>, `${prefix}${k}.`) : [`${prefix}${k}`])
}

test('前后端契约快照一致', () => {
  expect(contractDrift()).toEqual([])
})

test('中英文资源键一一对应且英文无中文残留', async () => {
  const res = await loadLocales()
  for (const ns of ['common', 'deploy', 'grid', 'modeltools', 'testing', 'training', 'workbench', 'flow', 'annotate']) {
    const zh = res[`zh.${ns}`]
    const en = res[`en.${ns}`]
    expect(flatKeys(en).sort(), `${ns} 中英键不一致`).toEqual(flatKeys(zh).sort())
    // 语言切换器里的语言名用本名（英文界面仍显示「中文」）；文档文件名保持原文
    const nativeNames = new Set(['lang.zh', 'batch.slowOutliers'])
    for (const key of flatKeys(en)) {
      // 工具搜索关键词按中文语义命中（对齐 Qt registry 的中文关键词）
      if (nativeNames.has(key) || key.endsWith('.keywords')) continue
      expect(/[\u4e00-\u9fff]/.test(String(getPath(en, key))), `${ns}.en.${key} 残留中文`).toBe(false)
    }
    // 占位符必须是 i18next 双花括号：单花括号不会被插值，运行时原样露出
    // （教训：unit.ms 曾写成 "{n} ms"，单图推理耗时显示为 "unit.ms"）
    for (const [lang, table] of [['zh', zh], ['en', en]] as const) {
      for (const key of flatKeys(table)) {
        const v = String(getPath(table, key))
        const single = v.match(/(?<!\{)\{[a-z0-9_]+\}(?!\})/g)
        expect(single, `${lang}.${ns}.${key} 单花括号占位符（i18next 只认 {{x}}）`).toBeNull()
      }
    }
  }
})

test('源码中的文案键都在资源表里', async () => {
  const res = await loadLocales()
  const has = (ns: string, key: string): boolean =>
    getPath(res[`zh.${ns}`], key) !== undefined
  const missing: string[] = []
  for (const file of walk(join(WEBAPP, 'src'))) {
    const text = readFileSync(file, 'utf8')
    const ns = /pages[\\/]testing/.test(file) ? 'testing'
      : /pages[\\/]training/.test(file) ? 'training'
      : /pages[\\/]deploy/.test(file) ? 'deploy'
      : /pages[\\/]modeltools/.test(file) ? 'modeltools'
      : /pages[\\/]grid/.test(file) ? 'grid'
      : /pages[\\/]workbench/.test(file) ? 'workbench'
      : /pages[\\/]flow/.test(file) ? 'flow'
      : /pages[\\/]annotate/.test(file) ? 'annotate'
      : 'common'
    for (const m of text.matchAll(/\bt\(\s*'([^'`$]+)'/g)) {
      const raw = m[1]
      const [keyNs, key] = raw.includes(':') ? raw.split(':', 2) : [ns, raw]
      if (!has(keyNs, key)) missing.push(`${relative(WEBAPP, file)}: ${keyNs}:${key}`)
    }
  }
  expect(missing, '源码引用了资源表没有的文案键').toEqual([])
  // 动态拼接的键逐个核对
  for (const key of ['domainMeta.dashboard', 'domainMeta.annotate', 'domainMeta.training', 'domainMeta.testing',
    'domainMeta.deploy', 'domainMeta.modeltools', 'domainMeta.flow', 'domainMeta.defectgen', 'domainMeta.settings',
    'phase.测试平台批', 'phase.训练与工具批', 'phase.标注批', 'phase.壳集成批',
    'bridge.ready', 'bridge.connecting', 'bridge.error', 'bridge.unavailable', 'bridge.mock',
  ]) expect(has('common', key), key).toBe(true)
  for (const key of ['dim.score', 'dim.area', 'dim.short', 'dim.long', 'dim.gray_diff',
    'task.detection', 'task.segmentation', 'task.classification', 'task.anomaly', 'task.ocr',
    'review.groupCorrect', 'review.groupMissed', 'review.groupOver', 'review.groupWrong', 'review.groupOk', 'review.groupNg',
    'model.flowMismatch', 'result.unreadable',
  ]) expect(has('testing', key), key).toBe(true)
})

test('模拟传输覆盖全部契约命令', async () => {
  // 模拟实现依赖浏览器的计时器与画布：Node 侧补计时器，图片命令在页面用例里覆盖
  const g = globalThis as unknown as { window?: unknown }
  g.window ??= globalThis
  const state = new MockState()
  const args: Record<string, Record<string, unknown>> = {
    'system.set_lang': { lang: 'en' },
    'system.set_theme': { theme: 'dark' },
    'project.get': { name: 'demo_seg' },
    'testing.list_images': { folder: 'E:/demo/images' },
    'testing.load_model': { path: 'E:/demo/best.pt' },
    'testing.predict': { path: 'E:/demo/images/a.jpg', conf: 0.25, iou: 0.2 },
    'testing.batch_start': { paths: ['E:/demo/a.jpg', 'E:/demo/b.jpg'], conf: 0.25, iou: 0.2 },
    'review.start': { weights: 'E:/demo/best.pt', dataset_dir: 'E:/demo', project_dir: 'E:/demo' },
    'review.groups': { thresholds: {}, scope: 'evaluated' },
    'review.sweep': { dim: 'score', scope: 'evaluated' },
    'review.metrics': { dim: 'score', thr: 0.5, scope: 'evaluated' },
    'review.result': { path: 'x', thresholds: {} },
    'review.apply_conf': { conf: 0.5 },
    'review.generate_flow': { dims: { score: 0.5 } },
    'system.open_path': { path: 'E:/demo' },
  }
  const handled: string[] = []
  for (const cmd of COMMAND_NAMES) {
    if (cmd === 'image.load') continue   // 需要画布
    try {
      await state.handle(cmd, args[cmd] ?? {}, () => undefined)
    } catch (err) {
      expect((err as { code?: string }).code, cmd).not.toBe('unknown_command')
    }
    handled.push(cmd)
  }
  expect(handled.length).toBe(COMMAND_NAMES.length - 1)
})
