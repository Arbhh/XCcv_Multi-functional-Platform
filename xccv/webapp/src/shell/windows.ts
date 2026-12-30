/**
 * 桌面壳子窗口：同一壳进程内的其余 WebviewWindow（与主窗共用同一个桥宿主）。
 * 已开则激活，未开则新建；标签用稳定哈希，窗口被关掉后同一键再开即重建。
 */
import i18next from 'i18next'
import type { WebviewOptions } from '@tauri-apps/api/webview'
import type { WindowOptions } from '@tauri-apps/api/window'
import { WebviewWindow } from '@tauri-apps/api/webviewWindow'
import { isLinuxHost } from '../lib/platform'

/** 子窗口构造参数（WebviewWindow 构造签名的选项类型） */
type ShellWindowOptions = Omit<WebviewOptions, 'x' | 'y' | 'width' | 'height'> & WindowOptions

export interface ShellWindowSpec {
  /** 窗口标签（仅 ASCII：字母、数字、`-`、`_`） */
  label: string
  /** 页面入口：应用根相对路径（含查询串） */
  url: string
  title: string
  width: number
  height: number
  minWidth?: number
  minHeight?: number
  alwaysOnTop?: boolean
  skipTaskbar?: boolean
  resizable?: boolean
  /** 初始位置（逻辑像素）；缺省居中 */
  position?: [number, number]
  /** 无 React 的旧版页面：创建即显示 */
  showImmediately?: boolean
  /** 首帧前的窗口底色（旧版页面创建即显示，取页面底色避免闪色） */
  background?: string
  /** 透明窗口（页面自绘圆角底）：悬浮胶囊类小窗 */
  transparent?: boolean
  /** 系统窗口阴影（透明悬浮窗关闭） */
  shadow?: boolean
}

/** 页面入口地址：index.html?route=<域>[&view=<视图>][&其余查询参数] */
export function pageUrl(route: string, query: Record<string, string | undefined> = {}): string {
  const params = new URLSearchParams()
  params.set('route', route)
  for (const [key, value] of Object.entries(query)) {
    if (value) params.set(key, value)
  }
  return `index.html?${params.toString()}`
}

/** 稳定的 ASCII 标签：键做哈希，中文/空格等不可入标签的字符不直接出现 */
export function windowLabel(prefix: string, key: string): string {
  let hash = 5381
  for (let i = 0; i < key.length; i += 1) {
    hash = ((hash << 5) + hash + key.charCodeAt(i)) | 0
  }
  return `${prefix}-${(hash >>> 0).toString(36)}`
}

const t = (key: string, opts?: Record<string, unknown>): string =>
  i18next.t(`common:${key}`, { defaultValue: key, ...opts })

function joinTitle(left: string, right: string): string {
  return `${left}  -  ${right}`
}

/** 子窗口规格表（尺寸与 Qt 版一致） */
export const subWindowSpecs = {
  service: (): ShellWindowSpec => ({
    label: 'service', url: pageUrl('deploy', { view: 'service' }),
    title: t('titlebar.service'), width: 1080, height: 720,
    minWidth: 900, minHeight: 600,
  }),
  models: (): ShellWindowSpec => ({
    label: 'models', url: pageUrl('deploy', { view: 'models' }),
    title: t('titlebar.models'), width: 980, height: 640,
    minWidth: 820, minHeight: 540,
  }),
  csharp: (): ShellWindowSpec => ({
    label: 'csharp', url: pageUrl('deploy', { view: 'csharp' }),
    title: t('titlebar.csharp'), width: 760, height: 520,
    minWidth: 640, minHeight: 440,
  }),
  deployView: (view: string): ShellWindowSpec | null =>
    (view === 'service' || view === 'models' || view === 'csharp') ? subWindowSpecs[view]() : null,
  project: (name: string): ShellWindowSpec => ({
    label: windowLabel('project', name),
    url: pageUrl('training', { view: 'project', project: name }),
    title: joinTitle(name, t('titlebar.training')), width: 1520, height: 940,
    minWidth: 1100, minHeight: 680,
  }),
  compare: (project: string, runs: string[]): ShellWindowSpec => ({
    label: windowLabel('compare', `${project}|${runs.join(',')}`),
    url: pageUrl('training', { view: 'compare', project, runs: runs.join(',') }),
    title: joinTitle(
      t('titlebar.compare', { n: runs.length }), t('titlebar.training')),
    width: 1200, height: 860,
    minWidth: 1000, minHeight: 700,
  }),
  toolbox: (): ShellWindowSpec => ({
    label: 'toolbox', url: pageUrl('tools', { view: 'toolbox' }),
    title: joinTitle(t('titlebar.toolbox'), t('titlebar.tools')), width: 1080, height: 600,
    minWidth: 900, minHeight: 540,
  }),
  toolboxTool: (tool: string): ShellWindowSpec => ({
    label: windowLabel('toolbox', tool),
    url: pageUrl('tools', { view: 'toolbox', tool }),
    title: joinTitle(t(`titlebar.tool.${tool}`), t('titlebar.toolbox')),
    width: 880, height: 720,
    minWidth: 760, minHeight: 560,
  }),
  prune: (): ShellWindowSpec => ({
    label: 'prune', url: pageUrl('tools', { view: 'prune' }),
    title: joinTitle(t('titlebar.prune'), t('titlebar.tools')), width: 880, height: 640,
    minWidth: 760, minHeight: 560,
  }),
  accel: (): ShellWindowSpec => ({
    label: 'accel', url: pageUrl('tools', { view: 'accel' }),
    title: joinTitle(t('titlebar.accel'), t('titlebar.tools')), width: 880, height: 640,
    minWidth: 760, minHeight: 560,
  }),
  /** 旧版 LiteGraph 流程画布（独立页面，构建期随页面产物一并输出） */
  canvas: (flowPath: string): ShellWindowSpec => ({
    label: 'canvas',
    url: `flow-canvas/index.html?flow_path=${encodeURIComponent(flowPath)}`,
    title: joinTitle(t('titlebar.canvas'), t('titlebar.flow')), width: 1240, height: 800,
    minWidth: 900, minHeight: 600,
    showImmediately: true, background: '#f4f7fb',
  }),
  /** 推理服务灵动岛：置顶、不进任务栏、透明底（胶囊由页面自绘）。
   *  Linux/GTK 下不可缩放窗口会被 WM 以固定尺寸提示钳制，程序化收起/展开
   *  失效（窗口停在展开尺寸），故 Linux 保持可缩放由页面控制尺寸。 */
  island: (position: [number, number]): ShellWindowSpec => ({
    label: 'island', url: pageUrl('island'),
    title: t('titlebar.service'), width: 440, height: 40,
    alwaysOnTop: true, skipTaskbar: true, resizable: isLinuxHost(),
    transparent: true, shadow: false, position,
  }),
}

export interface OpenResult {
  opened: boolean
  already: boolean
}

/** 打开（或激活）一个子窗口 */
export async function openShellWindow(spec: ShellWindowSpec): Promise<OpenResult> {
  const existing = await WebviewWindow.getByLabel(spec.label)
  if (existing) {
    await existing.unminimize().catch(() => undefined)
    await existing.show().catch(() => undefined)
    await existing.setFocus().catch(() => undefined)
    return { opened: true, already: true }
  }
  const options: ShellWindowOptions = {
    url: spec.url,
    title: spec.title,
    width: spec.width,
    height: spec.height,
    center: !spec.position,
    resizable: spec.resizable ?? true,
    decorations: false,
    alwaysOnTop: spec.alwaysOnTop ?? false,
    skipTaskbar: spec.skipTaskbar ?? false,
    transparent: spec.transparent ?? false,
    shadow: spec.shadow ?? true,
    // 浏览器档案目录不指定：同进程全部窗口落到壳的默认档案目录（按平台隔离）
    // React 页面先隐藏，首帧提交后由 ShellChrome 显示（避免白屏闪烁）；
    // 无 React 的旧版页面自行决定显示时机，直接可见
    visible: spec.showImmediately ?? false,
  }
  if (spec.minWidth) options.minWidth = spec.minWidth
  if (spec.minHeight) options.minHeight = spec.minHeight
  if (spec.background) options.backgroundColor = spec.background
  if (spec.position) {
    options.x = spec.position[0]
    options.y = spec.position[1]
  }
  const win = new WebviewWindow(spec.label, options)
  if (spec.transparent && isLinuxHost()) {
    // Linux without a compositor cannot create transparent windows: fall back
    // to an opaque capsule window so the status island still works.
    void win.once('tauri://error', () => {
      const sep = spec.url.includes('?') ? '&' : '?'
      const fallback: ShellWindowOptions = {
        ...options,
        url: `${spec.url}${sep}opaque=1`,
        transparent: false,
        backgroundColor: '#111827',
      }
      new WebviewWindow(spec.label, fallback)
    })
  }
  return { opened: true, already: false }
}

/** 关闭一个子窗口（不存在时静默） */
export async function closeShellWindow(label: string): Promise<void> {
  const existing = await WebviewWindow.getByLabel(label)
  await existing?.close().catch(() => undefined)
}
