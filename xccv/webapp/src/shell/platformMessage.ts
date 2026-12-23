/**
 * 壳内事件接线：
 * - platform-message：壳转发的启动参数 / 单实例二次启动参数（发往平台主窗），
 *   语义对齐原各桌面壳的 on_platform_message；
 * - xc-shell：窗口间消息（灵动岛「部署平台」跳转、子窗关闭通知）；
 * - 桥事件经 emitLocal 注入，与后端推送同路分发到页面订阅者。
 */
import { emitTo, listen } from '@tauri-apps/api/event'
import { invoke } from '@tauri-apps/api/core'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { getAllWebviewWindows } from '@tauri-apps/api/webviewWindow'
import { getBridge } from '../bridge'
import { isShell, shellInfo } from './tauri'
import { ISLAND_WINDOW } from './island'
import { DEPLOY_VIEW_KEYS, launchPlatformExe } from './tauriGui'
import { openShellWindow, subWindowSpecs } from './windows'

type Navigate = (route: string) => void

/** 带子窗口的平台键（主界面 / 训练 / 模型工具） */
const HAS_SUBWINDOWS = new Set(['main', 'training', 'tools'])

interface ShellMessage {
  kind: 'navigate' | 'subwindow-closed'
  route?: string
  label?: string
  view?: string | null
  project?: string | null
}

/** 打开某个工具窗（百宝箱子工具 / 剪枝 / 加速） */
export async function openToolWindow(tool: string): Promise<{ opened: boolean; already: boolean }> {
  let spec = null
  if (tool === 'prune' || tool === 'accel' || tool === 'toolbox') spec = subWindowSpecs[tool]()
  else if (tool.startsWith('toolbox:')) spec = subWindowSpecs.toolboxTool(tool.slice('toolbox:'.length))
  return spec ? openShellWindow(spec) : { opened: false, already: false }
}

async function onPlatformMessage(key: string, args: string[], navigate: Navigate): Promise<void> {
  const list = (args ?? []).map((a) => String(a).trim()).filter(Boolean)
  let projectOpened = false
  for (const item of list) {
    if (key === 'main') {
      if (item === 'deploy') {
        navigate('deploy')
      } else if (/\.(json|xvap)$/i.test(item)) {
        // 流程文件：流程图平台独立进程直接载入（单实例守卫转发路径）
        navigate('flow')
        void launchPlatformExe('flow', item)
        getBridge().emitLocal('system.navigate', { route: 'flow', flow: item })
      } else if (DEPLOY_VIEW_KEYS[item]) {
        void launchPlatformExe(DEPLOY_VIEW_KEYS[item])
      }
    } else if (key === 'training') {
      await openShellWindow(subWindowSpecs.project(item))
      projectOpened = true
    } else if (key === 'annotation') {
      getBridge().emitLocal('annot.open_dir', { root: item })
    } else if (key === 'tools') {
      await openToolWindow(item)
    } else if (key === 'deploy' && DEPLOY_VIEW_KEYS[item]) {
      // 部署壳直达参数：交给对应平台进程（单实例聚焦）
      void launchPlatformExe(DEPLOY_VIEW_KEYS[item])
    }
  }
  if (key === 'training' && !projectOpened) {
    // 主界面再次点击训练平台：列表窗复活并重读项目列表
    getBridge().emitLocal('training.projects_changed', { name: '' })
  }
}

/** 随应用根常驻；返回卸载函数 */
export async function installShellEvents(navigate: Navigate): Promise<() => void> {
  if (!isShell()) return () => undefined
  const info = await shellInfo()
  const win = getCurrentWindow()
  const label = win.label
  const offs: Array<() => void> = []

  if (label === info.key) {
    // 本进程的启动参数由壳暂存，页面就绪后一次性取走（不依赖事件时序）
    offs.push(await listen<{ args: string[] }>('platform-message', (ev) => {
      void onPlatformMessage(info.key, ev.payload?.args ?? [], navigate)
    }))
    const startup = await invoke<string[]>('startup_args').catch(() => [] as string[])
    if (startup.length) void onPlatformMessage(info.key, startup, navigate)
    offs.push(await listen<ShellMessage>('xc-shell', (ev) => {
      const message = ev.payload
      if (message.kind === 'navigate' && message.route) {
        navigate(message.route)
        void win.show().catch(() => undefined)
        void win.setFocus().catch(() => undefined)
      } else if (message.kind === 'subwindow-closed' && message.view === 'project') {
        // 项目窗关闭：列表窗重读项目列表
        getBridge().emitLocal('training.projects_changed', { name: message.project ?? '' })
      }
    }))
    // 平台主窗在子窗仍开着时关闭 = 仅隐藏（再次启动即复活），避免子窗
    // 失去宿主后成为「桥已死」的僵尸窗；灵动岛不计入
    if (HAS_SUBWINDOWS.has(info.key)) {
      offs.push(await win.onCloseRequested(async (event) => {
        const others = (await getAllWebviewWindows()).filter(
          (w) => w.label !== info.key && w.label !== ISLAND_WINDOW)
        if (!others.length) return
        event.preventDefault()
        await win.hide().catch(() => undefined)
      }))
    }
  } else if (label !== ISLAND_WINDOW) {
    // 子窗关闭即通知平台主窗
    const params = new URLSearchParams(window.location.search)
    offs.push(await win.onCloseRequested(() => {
      void emitTo(info.key, 'xc-shell', {
        kind: 'subwindow-closed', label,
        view: params.get('view'), project: params.get('project'),
      } as ShellMessage)
    }))
  }
  return () => offs.forEach((off) => off())
}
