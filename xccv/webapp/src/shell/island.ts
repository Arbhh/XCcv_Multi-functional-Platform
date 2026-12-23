/**
 * 推理服务灵动岛：置顶小窗 + 网页重绘的悬浮状态胶囊（见 IslandPage）。
 * 开关沿用全平台共享偏好 `island_enabled`；岛只在服务子窗存在期间存活，
 * 与原桌面壳的归属一致。位置取共享偏好 `island_pos`，没有则落在主屏
 * 顶部居中；拖动结束后由页面写回偏好。
 */
import { currentMonitor, getCurrentWindow } from '@tauri-apps/api/window'
import { WebviewWindow } from '@tauri-apps/api/webviewWindow'
import { deployApi, systemApi } from '../bridge/api'
import { isShell } from './tauri'
import { closeShellWindow, openShellWindow, subWindowSpecs } from './windows'

export const SERVICE_WINDOW = 'service'
export const ISLAND_WINDOW = 'island'
/** 胶囊宽度与主屏顶部留白（逻辑像素，与窗口规格一致） */
const WIDTH = 440
const TOP_MARGIN = 8

let syncing: Promise<void> | null = null

export async function serviceWindowOpen(): Promise<boolean> {
  // 推理服务现在是独立平台进程：主窗标签即平台键；旧标签 service 兼容。
  const label = getCurrentWindow().label
  if (label === SERVICE_WINDOW || label === 'deploy') return true
  return !!(await WebviewWindow.getByLabel(SERVICE_WINDOW))
}

export async function islandOpen(): Promise<boolean> {
  return !!(await WebviewWindow.getByLabel(ISLAND_WINDOW))
}

async function islandPosition(saved: unknown): Promise<[number, number]> {
  if (Array.isArray(saved) && saved.length === 2
      && Number.isFinite(saved[0]) && Number.isFinite(saved[1])) {
    return [saved[0], saved[1]]
  }
  // 首次：主屏顶部居中（显示器信息不可得时由系统居中）
  const monitor = await currentMonitor().catch(() => null)
  if (!monitor) return [0, 0]
  const factor = monitor.scaleFactor || 1
  return [
    (monitor.position.x + monitor.size.width / 2) / factor - WIDTH / 2,
    monitor.position.y / factor + TOP_MARGIN,
  ]
}

/** 服务子窗打开后按偏好恢复灵动岛 */
export async function restoreIsland(): Promise<void> {
  if (!isShell() || !(await serviceWindowOpen())) return
  try {
    const status = await deployApi.status()
    if (status.island_enabled) {
      await openShellWindow(subWindowSpecs.island(await islandPosition(status.island_pos)))
    }
  } catch {
    // 服务状态不可得时本次不恢复，下次开关即修正
  }
}

/**
 * 切换灵动岛并落偏好。服务子窗未开时只记开关（岛随服务子窗创建），
 * 避免在没有任何服务窗的进程里留下孤立的悬浮窗。
 */
export function syncIsland(enabled: boolean): Promise<void> {
  if (!isShell()) return Promise.resolve()
  if (syncing) return syncing
  syncing = (async () => {
    try {
      await systemApi.setPrefs('island_enabled', enabled)
    } catch {
      // 偏好落盘失败不阻断当次开关
    }
    if (!enabled || !(await serviceWindowOpen())) {
      await closeShellWindow(ISLAND_WINDOW)
      return
    }
    const status = await deployApi.status().catch(() => null)
    await openShellWindow(subWindowSpecs.island(await islandPosition(status?.island_pos)))
  })().finally(() => {
    syncing = null
  })
  return syncing
}

/** 服务子窗真正退出：收掉岛，不改用户开关 */
export function closeIsland(): Promise<void> {
  return closeShellWindow(ISLAND_WINDOW)
}
