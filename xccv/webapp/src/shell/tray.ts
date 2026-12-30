/**
 * 推理服务托盘（服务子窗存在期间常驻）：显示服务窗 / 灵动岛开关 /
 * 停止推理服务 / 退出。关闭服务窗 = 缩到托盘，服务继续运行；
 * 菜单文案随界面语言重建。
 */
import i18next from 'i18next'
import { Image } from '@tauri-apps/api/image'
import { Menu } from '@tauri-apps/api/menu'
import { TrayIcon } from '@tauri-apps/api/tray'
import { isLinuxHost } from '../lib/platform'
import { isShell } from './tauri'

const t = (key: string): string => i18next.t(`common:${key}`, { defaultValue: key })

export interface ServiceTrayActions {
  show: () => void
  stop: () => Promise<void>
  quit: () => Promise<void>
  toggleIsland: () => Promise<void>
  islandOn: () => Promise<boolean>
}

let tray: TrayIcon | null = null
let actions: ServiceTrayActions | null = null
// 托盘创建/卸载串行化：Linux AppIndicator 的 DBus 对象路径按托盘 id 固定，
// 旧对象尚未注销就重建会报「已导出对象」并丢菜单（快速切页或换语言时）
let trayQueue: Promise<void> = Promise.resolve()

function enqueueTray<T>(task: () => Promise<T>): Promise<T> {
  const run = trayQueue.then(task, task)
  trayQueue = run.then(() => undefined, () => undefined)
  return run
}

/** 托盘是否已就位（系统无托盘或创建失败时为 false：关闭服务窗须真退出） */
export function serviceTrayAvailable(): boolean {
  return tray !== null
}

/** 卸载托盘（语言切换重建前，或真正退出时） */
export function removeServiceTray(): Promise<void> {
  return enqueueTray(async () => {
    const current = tray
    tray = null
    actions = null
    if (current) await current.close().catch(() => undefined)
  })
}

/** 创建（或重建）托盘；返回卸载函数 */
export function installServiceTray(current: ServiceTrayActions): Promise<() => void> {
  if (!isShell()) return Promise.resolve(() => undefined)
  return enqueueTray(async () => {
    const previous = tray
    tray = null
    if (previous) await previous.close().catch(() => undefined)
    actions = current
    const bytes = new Uint8Array(await (await fetch('icons/deploy.png')).arrayBuffer())
    tray = await TrayIcon.new({
      id: 'xccv-service',
      icon: await Image.fromBytes(bytes),
      tooltip: t('tray.tooltip'),
      // Windows/macOS：左键单击 = 显示服务窗，菜单走右键；
      // Linux（AppIndicator）不派发左键事件：左键直接弹菜单（含「显示推理服务窗」）。
      showMenuOnLeftClick: isLinuxHost(),
      action: (event) => {
        // 仅左键弹起触发显示；右键留给菜单，否则菜单弹出即被服务窗抢焦点闪没
        if (event.type === 'Click' && event.button === 'Left' && event.buttonState === 'Up') actions?.show()
      },
    })
    await rebuildServiceTrayMenuInner()
    return () => void removeServiceTray()
  })
}

/** 语言切换或灵动岛状态变化后重建菜单（入队串行，避免与安装竞态丢一次重建） */
export function rebuildServiceTrayMenu(): Promise<void> {
  return enqueueTray(rebuildServiceTrayMenuInner)
}

async function rebuildServiceTrayMenuInner(): Promise<void> {
  const current = tray
  if (!current || !actions) return
  const handlers = actions
  const islandOn = await handlers.islandOn()
  const menu = await Menu.new({
    items: [
      { id: 'show', text: t('tray.show'), action: () => handlers.show() },
      {
        id: 'island',
        text: islandOn ? t('tray.hideIsland') : t('tray.showIsland'),
        action: () => void handlers.toggleIsland(),
      },
      { id: 'stop', text: t('tray.stop'), action: () => void handlers.stop() },
      { id: 'quit', text: t('tray.quit'), action: () => void handlers.quit() },
    ],
  })
  await current.setMenu(menu).catch(() => undefined)
}
