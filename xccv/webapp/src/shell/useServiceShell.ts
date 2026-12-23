/**
 * 推理服务子窗的桌面壳行为：托盘常驻（语言切换即重建菜单）、关闭 = 缩到
 * 托盘（服务与灵动岛继续运行）、托盘「退出」先停服再收尾；服务窗打开后
 * 按偏好恢复灵动岛。浏览器开发态为空操作。
 */
import { useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { invoke } from '@tauri-apps/api/core'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { deployApi } from '../bridge/api'
import { closeIsland, islandOpen, restoreIsland, syncIsland } from './island'
import { isShell } from './tauri'
import { installServiceTray, rebuildServiceTrayMenu, removeServiceTray, serviceTrayAvailable, type ServiceTrayActions } from './tray'

async function showWindow(): Promise<void> {
  const win = getCurrentWindow()
  await win.unminimize().catch(() => undefined)
  await win.show().catch(() => undefined)
  await win.setFocus().catch(() => undefined)
}

export function useServiceShell(): void {
  const { i18n } = useTranslation()
  const lang = i18n.language
  const quitting = useRef(false)
  const actionsRef = useRef<ServiceTrayActions | null>(null)

  useEffect(() => {
    if (!isShell()) return
    const win = getCurrentWindow()
    const actions: ServiceTrayActions = {
      show: showWindow,
      stop: async () => {
        await deployApi.stop().catch(() => undefined)
      },
      quit: async () => {
        quitting.current = true
        await actions.stop()
        await closeIsland()
        await removeServiceTray()
        // 托盘退出必须结束整个平台进程（连同桥宿主），不能只关窗口。
        await invoke('quit_app').catch(() => win.close().catch(() => undefined))
      },
      toggleIsland: async () => {
        await syncIsland(!(await islandOpen()))
        // 菜单「显示 / 隐藏灵动岛」文案随开关状态翻转
        await rebuildServiceTrayMenu().catch(() => undefined)
      },
      islandOn: () => islandOpen(),
    }
    actionsRef.current = actions
    const off = win.onCloseRequested(async (event) => {
      if (quitting.current) return
      if (!serviceTrayAvailable()) {
        // 无托盘环境：关闭即真退出（同步停服），避免窗口消失后无处恢复
        quitting.current = true
        await actions.stop()
        await closeIsland()
        await removeServiceTray()
        await invoke('quit_app').catch(() => undefined)
        return
      }
      // 关闭 = 缩到托盘：推理服务与灵动岛继续运行
      event.preventDefault()
      await win.hide().catch(() => undefined)
    })
    void restoreIsland()
    return () => {
      void off.then((fn) => fn()).catch(() => undefined)
      void removeServiceTray()
      actionsRef.current = null
    }
  }, [])

  // 托盘随界面语言重建（挂载时动作已由上一个效果就绪）
  useEffect(() => {
    if (!actionsRef.current) return
    void installServiceTray(actionsRef.current)
  }, [lang])
}
