/**
 * 桌面壳窗口装饰（网页自绘标题栏）：
 * - TitleButtons：最小化 / 最大化还原 / 关闭；
 * - TitleBar：独立窗口顶部标题栏（拖拽区 + 标题 + 窗口按钮）；
 * - ShellChrome：握手期间悬浮在等待卡之上的标题栏（无边框窗口随时可拖动、
 *   可关闭）、首帧提交后显示窗口、自检模式上报握手结果。
 * 仅桌面壳内渲染；浏览器开发态为空。
 */
import { useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { useBridgeStatus } from '../bridge/react'
import { isShell, reportSelftest, shellInfo } from './tauri'
import './shell.css'

export function TitleButtons() {
  const { t } = useTranslation('common')
  const [maximized, setMaximized] = useState(false)

  useEffect(() => {
    if (!isShell()) return
    const win = getCurrentWindow()
    const sync = () => {
      void win.isMaximized().then(setMaximized).catch(() => undefined)
    }
    void sync()
    const off = win.onResized(() => void sync())
    return () => {
      void off.then((fn) => fn()).catch(() => undefined)
    }
  }, [])

  if (!isShell()) return null
  return (
    <div className="xc-titlebtns">
      <button
        type="button"
        className="xc-titlebtn"
        aria-label={t('titlebar.min')}
        title={t('titlebar.min')}
        data-testid="xc-title-min"
        onClick={() => void getCurrentWindow().minimize()}
      >
        <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
          <path d="M0 5h10" stroke="currentColor" strokeWidth="1" />
        </svg>
      </button>
      <button
        type="button"
        className="xc-titlebtn"
        aria-label={maximized ? t('titlebar.restore') : t('titlebar.max')}
        title={maximized ? t('titlebar.restore') : t('titlebar.max')}
        data-testid="xc-title-max"
        onClick={() => void getCurrentWindow().toggleMaximize()}
      >
        {maximized ? (
          <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
            <path d="M2.5 2.5V0.5h7v7h-2" fill="none" stroke="currentColor" strokeWidth="1" />
            <rect x="0.5" y="2.5" width="7" height="7" fill="none" stroke="currentColor" strokeWidth="1" />
          </svg>
        ) : (
          <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
            <rect x="0.5" y="0.5" width="9" height="9" fill="none" stroke="currentColor" strokeWidth="1" />
          </svg>
        )}
      </button>
      <button
        type="button"
        className="xc-titlebtn xc-titlebtn-close"
        aria-label={t('titlebar.close')}
        title={t('titlebar.close')}
        data-testid="xc-title-close"
        onClick={() => void getCurrentWindow().close()}
      >
        <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
          <path d="M0 0l10 10M10 0L0 10" stroke="currentColor" strokeWidth="1" />
        </svg>
      </button>
    </div>
  )
}

/** 独立窗口顶部标题栏：拖拽区 + 标题 + 右侧扩展位 + 窗口按钮 */
export function TitleBar({ title, right }: { title?: ReactNode; right?: ReactNode }) {
  const { t } = useTranslation('common')
  if (!isShell()) return null
  return (
    <header className="xc-titlebar" data-tauri-drag-region data-testid="xc-titlebar">
      <span className="xc-titlebar-title" data-tauri-drag-region>
        {title ?? t('app.title')}
      </span>
      <span className="xc-titlebar-stretch" data-tauri-drag-region />
      {right}
      <TitleButtons />
    </header>
  )
}

/**
 * 壳装配组件（随应用根常驻）：
 * - 握手期间：等待卡上方悬浮一条标题栏，无边框窗口可拖动、可关闭
 *   （`bare` 窗口——如灵动岛——不带标题栏）；
 * - 首帧渲染提交后显示窗口（此前窗口不可见，避免白屏闪烁）；
 * - 自检模式：握手终态即上报，由壳决定退出码。
 */
export function ShellChrome({ title, bare = false }: { title: string; bare?: boolean }) {
  const status = useBridgeStatus()
  const shown = useRef(false)

  useEffect(() => {
    if (!isShell() || shown.current) return
    shown.current = true
    void shellInfo()
      .then((info) => {
        // 自检不显示窗口：隐藏窗口内页面照常加载与握手
        if (info.selftest) return
        window.setTimeout(() => void getCurrentWindow().show().catch(() => undefined), 0)
      })
      .catch(() => undefined)
  }, [])

  useEffect(() => {
    if (status.state === 'connecting') return
    void reportSelftest(status.state === 'ready', status.message ?? '')
  }, [status.state, status.message])

  if (bare || !isShell() || status.state !== 'connecting') return null
  return (
    <div className="xc-titlebar xc-titlebar-float">
      <span className="xc-titlebar-title">{title}</span>
      <span className="xc-titlebar-stretch" />
      <TitleButtons />
    </div>
  )
}
