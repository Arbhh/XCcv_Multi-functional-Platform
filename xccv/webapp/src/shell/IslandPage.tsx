/**
 * 推理服务灵动岛（网页重绘）：置顶悬浮胶囊显示服务状态，悬停展开快捷面板
 * （已加载模型摘要 + 打开部署平台 / 复制 Key / 停止服务），移开自动收起。
 * 窗口位置由开窗方按全平台共享偏好落位（首次在主屏顶部居中），本页在
 * 拖动结束后把位置写回共享偏好。
 */
import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import type { TFunction } from 'i18next'
import { LogicalSize } from '@tauri-apps/api/dpi'
import { emitTo } from '@tauri-apps/api/event'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { deployApi, systemApi } from '../bridge/api'
import { useBridgeEvent } from '../bridge/react'
import { copyText } from '../pages/deploy/shared'
import { shellInfo } from './tauri'

const CAPSULE_H = 40
const PANEL_H = 236
const WIDTH = 440
/** 移开后延迟收起：拖动中鼠标瞬间越界不收 */
const LEAVE_DELAY_MS = 250

interface StatusView {
  status: string
  text: string
  url: string
  apiKey: string
  modelCount: number
}

function describe(status: Record<string, unknown> | undefined, t: TFunction<'common'>): StatusView {
  const state = String(status?.status ?? 'stopped')
  const running = state === 'running'
  const starting = state === 'starting'
  const health = status?.health as { models?: unknown } | null | undefined
  const count = Number(health?.models ?? 0) || 0
  return {
    status: state,
    text: running
      ? (count > 0 ? t('home.service.runningModels', { n: count }) : t('home.service.running'))
      : starting ? t('home.service.starting') : t('home.service.stopped'),
    url: running || starting ? String(status?.base_url ?? '') : '',
    apiKey: String(status?.api_key ?? ''),
    modelCount: count,
  }
}

export default function IslandPage() {
  const { t } = useTranslation('common')
  const [status, setStatus] = useState<Record<string, unknown>>({})
  const [models, setModels] = useState<string[]>([])
  const [expanded, setExpanded] = useState(false)
  const collapseTimer = useRef(0)
  const view = describe(status, t)

  // 窗口位置由开窗方按共享偏好落位（见 shell/island.ts）；本页只负责拖动后保存
  useEffect(() => {
    document.documentElement.classList.add('island-mode')
    void deployApi.status()
      .then((s) => setStatus(s as unknown as Record<string, unknown>))
      .catch(() => undefined)
    return () => {
      window.clearTimeout(collapseTimer.current)
      document.documentElement.classList.remove('island-mode')
    }
  }, [])
  useBridgeEvent('deploy.status_changed', (d) => setStatus(d as unknown as Record<string, unknown>))

  // 悬停展开 / 移开收起
  const enter = () => {
    window.clearTimeout(collapseTimer.current)
    setExpanded(true)
  }
  const leave = () => {
    window.clearTimeout(collapseTimer.current)
    collapseTimer.current = window.setTimeout(() => setExpanded(false), LEAVE_DELAY_MS)
  }

  // 窗口尺寸随展开态变化（逻辑尺寸）
  useEffect(() => {
    void getCurrentWindow()
      .setSize(new LogicalSize(WIDTH, expanded ? PANEL_H : CAPSULE_H))
      .catch(() => undefined)
  }, [expanded])

  // 拖动结束后保存位置（共享偏好，逻辑像素）
  useEffect(() => {
    const win = getCurrentWindow()
    let timer = 0
    const off = win.onMoved((ev) => {
      const pos = ev.payload
      window.clearTimeout(timer)
      timer = window.setTimeout(() => {
        void win.scaleFactor()
          .then((factor) => systemApi.setPrefs('island_pos',
            [Math.round(pos.x / (factor || 1)), Math.round(pos.y / (factor || 1))]))
          .catch(() => undefined)
      }, 500)
    })
    return () => {
      window.clearTimeout(timer)
      void off.then((fn) => fn()).catch(() => undefined)
    }
  }, [])

  // 展开时拉取已加载模型摘要
  useEffect(() => {
    if (!expanded) return
    void deployApi.models().then((m) => {
      const list = (m as { models?: Array<{ name?: string; id?: string }> }).models ?? []
      setModels(list.slice(0, 4).map((item) => String(item.name ?? item.id ?? '')))
    }).catch(() => setModels([]))
  }, [expanded])

  const openDeploy = async () => {
    const info = await shellInfo()
    await emitTo(info.key, 'xc-shell', { kind: 'navigate', route: 'deploy' })
  }
  const copyKey = async () => { await copyText(view.apiKey) }
  const stopService = async () => { await deployApi.stop().catch(() => undefined) }

  return (
    <div
      className={expanded ? 'island island-open' : 'island'}
      data-tauri-drag-region
      onMouseEnter={enter}
      onMouseLeave={leave}
    >
      <div
        className="island-capsule"
        aria-live="polite"
        data-testid="island-capsule"
        data-tauri-drag-region
      >
        <span className={view.status === 'starting' ? 'island-dot island-dot-breath' : 'island-dot'} data-state={view.status} data-tauri-drag-region />
        <span className="island-text" data-tauri-drag-region>{view.text}</span>
        <span className="island-arrow" data-tauri-drag-region>{expanded ? '▴' : '▾'}</span>
      </div>
      {expanded && (
        <div className="island-panel" data-testid="island-panel">
          <div className="island-panel-head">
            <span className="island-panel-title">{view.text}</span>
            <span className="island-panel-url">{view.url}</span>
          </div>
          <div className="island-panel-models">
            {models.length ? models.join(t('punct.listSep')) : t('island.noModels')}
          </div>
          <div className="island-panel-actions">
            <button type="button" className="island-btn" onClick={() => void openDeploy()}>{t('island.openDeploy')}</button>
            <button type="button" className="island-btn" onClick={() => void copyKey()}>{t('island.copyKey')}</button>
            <button type="button" className="island-btn island-btn-danger" onClick={() => void stopService()}>{t('island.stop')}</button>
          </div>
        </div>
      )}
    </div>
  )
}
