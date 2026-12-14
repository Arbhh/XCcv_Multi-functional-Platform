import { useState } from 'react'
import type { CSSProperties } from 'react'
import { App as AntdApp, Button } from 'antd'
import { ArrowLeftOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import { toolsApi } from '../../bridge/api'
import { BridgeStatusBar } from '../../app/BridgeStatusBar'
import PruneView from './PruneView'
import AccelView from './AccelView'
import ToolboxView from './ToolboxView'
import './tools.css'

type View = 'prune' | 'accel' | 'toolbox'
type CardView = View | 'defectgen'
const CARDS: CardView[] = ['prune', 'accel', 'defectgen', 'toolbox']
const ICONS: Record<CardView, string> = {
  prune: 'icons/prune.png',
  accel: 'icons/accelerate.png',
  defectgen: 'icons/defectgen.png',
  toolbox: 'icons/toolbox.png',
}
const COLOR: Record<CardView, string> = {
  prune: '#7c5cd6',
  accel: '#f59e0b',
  defectgen: '#2e8b57',
  toolbox: '#11809c',
}

function viewFromQuery(): View | null {
  const v = new URLSearchParams(window.location.search).get('view')
  return v === 'prune' || v === 'accel' || v === 'toolbox' ? v : null
}

function toolFromQuery(): 'label_replace' | 'label_delete' | 'dataset_move' | 'tiling_export' | 'video_frames' | null {
  const v = new URLSearchParams(window.location.search).get('tool')
  return v === 'label_replace' || v === 'label_delete' || v === 'dataset_move'
    || v === 'tiling_export' || v === 'video_frames' ? v : null
}

/** 模型工具：Qt 同构 4 卡首页；桌面壳 ?view= 直达剪枝/加速/百宝箱独立窗。 */
export default function ToolsPage() {
  const { t } = useTranslation('modeltools')
  const { message } = AntdApp.useApp()
  const [initial] = useState(viewFromQuery)
  const [active, setActive] = useState<View | null>(initial)
  const [initialTool] = useState(toolFromQuery)
  const [busy, setBusy] = useState<CardView | null>(null)

  const openCard = async (view: CardView) => {
    if (busy) return   // 防快速双击：一次点击只弹一条提示/只拉起一次进程
    setBusy(view)
    try {
      try {
        const r = await toolsApi.openWindow(view)
        if (r.opened) return   // 宿主已开窗/拉起独立进程（缺陷生成同构 Qt）
        if (view === 'defectgen' && r.error) {
          void message.error(r.error)   // 如实展示桥侧真实失败原因
          return
        }
      } catch {
        // 浏览器开发态：宿主窗钩子不可达，走页内兜底/提示
      }
      if (view === 'defectgen') {
        void message.info(t('home.defectgenHint'))
        return
      }
      setActive(view)
    } finally {
      setBusy(null)
    }
  }

  if (active) {
    return (
      <section className="tools-page tools-page-view">
        {!initial && (
          <div className="tools-back">
            <Button icon={<ArrowLeftOutlined />} onClick={() => setActive(null)}>{t('back')}</Button>
          </div>
        )}
        {active === 'prune' ? <PruneView />
          : active === 'accel' ? <AccelView />
            : <ToolboxView initialTool={initialTool} />}
      </section>
    )
  }

  return (
    <section className="tools-page" data-testid="tools-home">
      <header className="tools-view-head tools-page-head">
        <div className="tools-page-heading">
          <h1>{t('home.title')}</h1>
          <p>{t('home.subtitle')}</p>
        </div>
        <span className="tools-bridge-status"><BridgeStatusBar /></span>
      </header>
      <div className="tools-card-grid">
        {CARDS.map((view) => (
          <div
            key={view}
            className="tools-card"
            style={{ '--card-color': COLOR[view] } as CSSProperties}
            data-testid="tool-card"
            data-view={view}
            role="button"
            tabIndex={0}
            onClick={() => void openCard(view)}
            onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') void openCard(view) }}
          >
            <div className="tools-card-head">
              <img className="tools-card-icon" src={ICONS[view]} alt="" />
              <h2>{t(`home.cards.${view}.title`)}</h2>
            </div>
            <p className="tools-card-desc">{t(`home.cards.${view}.desc`)}</p>
            <div className="tools-card-foot">{t('home.open')}</div>
          </div>
        ))}
      </div>
    </section>
  )
}
