import { useState } from 'react'
import type { CSSProperties } from 'react'
import { Button } from 'antd'
import { ArrowLeftOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import { deployApi } from '../../bridge/api'
import { isLinuxHost } from '../../lib/platform'
import ServiceView from './ServiceView'
import ModelsView from './ModelsView'
import CSharpView from './CSharpView'
import './deploy.css'

type View = 'service' | 'models' | 'csharp'
const VIEWS: View[] = ['service', 'models', 'csharp']
/** 仅 Windows 提供的视图（C# Demo 依赖 .NET Framework）：Linux 隐藏入口并给说明 */
const WINDOWS_ONLY_VIEWS: View[] = ['csharp']
const availableViews = (): View[] => (
  isLinuxHost() ? VIEWS.filter((v) => !WINDOWS_ONLY_VIEWS.includes(v)) : VIEWS
)
const ICONS: Record<View, string> = {
  service: 'icons/deploy.png',
  models: 'icons/model_load.png',
  csharp: 'icons/csharp_demo.png',
}
const COLOR: Record<View, string> = {
  service: '#11809c',
  models: '#7c5cd6',
  csharp: '#2e8b57',
}

function viewFromQuery(): View | null {
  const v = new URLSearchParams(window.location.search).get('view')
  return availableViews().includes(v as View) ? v as View : null
}

/** 部署平台：Qt 同构卡片墙；桌面壳 ?view= 直接渲染对应独立窗口视图。 */
export default function DeployPage() {
  const { t } = useTranslation('deploy')
  const [initial] = useState(viewFromQuery)
  const [active, setActive] = useState<View | null>(initial)

  const openCard = async (view: View) => {
    try {
      const r = await deployApi.openWindow(view)
      if (r.opened) return
    } catch {
      // 浏览器态无宿主钩子：页内视图兜底
    }
    setActive(view)
  }

  if (active) {
    return (
      <section className="deploy-page deploy-page-view">
        {!initial && (
          <div className="deploy-back">
            <Button icon={<ArrowLeftOutlined />} onClick={() => setActive(null)}>{t('back')}</Button>
          </div>
        )}
        {active === 'service' ? <ServiceView /> : active === 'models' ? <ModelsView /> : <CSharpView />}
      </section>
    )
  }

  return (
    <section className="deploy-page" data-testid="deploy-home">
      <header className="deploy-view-head">
        <h1>{t('home.title')}</h1>
        <p>{t('home.subtitle')}</p>
      </header>
      <div className="deploy-card-grid">
        {availableViews().map((view) => (
          <div
            key={view}
            className="deploy-card"
            style={{ '--card-color': COLOR[view] } as CSSProperties}
            data-testid="deploy-card"
            data-view={view}
            role="button"
            tabIndex={0}
            onClick={() => void openCard(view)}
            onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') void openCard(view) }}
          >
            <div className="deploy-card-head">
              <img className="deploy-card-icon" src={ICONS[view]} alt="" />
              <h2>{t(`home.cards.${view}.title`)}</h2>
            </div>
            <p className="deploy-card-desc">{t(`home.cards.${view}.desc`)}</p>
            <div className="deploy-card-foot">{t(`home.cards.${view}.hint`)}</div>
          </div>
        ))}
      </div>
      <footer className="deploy-home-foot">
        {t('home.footnote')}
        {isLinuxHost() && <div className="deploy-home-note" data-testid="deploy-linux-note">{t('home.linuxCsharpNote')}</div>}
      </footer>
    </section>
  )
}
