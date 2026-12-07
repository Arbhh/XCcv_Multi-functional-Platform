import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useBridgeStatus } from '../bridge/react'

const PATIENCE_MS = 20_000

/**
 * 握手等待卡（复刻桌面端 splash.LoadingSplash）。
 *
 * 桌面端各平台在导入重型组件期间显示"加载中"卡片；Web 版没有这段卡顿，
 * 但桥握手期间（QWebChannel 注入 + 自举往返）页面同样无可交互内容——
 * 本组件在握手进行中显示同一张卡（品牌顶条 + 标题 + 提示 + 不确定进度
 * 条），握手完成或失败即收起；超 20s 提示可继续等待（与桌面端同款耐心文案）。
 */
export default function HandshakeSplash({ route }: { route: string }) {
  const { t } = useTranslation('common')
  const status = useBridgeStatus()
  const [patience, setPatience] = useState(false)

  useEffect(() => {
    if (status.state !== 'connecting') return
    setPatience(false)
    const timer = window.setTimeout(() => setPatience(true), PATIENCE_MS)
    return () => window.clearTimeout(timer)
  }, [status.state])

  if (status.state !== 'connecting') return null
  const name = route === 'testing'
    ? t('domainMeta.testing.title')
    : t('app.title')
  const title = name.startsWith('XCcv') ? name : `XCcv ${name}`

  return (
    <div className="splash-veil" role="status" aria-live="polite">
      <div className="splash-card">
        <div className="splash-topbar" />
        <div className="splash-title">{title}</div>
        <div className="splash-message">
          {patience ? t('splash.patience') : t('splash.loading')}
        </div>
        <div className="splash-track">
          <div className="splash-track-groove" />
          <div className="splash-track-slider" />
        </div>
      </div>
    </div>
  )
}
