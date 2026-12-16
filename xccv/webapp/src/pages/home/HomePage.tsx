/**
 * 主界面 AI 平台页：1:1 复刻桌面端 app.py _build_ai_page。
 * Hero（欢迎语 + 四步副标题）+ 最近项目横排小卡 + 2×2 平台卡片网格
 * + 右下版本号；搜索激活时隐藏 Hero 呈现纯结果视图（对齐 _apply_search）。
 */
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import type { TFunction } from 'i18next'
import { homeApi, systemApi } from '../../bridge/api'
import { p } from '../../lib/punct'
import { useBridgeEvent } from '../../bridge/react'
import './home.css'

/** 平台卡片：key / 图标 / 渐变底（起, 止）——文案走 i18n（对齐 Qt _PLATFORMS） */
const CARDS = [
  { key: 'annotation', icon: 'icons/annotation.png', grad: ['#5b9df5', '#3a7ce0'] },
  { key: 'training', icon: 'icons/training.png', grad: ['#f6a13c', '#ef7f1a'] },
  { key: 'testing', icon: 'icons/testing.png', grad: ['#57c793', '#2fae66'] },
  { key: 'tools', icon: 'icons/tools.png', grad: ['#9d6bf0', '#7c4fe0'] },
] as const

export interface RecentProject {
  name: string
  task: string
  mtime: number
}

/** 相对时间：对齐桌面端 ui_widgets.relative_time（刚刚/分钟/小时/天/日期回退） */
export function relativeTime(mtimeSec: number, t: TFunction<'common'>): string {
  const diff = Date.now() / 1000 - mtimeSec
  if (diff < 60) return t('home.time.justNow')
  if (diff < 3600) return t('home.time.minAgo', { n: Math.floor(diff / 60) })
  if (diff < 86400) return t('home.time.hourAgo', { n: Math.floor(diff / 3600) })
  if (diff < 86400 * 30) return t('home.time.dayAgo', { n: Math.floor(diff / 86400) })
  const d = new Date(mtimeSec * 1000)
  const pad = (x: number) => String(x).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`
}

export default function HomePage({ query, onLaunch }: {
  query: string
  onLaunch: (key: string, name?: string) => void
}) {
  const { t } = useTranslation('common')
  const [recent, setRecent] = useState<RecentProject[]>([])
  const [version, setVersion] = useState('')

  const refresh = () => {
    homeApi.recentProjects().then((r) => setRecent(r.projects)).catch(() => undefined)
    systemApi.bootstrap().then((b) => setVersion(b.version)).catch(() => undefined)
  }
  useEffect(refresh, [])
  // 项目在训练平台开/关后回 AI 页即刷新（对齐 Qt showEvent/ActivationChange 三时机）
  useBridgeEvent('training.projects_changed', refresh)

  const q = query.trim().toLowerCase()
  // 搜索：平台卡按标题/描述过滤，最近项目按名称过滤（对齐 Qt _apply_search）
  const cardHit = (key: string) => {
    if (!q) return true
    const title = String(t(`home.cards.${key}.title`)).toLowerCase()
    const desc = String(t(`home.cards.${key}.desc`)).toLowerCase()
    return title.includes(q) || desc.includes(q)
  }
  const recentHit = recent.filter((r) => !q || r.name.toLowerCase().includes(q))
  const showRecent = q ? recentHit.length > 0 : recent.length > 0

  return (
    <div className="home-page">
      {!q && (
        <div className="home-hero">
          <img className="home-hero-logo" src="icons/app.png" alt="" />
          <div>
            <h1 className="home-hero-title">{t('home.hero.title')}</h1>
            <p className="home-hero-sub">{t('home.hero.sub')}</p>
          </div>
        </div>
      )}
      {showRecent && (
        <div className="home-recent">
          <div className="home-recent-hint">{t('home.recent')}</div>
          <div className="home-recent-row">
            {recentHit.map((r) => (
              <button
                key={r.name}
                type="button"
                className="home-recent-chip"
                title={`${t('home.openProject')}${p('quote', { text: r.name })}`}
                onClick={() => onLaunch('training', r.name)}
              >
                <span className="home-recent-name">{r.name}</span>
                <span className="home-recent-time">{relativeTime(r.mtime, t)}</span>
              </button>
            ))}
          </div>
        </div>
      )}
      <div className="home-grid">
        {CARDS.map((c) => cardHit(c.key) && (
          <button
            key={c.key}
            type="button"
            className="home-card"
            data-platform={c.key}
            onClick={() => onLaunch(c.key)}
          >
            <span
              className="home-card-icon"
              style={{ background: `linear-gradient(160deg, ${c.grad[0]}, ${c.grad[1]})` }}
            >
              <img src={c.icon} alt="" />
            </span>
            <span className="home-card-title">{t(`home.cards.${c.key}.title`)}</span>
            <span className="home-card-desc">{t(`home.cards.${c.key}.desc`)}</span>
            <span className="home-card-tip" style={{ color: c.grad[1] }}>
              {t('home.cardOpen')} →
            </span>
          </button>
        ))}
      </div>
      {version && <div className="home-version">XCcv v{version}</div>}
    </div>
  )
}
