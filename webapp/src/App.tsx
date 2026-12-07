import { useEffect } from 'react'
import { App as AntdApp, Button, Card, ConfigProvider, Space, Switch, Tag, Typography } from 'antd'
import enUS from 'antd/locale/en_US'
import zhCN from 'antd/locale/zh_CN'
import { useTranslation } from 'react-i18next'
import { useBridgeEvent } from './bridge/react'
import { useHashRoute, initialRouteFromQuery, navigate } from './app/routing'
import { BridgeStatusBar } from './app/BridgeStatusBar'
import { antdThemeFor, applyThemeAttr } from './app/theme'
import HandshakeSplash from './app/HandshakeSplash'
import SegTabs from './app/SegTabs'
import { applyBootstrap, applyRemoteLang, applyRemoteTheme, setLang, setTheme, usePrefs } from './app/preferences'
import { domains } from './pages/registry'
import type { Lang } from './i18n'
import TestingPage from './pages/testing/TestingPage'
import './App.css'

export default function App() {
  const prefs = usePrefs()
  const { t } = useTranslation('common')
  const [route, go] = useHashRoute()

  // 启动参数里的初始路由（桌面壳 ?route=）；桥自举同步语言与主题
  useEffect(() => {
    if (initialRouteFromQuery()) navigate(initialRouteFromQuery())
    void applyBootstrap()
  }, [])

  // 主题落到根节点属性：tokens.css 的 [data-theme='dark'] 据此覆盖变量
  useEffect(() => { applyThemeAttr(prefs.theme) }, [prefs.theme])

  useBridgeEvent('system.language', (d) => applyRemoteLang(d.lang))
  useBridgeEvent('system.theme', (d) => applyRemoteTheme(d.theme))
  useBridgeEvent('system.navigate', (d) => {
    if (d.route) navigate(d.route)
  })

  const dark = prefs.theme === 'dark'
  // 桌面壳承载：壳层窗口自带标题与任务栏图标，页面不再重复应用壳标题栏
  // （语言/主题切换由主界面「设置」统一承担，壳内页面跟随）。
  const inShell = typeof window !== 'undefined' && window.location.protocol === 'file:'
  // 壳内路由锁：壳只承载已迁移的域（当前=测试平台）。浏览器式历史导航
  // （右键菜单 Back / Alt+← / 鼠标侧键）退到空路由时，域导航卡片页
  // 不得在壳内露出——web 化平台不得出现与平台无关的内容；浏览器开发态
  // 保留九域导航不受影响。
  const routeForRender = inShell && route !== 'testing' ? 'testing' : route
  useEffect(() => {
    if (inShell && route !== 'testing') navigate('testing', true)
  }, [inShell, route])

  return (
    <ConfigProvider
      locale={prefs.lang === 'en' ? enUS : zhCN}
      theme={antdThemeFor(prefs.theme)}
    >
      <AntdApp>
        <HandshakeSplash route={routeForRender} />
        <div className={inShell ? 'shell shell-bare' : 'shell'}>
          {!inShell && (
            <header className="shell-header">
              <Button type="text" className="shell-title" onClick={() => go('')}>
                {t('app.title')}
              </Button>
              <span className="shell-subtitle">{t('app.subtitle')}</span>
              <Space size={12} className="shell-tools">
                <BridgeStatusBar />
                <SegTabs
                  ariaLabel={t('lang.label')}
                  value={prefs.lang}
                  onChange={(v) => void setLang(v as Lang)}
                  options={[
                    { label: t('lang.zh'), value: 'zh' },
                    { label: t('lang.en'), value: 'en' },
                  ]}
                />
                <span className="shell-tool-label">{t('theme.label')}</span>
                <Switch
                  aria-label={t('theme.label')}
                  checked={dark}
                  checkedChildren={t('theme.dark')}
                  unCheckedChildren={t('theme.light')}
                  onChange={(checked) => setTheme(checked ? 'dark' : 'light')}
                />
              </Space>
            </header>
          )}
          <main className="shell-body">
            {routeForRender === 'testing' ? (
              <TestingPage onBack={() => go('')} />
            ) : (
              <Home onOpen={(path) => go(path)} />
            )}
          </main>
        </div>
      </AntdApp>
    </ConfigProvider>
  )
}

/** 功能域卡片导航（与桌面端主界面同构；各域随迁移里程碑逐个开放） */
function Home({ onOpen }: { onOpen: (path: string) => void }) {
  const { t } = useTranslation('common')
  return (
    <section className="domain-grid" aria-label={t('domain.allCards')}>
      {domains.map((d) => {
        const meta = t(`domainMeta.${d.id}`, { returnObjects: true }) as { title: string; description: string }
        return (
          <Card
            key={d.id}
            className={d.available ? 'card card-open' : 'card'}
            data-domain={d.id}
            onClick={() => d.available && d.route && onOpen(d.route)}
          >
            <div className="card-head">
              <h2>{meta?.title ?? d.title}</h2>
              <Tag className="badge" bordered={false} color="cyan">{t(`phase.${d.phase}`)}</Tag>
            </div>
            <Typography.Text type="secondary">{meta?.description ?? d.description}</Typography.Text>
            <div className="card-state">
              {d.available ? t('domain.enter') : t('domain.locked')}
            </div>
          </Card>
        )
      })}
    </section>
  )
}
