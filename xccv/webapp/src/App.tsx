import { useEffect, useMemo, useState } from 'react'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { App as AntdApp, Button, ConfigProvider, Modal, Select, Space, Switch } from 'antd'
import enUS from 'antd/locale/en_US'
import zhCN from 'antd/locale/zh_CN'
import { useTranslation } from 'react-i18next'
import { useBridgeEvent } from './bridge/react'
import { deployApi, systemApi } from './bridge/api'
import { useHashRoute, initialRouteFromQuery, navigate } from './app/routing'
import { BridgeStatusBar } from './app/BridgeStatusBar'
import { antdThemeFor, applyThemeAttr } from './app/theme'
import HandshakeSplash from './app/HandshakeSplash'
import GuideOverlay from './app/GuideOverlay'
import SegTabs from './app/SegTabs'
import NavIcon from './app/NavIcon'
import { applyBootstrap, applyRemoteLang, applyRemoteTheme, setLang, setTheme, usePrefs } from './app/preferences'
import type { Lang } from './i18n'
import AnnotatePage from './pages/annotate/AnnotatePage'
import DeployPage from './pages/deploy/DeployPage'
import FlowPage from './pages/flow/FlowPage'
import ToolsPage from './pages/modeltools/ToolsPage'
import TestingPage from './pages/testing/TestingPage'
import TrainingPage, { ProjectStandalone } from './pages/training/TrainingPage'
import WorkbenchPage from './pages/workbench/WorkbenchPage'
import { CompareView } from './pages/grid/CompareView'
import HomePage from './pages/home/HomePage'
import { ShellChrome, TitleBar, TitleButtons } from './shell/ShellChrome'
import IslandPage from './shell/IslandPage'
import { installShellEvents } from './shell/platformMessage'
import { installShellErrorReporting, isShell } from './shell/tauri'
import './App.css'
import './pages/home/home.css'

export default function App() {
  const prefs = usePrefs()
  const { t } = useTranslation('common')
  const [route, go] = useHashRoute()

  // 启动参数里的初始路由（桌面壳 ?route=，training/testing 各归其壳）；
  // 桥自举同步语言与主题。?view=project = 壳项目窗（独立窗口只渲染项目视图）
  const [initialRoute] = useState(initialRouteFromQuery)
  const [standaloneProject] = useState(
    () => new URLSearchParams(window.location.search).get('view') === 'project')
  // 实验对比独立窗（壳 ?route=training&view=compare&project=&runs=）
  const [standaloneCompare] = useState(
    () => new URLSearchParams(window.location.search).get('view') === 'compare')
  // 部署平台子功能独立窗（壳 ?route=deploy&view=service|models|csharp）：
  // 对齐 Qt 三独立顶级窗——只渲染纯视图，不再套主界面壳（套娃根因）
  const [standaloneDeployView] = useState(() => {
    const v = new URLSearchParams(window.location.search).get('view')
    return v === 'service' || v === 'models' || v === 'csharp' ? v : null
  })
  useEffect(() => {
    if (initialRoute) navigate(initialRoute)
    void applyBootstrap()
  }, [])

  // 主题落到根节点属性：tokens.css 的 [data-theme='dark'] 据此覆盖变量
  useEffect(() => { applyThemeAttr(prefs.theme) }, [prefs.theme])

  useBridgeEvent('system.language', (d) => applyRemoteLang(d.lang))
  useBridgeEvent('system.theme', (d) => applyRemoteTheme(d.theme))
  useBridgeEvent('system.navigate', (d) => {
    if (d.route) navigate(d.route)
  })

  // 语言热切换钩子：模拟宿主推送 system.language，供测试与外部注入复用。
  useEffect(() => {
    const w = window as unknown as {
      __xccvSetLang?: (lang: string) => void
    }
    w.__xccvSetLang = (lang) => applyRemoteLang(lang === 'en' ? 'en' : 'zh')
    return () => {
      delete w.__xccvSetLang
    }
  }, [])

  const dark = prefs.theme === 'dark'
  // 桌面壳承载（Tauri 壳）：窗口由壳创建，页面路由锁定在本壳域；
  // 浏览器开发态保留自由导航
  const inShell = typeof window !== 'undefined' && isShell()
  // 主窗路由集：主界面（AI 平台分发页）+ 传统平台/流程图/部署平台页内嵌
  // （主界面形态 1:1 对齐 Qt HomeWindow：左侧导航 + 页面栈，
  //  历史上的批次徽章卡片墙已整体移除，不再保留）
  const mainRoutes = ['', 'deploy', 'workbench', 'flow']
  // 平台壳路由锁：training/testing/tools 壳内历史导航退到
  // 非本壳域时原地校正回本壳主域，主界面页在本壳不可达；
  // 浏览器开发态保留自由导航。
  const isMainShell = inShell && mainRoutes.includes(initialRoute ?? '')
  const allowedRoutes = useMemo(
    () => isMainShell ? mainRoutes : inShell ? [initialRoute ?? ''] : [...mainRoutes, 'testing', 'training', 'tools', 'annotate'],
    [isMainShell, inShell, initialRoute])
  const homeRoute = initialRoute ?? ''
  const routeForRender = inShell && !allowedRoutes.includes(route) ? homeRoute : route
  useEffect(() => {
    if (inShell && !allowedRoutes.includes(route)) navigate(homeRoute, true)
  }, [inShell, route, homeRoute, allowedRoutes])

  // 主窗页（主界面壳）：AI 平台分发页 + 三页内嵌；浏览器开发态同构
  const isMainPage = mainRoutes.includes(routeForRender) && !standaloneDeployView

  // 桌面壳内屏蔽浏览器默认右键菜单（返回/刷新/另存等与平台无关）；
  // 输入类元素保留文本编辑菜单
  useEffect(() => {
    installShellErrorReporting()
    if (!isShell()) return
    const handler = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null
      if (target?.closest('input, textarea, [contenteditable="true"]')) return
      e.preventDefault()
    }
    window.addEventListener('contextmenu', handler)
    return () => window.removeEventListener('contextmenu', handler)
  }, [])

  // 等待卡与壳悬浮标题栏共用窗口标题：测试壳带平台前缀；其余路由
  // app.title 本身即产品全名（双语各自成对）
  const shellTitle = routeForRender === 'testing'
    ? `XCcv ${t('domainMeta.testing.title')}`
    : t('app.title')
  const viewParam = new URLSearchParams(window.location.search).get('view') ?? ''
  const projectParam = new URLSearchParams(window.location.search).get('project') ?? ''
  // 独立窗口标题栏文案：按域与视图取（项目窗带项目名，对齐 Qt 版标题）
  const standaloneTitle = (() => {
    if (routeForRender === 'island') return t('titlebar.service')
    if (viewParam === 'service') return t('titlebar.service')
    if (viewParam === 'models') return t('titlebar.models')
    if (viewParam === 'csharp') return t('titlebar.csharp')
    if (viewParam === 'compare') {
      const runs = (new URLSearchParams(window.location.search).get('runs') ?? '').split(',').filter(Boolean)
      return `${t('titlebar.compare', { n: runs.length })}  -  ${t('titlebar.training')}`
    }
    if (viewParam === 'project') return `${projectParam}  -  ${t('titlebar.training')}`
    if (viewParam === 'toolbox') return t('titlebar.toolbox')
    if (viewParam === 'prune') return t('titlebar.prune')
    if (viewParam === 'accel') return t('titlebar.accel')
    return routeForRender === 'annotate'
      ? t('titlebar.annotate')
      : routeForRender === 'tools' ? t('titlebar.tools') : t('titlebar.training')
  })()

  // 桌面壳：单实例二次启动/启动参数转发、窗口间消息、子窗关闭通知
  useEffect(() => {
    let active = true
    let off: (() => void) | null = null
    void installShellEvents((r) => navigate(r)).then((fn) => {
      if (active) off = fn
      else fn()
    }).catch(() => undefined)
    return () => {
      active = false
      off?.()
    }
  }, [])

  // 桌面壳：窗口标题随界面语言与视图同步（壳创建窗口时按偏好给初值）
  useEffect(() => {
    if (!isShell()) return
    const title = isMainPage ? shellTitle : standaloneTitle
    void getCurrentWindow().setTitle(title).catch(() => undefined)
  }, [prefs.lang, standaloneTitle, shellTitle, isMainPage])

  return (
    <ConfigProvider
      locale={prefs.lang === 'en' ? enUS : zhCN}
      theme={antdThemeFor(prefs.theme)}
    >
      <AntdApp>
        <HandshakeSplash route={routeForRender} />
        <ShellChrome title={shellTitle} bare={routeForRender === 'island'} />
        {routeForRender === 'island' ? (
          // 灵动岛：透明置顶小窗，不套应用壳
          <IslandPage />
        ) : (
        <div className={inShell ? 'shell shell-bare' : 'shell'}>
          {!inShell && !isMainPage && (
            <header className="shell-header">
              <Button type="text" className="shell-title" onClick={() => go('')}>
                {t('app.title')}
              </Button>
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
          {isMainPage ? (
            <MainShell
              route={routeForRender}
              go={go}
              browser={!inShell}
              prefs={prefs}
              onLang={(v) => void setLang(v as Lang)}
              onTheme={(th) => setTheme(th)}
            />
          ) : (
            <>
              {inShell && <TitleBar title={standaloneTitle} />}
              <main className="shell-body">
                {standaloneDeployView ? (
                  <DeployPage />
                ) : routeForRender === 'annotate' ? (
                  <AnnotatePage />
                ) : routeForRender === 'tools' ? (
                  <ToolsPage />
                ) : routeForRender === 'testing' ? (
                  <TestingPage onBack={() => go('')} />
                ) : standaloneCompare ? (
                  <CompareView standalone />
                ) : standaloneProject ? (
                  <ProjectStandalone />
                ) : (
                  <TrainingPage />
                )}
              </main>
            </>
          )}
        </div>
        )}
      </AntdApp>
    </ConfigProvider>
  )
}

/** 左侧导航项：key/文案/图标（对齐 Qt _NAV_ITEMS） */
const NAV_ITEMS = [
  { key: '', titleKey: 'home.nav.ai', icon: 'ai' },
  { key: 'workbench', titleKey: 'home.nav.trad', icon: 'trad' },
  { key: 'flow', titleKey: 'home.nav.flow', icon: 'flow' },
  { key: 'deploy', titleKey: 'home.nav.deploy', icon: 'deploy' },
] as const

const PAGE_TITLES: Record<string, string> = {
  '': 'home.pageTitles.ai',
  workbench: 'home.pageTitles.trad',
  flow: 'home.pageTitles.flow',
  deploy: 'home.pageTitles.deploy',
}

type ThemeMode = 'light' | 'dark'

/** 主界面壳：左侧导航 + 顶栏（品牌/页标题/搜索/服务胶囊）+ 页面栈，
 *  1:1 复刻桌面端 app.py HomeWindow 布局。 */
function MainShell({ route, go, browser, prefs, onLang, onTheme }: {
  route: string
  go: (r: string) => void
  browser: boolean
  prefs: { lang: Lang; theme: ThemeMode }
  onLang: (v: string) => void
  onTheme: (v: ThemeMode) => void
}) {
  const { t } = useTranslation('common')
  const { message } = AntdApp.useApp()
  const [query, setQuery] = useState('')
  const [service, setService] = useState<{ status: string; models: number }>(
    { status: 'stopped', models: 0 })
  // 设置/关于受控 Modal（modal.confirm/info 静态 portal 首帧闪现同根因）；
  // forceRender 让 portal 与样式表随页面启动就位，点开即成型
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [aboutOpen, setAboutOpen] = useState(false)
  const [settingsTheme, setSettingsTheme] = useState<ThemeMode>(prefs.theme)
  const [settingsLang, setSettingsLang] = useState<Lang>(prefs.lang)
  const [aboutVersion, setAboutVersion] = useState('')
  // 新手引导：首次启动自动弹出（localStorage 标记；设置里可重置）。
  // 只在桌面壳自动开——浏览器开发态/自动化（无痕上下文无 localStorage）
  // 不弹，避免遮罩拦截页面交互；桌面壳档案持久化 localStorage，
  // 「首启一次」语义不受影响
  const [guideOpen, setGuideOpen] = useState(false)
  useEffect(() => {
    const inShell = isShell()
    if (inShell && route === '' && localStorage.getItem('xcv.guide.done') !== '1') setGuideOpen(true)
  }, [route])

  // 服务状态：初始快照 + 轮询推送跟随（对齐 Qt ServiceHealthPoller→胶囊）
  useEffect(() => {
    deployApi.status().then((d) => setService({
      status: d.status, models: modelCount(d.health),
    })).catch(() => undefined)
  }, [])
  useBridgeEvent('deploy.status_changed', (d) => setService({
    status: d.status, models: modelCount(d.health),
  }))

  const pageTitle = t(PAGE_TITLES[route] ?? 'home.nav.ai')

  const launch = (key: string, name?: string) => {
    void systemApi.launchPlatform(key, name).then((r) => {
      if (!r.opened) void message.error(r.error || t('domain.launchFail'))
    })
  }

  const openSettings = () => {
    // 每次打开以当前偏好为初值；受控值保证重开不残留上次未提交的改动
    setSettingsTheme(prefs.theme)
    setSettingsLang(prefs.lang)
    setSettingsOpen(true)
  }
  const commitSettings = () => {
    if (settingsTheme !== prefs.theme) onTheme(settingsTheme)
    if (settingsLang !== prefs.lang) onLang(settingsLang)
    setSettingsOpen(false)
  }

  const resetGuide = () => {
    // 重置新手引导：清标记，下次进入主界面重新显示
    localStorage.removeItem('xcv.guide.done')
    void message.info(t('home.settings.resetGuideDone'))
  }

  const openDocs = () => {
    // 按界面语言优先打开对应版本，缺失时回退另一语言
    void systemApi.bootstrap().then(async (b) => {
      const names = prefs.lang === 'en'
        ? ['使用手册_EN.md', '使用手册.md']
        : ['使用手册.md', '使用手册_EN.md']
      for (const name of names) {
        const root = b.app_root.replace(/[\\/]+$/, '')
        const p = `${root}/docs/${name}`
        const r = await systemApi.openPath(p)
        if (r.opened) return
      }
      void message.info(t('home.docsMissing'))
    }).catch(() => void message.info(t('home.docsMissing')))
  }

  const openAbout = () => {
    // 立即开壳（portal 常驻），版本号异步填充——不阻塞弹窗首帧
    setAboutOpen(true)
    void systemApi.bootstrap().then((b) => setAboutVersion(b.version)).catch(() => undefined)
  }

  const chip = useMemo(() => {
    const color = service.status === 'running'
      ? 'var(--xc-success)'
      : service.status === 'starting' ? 'var(--xc-warn)' : 'var(--xc-text-3)'
    const text = service.status === 'running'
      ? (service.models > 0
        ? t('home.service.runningModels', { n: service.models })
        : t('home.service.running'))
      : service.status === 'starting' ? t('home.service.starting')
        : t('home.service.stopped')
    return { color, text }
  }, [service, t])

  return (
    <div className="home-shell">
      {/* 顶栏横贯整窗（对齐 Qt HomeWindow：头部=品牌|页标题|弹簧|右侧容器，
          侧栏在其下方开始——此前侧栏通顶、顶栏只占右侧，品牌字样因此"移位"）。
          桌面壳为无边框窗口：顶栏即窗口拖拽区，右端挂窗口按钮 */}
      <header className="home-topbar" data-tauri-drag-region>
        <div className="home-brand" data-tauri-drag-region>
          <img src="icons/app.png" alt="" draggable={false} />
          <div className="home-brand-text">
            <span className="home-brand-big">XCcv</span>
            <span className="home-brand-small">{t('home.brandSub')}</span>
          </div>
        </div>
        <span className="home-page-title" data-tauri-drag-region>{pageTitle}</span>
        <span className="home-topbar-stretch" data-tauri-drag-region />
        {browser && (
          <Space size={12} className="shell-tools">
            <BridgeStatusBar />
            <SegTabs
              ariaLabel={t('lang.label')}
              value={prefs.lang}
              onChange={(v) => onLang(v)}
              options={[
                { label: t('lang.zh'), value: 'zh' },
                { label: t('lang.en'), value: 'en' },
              ]}
            />
            <span className="shell-tool-label">{t('theme.label')}</span>
            <Switch
              aria-label={t('theme.label')}
              checked={prefs.theme === 'dark'}
              checkedChildren={t('theme.dark')}
              unCheckedChildren={t('theme.light')}
              onChange={(checked) => onTheme(checked ? 'dark' : 'light')}
            />
          </Space>
        )}
        {route === '' && (
          <input
            className="home-search"
            placeholder={t('home.searchPlaceholder')}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        )}
        <button
          type="button"
          className="home-service-chip"
          onClick={() => go('deploy')}
          title={t('home.service.goto')}
        >
          <span
            className={service.status === 'starting'
              ? 'home-dot home-dot-breath' : 'home-dot'}
            style={{ background: chip.color }}
          />
          <span>{chip.text}</span>
        </button>
        <TitleButtons />
      </header>
      <div className="home-lower">
        <aside className="home-side">
          <nav className="home-nav" aria-label={t('home.navLabel')}>
            {NAV_ITEMS.map((n) => (
              <button
                key={n.key}
                type="button"
                className={route === n.key ? 'home-nav-btn home-nav-btn-on' : 'home-nav-btn'}
                onClick={() => go(n.key)}
              >
                <NavIcon kind={n.icon} />
                <span style={{ marginLeft: 12 }}>{t(n.titleKey)}</span>
              </button>
            ))}
          </nav>
          <div className="home-nav-foot">
            <button type="button" className="home-nav-btn" onClick={openSettings}>
              <NavIcon kind="settings" />
              <span style={{ marginLeft: 12 }}>{t('home.footer.settings')}</span>
            </button>
            <button type="button" className="home-nav-btn" onClick={openDocs}>
              <NavIcon kind="doc" />
              <span style={{ marginLeft: 12 }}>{t('home.footer.docs')}</span>
            </button>
            <button type="button" className="home-nav-btn" onClick={openAbout}>
              <NavIcon kind="about" />
              <span style={{ marginLeft: 12 }}>{t('home.footer.about')}</span>
            </button>
          </div>
        </aside>
        <main className="home-body">
          {route === 'deploy' ? (
            <DeployPage />
          ) : route === 'workbench' ? (
            <WorkbenchPage />
          ) : route === 'flow' ? (
            <FlowPage />
          ) : (
            <HomePage query={query} onLaunch={launch} />
          )}
        </main>
      </div>
      {/* 设置/关于：受控 Modal + forceRender（静态 portal 首帧闪现根治） */}
      <Modal
        open={settingsOpen}
          title={t('home.settings.title')}
          forceRender
          okText={t('action.ok')}
          cancelText={t('action.cancel')}
          onOk={commitSettings}
          onCancel={() => setSettingsOpen(false)}
        >
          <div className="home-setting-col">
            <div className="home-setting-row">
              <label>{t('theme.label')}</label>
              <Select
                value={settingsTheme}
                style={{ flex: 1 }}
                onChange={(v) => setSettingsTheme(v)}
                options={[
                  { value: 'light', label: t('theme.light') },
                  { value: 'dark', label: t('theme.dark') },
                ]}
              />
            </div>
            <div className="home-setting-row">
              <label>{t('lang.label')}</label>
              <Select
                value={settingsLang}
                style={{ flex: 1 }}
                onChange={(v) => setSettingsLang(v as Lang)}
                options={[
                  { value: 'zh', label: t('lang.zh') },
                  { value: 'en', label: 'English' },
                ]}
              />
            </div>
            <p className="home-setting-note">{t('home.settings.note')}</p>
            <div className="home-setting-row">
              <label>{t('home.settings.resetGuide')}</label>
              <Button onClick={resetGuide}>{t('home.settings.resetGuideBtn')}</Button>
            </div>
          </div>
        </Modal>
        <GuideOverlay open={guideOpen} onClose={() => setGuideOpen(false)} />
        <Modal
          open={aboutOpen}
          title={t('home.about.title')}
          forceRender
          footer={null}
          onCancel={() => setAboutOpen(false)}
        >
          <div className="home-about">
            {`${t('app.brandFull')} v${aboutVersion}\n${t('home.about.line1')}\n${t('home.about.line2')}`}
          </div>
        </Modal>
    </div>
  )
}

/** 健康详情里的模型数（对齐 Qt 胶囊「推理服务 · N 个模型」） */
function modelCount(health: Record<string, unknown> | null): number {
  if (!health) return 0
  const v = health.models
  return typeof v === 'number' ? v : 0
}
