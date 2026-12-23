import { useEffect, useState } from 'react'
import { Button, Tag } from 'antd'
import { ArrowLeftOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import { useBridgeEvent } from '../../bridge/react'
import { BridgeStatusBar } from '../../app/BridgeStatusBar'
import SegTabs from '../../app/SegTabs'
import StandardPage from './StandardPage'
import ReviewPage from './ReviewPage'
import { useTestingStore } from './useTestingStore'
import { taskLabelText } from '../../bridge/modelLabels'
import { isShell } from '../../shell/tauri'
import './testing.css'

type TabKey = 'standard' | 'review'
const TAB_STORAGE = 'xccv.webapp.testing.tab'

function readTab(): TabKey {
  try {
    return window.sessionStorage.getItem(TAB_STORAGE) === 'review' ? 'review' : 'standard'
  } catch {
    return 'standard'
  }
}

/**
 * 测试平台：标准页（推理验证）+ 项目复盘页。
 *
 * 布局对齐桌面端：模型摘要在顶部工具条右侧；「标准 / 项目复盘」页签在
 * 底部状态栏（左侧平台徽章旁，与 Qt 版 statusbar 页签同位）；浏览器开发态
 * 保留返回入口。
 */
export default function TestingPage({ onBack }: { onBack: () => void }) {
  const { t } = useTranslation('testing')
  const { t: tc } = useTranslation('common')
  const model = useTestingStore((s) => s.model)
  const [tab, setTab] = useState<TabKey>(readTab)
  const inShell = typeof window !== 'undefined' && isShell()

  // 推理结果与批量进度都经桥推送；切到复盘页期间标准页的事件也不丢
  useBridgeEvent('testing.result', (d) => useTestingStore.getState().acceptResult(d.path, d.data, d.error))
  useBridgeEvent('testing.batch_progress', (d) =>
    useTestingStore.getState().acceptBatchProgress(d.done, d.total, d.name))
  useBridgeEvent('testing.batch_done', (d) => useTestingStore.getState().acceptBatchDone(d))
  useBridgeEvent('testing.batch_failed', (d) => useTestingStore.getState().acceptBatchFailed(d.message))

  useEffect(() => {
    try {
      window.sessionStorage.setItem(TAB_STORAGE, tab)
    } catch {
      // 存储不可用：仅本次会话记忆
    }
  }, [tab])

  const changeTab = (key: unknown) => {
    if (key === 'standard' || key === 'review') setTab(key)
  }

  return (
    <div className="testing-page">
      <div className="testing-toolbar">
        {!inShell && (
          <Button icon={<ArrowLeftOutlined />} onClick={onBack}>
            {t('common:action.back', { ns: 'common' })}
          </Button>
        )}
        {model && (
          <Tag className="testing-model-tag badge" title={model.path}>
            {t('tab.modelSummary', { name: model.name, task: taskLabelText(model.task, model.task_label), n: model.classes.length })}
          </Tag>
        )}
        <span className="testing-toolbar-spring" />
        {/* 仅壳内渲染桥状态点（评审改进⑨）：浏览器开发态顶栏已有状态条，
            避免双绿点。双击/右键功能失效时先看这里是否为绿色 ready——
            非 ready 的调用会被拒绝并自愈重连 */}
        {inShell && <BridgeStatusBar />}
      </div>
      <div className="testing-body">
        {tab === 'standard' ? <StandardPage /> : <ReviewPage />}
      </div>
      <div className="testing-footbar">
        <span className="testing-badge">{tc('domainMeta.testing.title')}</span>
        <SegTabs
          ariaLabel={tc('domainMeta.testing.title')}
          value={tab}
          onChange={changeTab}
          options={[
            { label: t('tab.standard'), value: 'standard' },
            { label: t('tab.review'), value: 'review' },
          ]}
        />
      </div>
    </div>
  )
}
