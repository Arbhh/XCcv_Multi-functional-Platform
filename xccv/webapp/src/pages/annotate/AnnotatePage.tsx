/**
 * 标注平台页：左可收缩数据集树 / 中画布 + 胶囊工具条 + 状态栏 / 右卡片控制台。
 * 页级装配：dataset 参数与 annot.open_dir 热切换、annot.saved 回执刷新文件树勾选、
 * 未保存导航守卫 Modal（保存/不保存/取消，对齐原版 mayContinue）、标签对话框宿主、
 * 全量快捷键（useKeyboard）。键盘体系集中在 hooks/useKeyboard。
 */
import { useEffect } from 'react'
import { useTranslation } from 'react-i18next'
import { Button, Modal } from 'antd'
import { setAnnotateLayout, syncAnnotPrefsWithBridge, useAnnotateLayout, useAnnotPrefs } from '../../app/preferences'
import { useBridgeEvent, useBridgeReadyEffect } from '../../bridge/react'
import { useShellBodyHeight } from '../workbench/shellHeight'
import { useAnnotateStore } from './store'
import { aiAssist } from './ai/aiAssist'
import ReviewModal from './ai/ReviewModal'
import BatchModal from './batch/BatchModal'
import { useKeyboard } from './hooks/useKeyboard'
import DatasetTree from './layout/DatasetTree'
import CapsuleToolbar from './layout/CapsuleToolbar'
import ConsolePanel from './layout/ConsolePanel'
import StatusBar from './layout/StatusBar'
import CanvasStage from './canvas/CanvasStage'
import LabelPicker from './dialog/LabelPicker'
import SettingsModal from './settings/SettingsModal'
import './annotate.css'

export default function AnnotatePage() {
  const { t } = useTranslation('annotate')
  const pageRef = useShellBodyHeight()
  const layout = useAnnotateLayout()
  const loadList = useAnnotateStore((s) => s.loadList)
  const guard = useAnnotateStore((s) => s.guard)
  const guardAccept = useAnnotateStore((s) => s.guardAccept)
  const guardDiscard = useAnnotateStore((s) => s.guardDiscard)
  const guardCancel = useAnnotateStore((s) => s.guardCancel)
  const tool = useAnnotateStore((s) => s.tool)
  const currentPath = useAnnotateStore((s) => s.currentPath)
  const aiUi = useAnnotateStore((s) => s.aiUi)
  const aiBanner = useAnnotateStore((s) => s.aiBanner)
  const notice = useAnnotateStore((s) => s.notice)
  const batch = useAnnotateStore((s) => s.batch)
  const aiPrefs = useAnnotPrefs().ai

  // 独立平台窗承接数据集参数（数据体检「去标注平台处理」/ 单实例转发）
  useBridgeReadyEffect(() => {
    const dataset = new URLSearchParams(window.location.search).get('dataset')
    if (dataset && useAnnotateStore.getState().root !== dataset) {
      void loadList(dataset)
    }
    void syncAnnotPrefsWithBridge()
    void aiAssist.loadModels()
  })
  useBridgeEvent('annot.open_dir', (d) => {
    if (d.root) void loadList(d.root)
  })
  // 保存回执（含其它窗口保存）：刷新文件树勾选
  useBridgeEvent('annot.saved', (d) => {
    if (typeof d.path === 'string') {
      useAnnotateStore.getState().applySavedEvent(d.path, d.labeled !== false)
    }
  })
  useBridgeEvent('sam.ready', (d) => {
    if (typeof d.backend === 'string') useAnnotateStore.setState({ samBackend: d.backend })
  })
  useBridgeEvent('sam.backend_changed', (d) => {
    if (typeof d.backend === 'string') useAnnotateStore.setState({ samBackend: d.backend })
  })
  // SAM 权重缺失自动下载的进度（阶段消息与百分比进度均更横幅；编码/下载中才接收）
  useBridgeEvent('sam.progress', (d) => {
    const st = useAnnotateStore.getState()
    if (!st.aiBanner?.wait) return
    const pct = typeof d.frac === 'number'
      ? ` ${Math.round(Math.max(0, Math.min(1, d.frac)) * 100)}%`
      : ''
    st.setAiBanner({
      key: 'ai.banner.downloading',
      args: { model: d.model || '—', pct },
      wait: true,
    })
  })
  // 批量预标注进度/结束（后台线程经桥推送；弹窗关闭后由横幅接管）
  useBridgeEvent('anno.progress', (d) => {
    useAnnotateStore.getState().applyBatchProgress(d.job_id, d.done, d.total, d.name)
  })
  useBridgeEvent('anno.done', (d) => {
    void useAnnotateStore.getState().applyBatchDone(d.result)
  })
  useBridgeEvent('anno.failed', (d) => {
    useAnnotateStore.getState().applyBatchFailed(d.message)
  })
  useBridgeEvent('anno.cancelled', () => {
    useAnnotateStore.getState().applyBatchCancelled()
  })

  useEffect(() => {
    aiAssist.onImageChanged(currentPath ?? '')
  }, [currentPath])
  useEffect(() => {
    if (tool === 'ai' && currentPath) void aiAssist.ensureEncoded()
  }, [tool, currentPath, aiPrefs.model])

  useKeyboard()

  return (
    <div className="annot-page" ref={pageRef} data-testid="annot-page">
      <div className="annot-body">
        {layout.treeCollapsed ? (
          <div className="annot-tree-rail">
            <button
              type="button"
              className="annot-tree-restore"
              title={t('tree.expand')}
              aria-label={t('tree.expand')}
              data-testid="annot-tree-restore"
              onClick={() => setAnnotateLayout({ treeCollapsed: false })}
            >
              ▸
            </button>
            <button
              type="button"
              className="annot-tree-restore"
              title={t('settings.open')}
              aria-label={t('settings.open')}
              data-testid="annot-tree-settings"
              onClick={() => useAnnotateStore.getState().setSettingsOpen(true)}
            >
              ⚙
            </button>
          </div>
        ) : (
          <DatasetTree />
        )}
        <section className="annot-stage" data-testid="annot-stage">
          <CapsuleToolbar />
          <CanvasStage />
          <StatusBar />
        </section>
        <ConsolePanel />
      </div>
      <LabelPicker />
      {tool === 'ai' && (aiUi.anchorCount > 0 || aiUi.hasPreview || aiUi.pending || aiUi.labelPending) && (
        <div className="annot-ai-bar" data-testid="annot-ai-bar">
          <span className="annot-ai-hint">{t('ai.hint')}</span>
          <span className="annot-ai-count" data-testid="annot-ai-count">
            {t('ai.anchors', { n: aiUi.anchorCount })}
          </span>
          <button
            type="button"
            className="annot-ai-btn primary"
            data-testid="annot-ai-confirm"
            disabled={aiUi.labelPending}
            onClick={() => aiAssist.finalize(true)}
          >
            {t('ai.confirm')}
          </button>
          <button
            type="button"
            className="annot-ai-btn"
            data-testid="annot-ai-cancel"
            onClick={() => aiAssist.cancel()}
          >
            {t('ai.cancel')}
          </button>
        </div>
      )}
      {aiBanner && (
        <div
          className={`annot-ai-banner${aiBanner.wait ? '' : ' error'}`}
          role="status"
          data-testid="annot-ai-banner"
        >
          {aiBanner.raw ?? t(aiBanner.key ?? '', aiBanner.args as Record<string, unknown>)}
        </div>
      )}
      {batch && (
        <div className="annot-batch-bar" data-testid="annot-batch-bar">
          <div
            className="annot-batch-fill"
            data-testid="annot-batch-fill"
            style={{
              width: `${batch.total > 0
                ? Math.min(100, Math.round((batch.done / batch.total) * 100))
                : 4}%`,
            }}
          />
          <span className="annot-batch-text" data-testid="annot-batch-text">
            {t('batch.running', { done: batch.done, total: batch.total, name: batch.name })}
          </span>
          <button
            type="button"
            className="annot-ai-btn"
            data-testid="annot-batch-cancel"
            onClick={() => void useAnnotateStore.getState().cancelBatch()}
          >
            {t('batch.cancel')}
          </button>
        </div>
      )}
      {notice && (
        <div
          className={`annot-notice${notice.tone === 'error' ? ' error' : ''}`}
          role="status"
          data-testid="annot-notice"
        >
          {notice.text}
        </div>
      )}
      <SettingsModal />
      <BatchModal />
      <ReviewModal />
      <Modal
        title={t('guard.title')}
        open={!!guard}
        forceRender
        onCancel={() => guardCancel()}
        width={420}
        footer={[
          <Button key="cancel" data-testid="annot-guard-cancel" onClick={() => guardCancel()}>
            {t('guard.cancel')}
          </Button>,
          <Button key="discard" data-testid="annot-guard-discard" onClick={() => void guardDiscard()}>
            {t('guard.discard')}
          </Button>,
          <Button key="save" type="primary" data-testid="annot-guard-save" onClick={() => void guardAccept()}>
            {t('guard.save')}
          </Button>,
        ]}
      >
        <div className="annot-hint" data-testid="annot-guard-text">{t('guard.text')}</div>
      </Modal>
    </div>
  )
}
