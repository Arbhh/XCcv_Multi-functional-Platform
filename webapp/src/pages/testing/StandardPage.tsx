import { useEffect } from 'react'
import { Alert, App as AntdApp } from 'antd'
import { useTranslation } from 'react-i18next'
import { systemApi } from '../../bridge/api'
import ModelPanel from './ModelPanel'
import InputPanel from './InputPanel'
import ParamsPanel from './ParamsPanel'
import FilterPanel from './FilterPanel'
import ResultPanel from './ResultPanel'
import CanvasView, { canvasCommand, CANVAS_EVENT } from './CanvasView'
import { useTestingStore } from './useTestingStore'

const DEBOUNCE_MS = 250

/**
 * 标准页（重排口径）：左列 340（模型 + 加宽图片树）/
 * 中间深底画布 / 右列 320（预测参数、目标筛选在上，识别结果在下——
 * 用户追加的参数区域移右上阵型；参考 Qt 截图为回退前的旧布局）。
 */
export default function StandardPage() {
  const { t } = useTranslation('testing')
  const { message } = AntdApp.useApp()
  const modelPath = useTestingStore((s) => s.model?.path ?? null)
  const current = useTestingStore((s) => s.current)
  const conf = useTestingStore((s) => s.conf)
  const iou = useTestingStore((s) => s.iou)
  const score = useTestingStore((s) => s.score)
  const tiled = useTestingStore((s) => s.tiled)
  const notice = useTestingStore((s) => s.notice)

  // 阈值/当前图变化后防抖自动重推理（显示开关与筛选只重绘不重推理）
  useEffect(() => {
    if (!modelPath || !current) return
    const timer = window.setTimeout(() => useTestingStore.getState().requestPredict(), DEBOUNCE_MS)
    return () => window.clearTimeout(timer)
  }, [modelPath, current, conf, iou, score, tiled])

  // 快捷键：A/D 切图、F 适应窗口、Ctrl+1 原始尺寸、Ctrl+O 打开图片、Ctrl+Shift+O 打开文件夹
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      if (target?.closest('input, textarea, select, [contenteditable="true"]')) return
      const st = useTestingStore.getState()
      if (e.ctrlKey || e.metaKey) {
        if (e.shiftKey && e.key.toLowerCase() === 'o') {
          e.preventDefault()
          void systemApi.pickDir(st.root || undefined).then(async (r) => {
            if (!r.path) return
            const n = await st.openFolder(r.path)
            if (!n) void message.info(t('input.noImages'))
          }).catch(() => undefined)
        } else if (e.key.toLowerCase() === 'o') {
          e.preventDefault()
          void systemApi.pickFile('image').then((r) => {
            if (r.path) st.openImages([r.path])
          }).catch(() => undefined)
        } else if (e.key === '1') {
          e.preventDefault()
          window.dispatchEvent(new CustomEvent(CANVAS_EVENT, { detail: canvasCommand.ONE_TO_ONE }))
        }
        return
      }
      if (e.key.toLowerCase() === 'a' || e.key.toLowerCase() === 'd') {
        e.preventDefault()
        const idx = st.current ? st.files.findIndex((f) => f.path === st.current) : 0
        const next = Math.max(0, Math.min(idx + (e.key.toLowerCase() === 'd' ? 1 : -1), st.files.length - 1))
        const target_ = st.files[next]
        if (target_ && target_.path !== st.current) st.setCurrent(target_.path)
      } else if (e.key.toLowerCase() === 'f') {
        e.preventDefault()
        window.dispatchEvent(new CustomEvent(CANVAS_EVENT, { detail: canvasCommand.FIT }))
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [t, message])

  return (
    <div className="testing-standard">
      <aside className="col-left">
        <ModelPanel />
        <InputPanel />
      </aside>
      <section className="col-center">
        {notice && (
          <Alert
            className="testing-notice"
            type={notice.kind === 'warn' ? 'warning' : notice.kind === 'error' ? 'error' : 'info'}
            showIcon
            closable
            onClose={() => useTestingStore.setState({ notice: null })}
            message={'key' in notice ? t(notice.key, notice.args) : notice.text}
          />
        )}
        <CanvasView />
      </section>
      <aside className="col-right">
        <ParamsPanel />
        <FilterPanel />
        <ResultPanel />
      </aside>
    </div>
  )
}
