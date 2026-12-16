import { showBridgeError } from '../../bridge/errorHints'
import { useState } from 'react'
import { Alert, Button, Input, Modal, Progress, Select, Slider, Space, Switch } from 'antd'
import { useTranslation } from 'react-i18next'
import { systemApi } from '../../bridge/api'
import type { BatchDoneEvent } from '../../bridge/contracts'
import { effectiveConfOf, useTestingStore } from './useTestingStore'

interface Props {
  open: boolean
  onClose: () => void
  defaultFolder: string
}

type JsonFormat = 'xcv' | 'labelme' | 'coco'

/** 批量运行设置 → 进度 → 结果摘要 */
export default function BatchDialog({ open, onClose, defaultFolder }: Props) {
  const { t } = useTranslation('testing')
  const batch = useTestingStore((s) => s.batch)
  const lastBatch = useTestingStore((s) => s.lastBatch)
  const model = useTestingStore((s) => s.model)
  const [folder, setFolder] = useState('')
  const [outDir, setOutDir] = useState('')
  const [saveJson, setSaveJson] = useState(true)
  const [jsonFormat, setJsonFormat] = useState<JsonFormat>('xcv')
  const [saveImages, setSaveImages] = useState(false)
  const [jpgQuality, setJpgQuality] = useState(95)
  const [submitted, setSubmitted] = useState(false)

  const folderValue = folder || defaultFolder
  const running = batch.running
  const finished = submitted && !running && !!lastBatch

  const start = async () => {
    const st = useTestingStore.getState()
    if (!st.model) return
    if (!folderValue) return
    try {
      await st.startBatch({
        folder: folderValue,
        conf: effectiveConfOf(st),
        iou: st.iou,
        tiled: st.tiled,
        outDir: outDir.trim() || undefined,
        saveJson,
        jsonFormat,
        saveImages,
        jpgQuality,
      })
      setSubmitted(true)
    } catch (err) {
      showBridgeError(err)
    }
  }

  const close = () => {
    if (running) void useTestingStore.getState().cancelBatch()
    setSubmitted(false)
    onClose()
  }

  const pickFolder = async () => {
    try {
      const r = await systemApi.pickDir(folderValue || undefined)
      if (r.path) setFolder(r.path)
    } catch (err) {
      showBridgeError(err)
    }
  }

  const pickOutDir = async () => {
    try {
      const r = await systemApi.pickDir(outDir || folderValue || undefined)
      if (r.path) setOutDir(r.path)
    } catch (err) {
      showBridgeError(err)
    }
  }

  return (
    <Modal
      open={open}
      /* forceRender：portal 与样式表随页面启动就位（83 打开期样式未就绪会闪现一帧）；
         与 destroyOnClose 组合时内容关闭后仍常驻隐藏（表单值保留，重开即上次设置） */
      forceRender
      title={t('batch.title')}
      onCancel={close}
      destroyOnClose
      width={560}
      footer={
        finished || lastBatch?.cancelled
          ? <Button onClick={close}>{t('common:action.close', { ns: 'common' })}</Button>
          : (
            // 壳内核 Chromium 83 不支持 flex gap——按钮间距用相邻兄弟 margin
            <div className="btn-row modal-foot-row">
              <Button onClick={close}>{running ? t('batch.cancel') : t('common:action.cancel', { ns: 'common' })}</Button>
              {!running && (
                <Button type="primary" disabled={!model || !folderValue} onClick={() => void start()}>
                  {t('batch.start')}
                </Button>
              )}
            </div>
          )
      }
    >
      {!submitted || running ? (
        <div className="form-grid">
          <label>{t('batch.folder')}</label>
          <Space.Compact className="full">
            <Input value={folderValue} onChange={(e) => setFolder(e.target.value)} />
            <Button onClick={() => void pickFolder()}>{t('review.browse')}</Button>
          </Space.Compact>
          <label>{t('batch.outDir')}</label>
          <Space.Compact className="full">
            <Input
              value={outDir}
              placeholder={t('batch.outDirHint')}
              onChange={(e) => setOutDir(e.target.value)}
              allowClear
            />
            <Button onClick={() => void pickOutDir()}>{t('review.browse')}</Button>
          </Space.Compact>
          <label>{t('batch.saveJson')}</label>
          <div>
            <Switch checked={saveJson} onChange={setSaveJson} />
            {saveJson && (
              <Select
                className="inline-select"
                value={jsonFormat}
                onChange={setJsonFormat}
                popupMatchSelectWidth={false}
                options={[
                  { value: 'xcv', label: t('batch.formatXcv') },
                  { value: 'labelme', label: t('batch.formatLabelme') },
                  { value: 'coco', label: t('batch.formatCoco') },
                ]}
              />
            )}
          </div>
          <label>{t('batch.saveImages')}</label>
          <div>
            <Switch checked={saveImages} onChange={setSaveImages} />
            {saveImages && (
              <span className="quality-slider">
                <span className="panel-hint">{t('batch.jpgQuality')}</span>
                <Slider className="quality-slider" min={60} max={100} value={jpgQuality} onChange={setJpgQuality} style={{ width: 140 }} />
              </span>
            )}
          </div>
          {running && (
            <>
              <label>{t('batch.title')}</label>
              <div>
                <Progress
                  percent={batch.total ? Math.round((batch.done / batch.total) * 100) : 0}
                  size="small"
                  status="active"
                />
                <span className="panel-hint" data-testid="batch-progress">
                  {t('batch.running', { done: batch.done, total: batch.total })} {batch.name}
                </span>
              </div>
            </>
          )}
        </div>
      ) : lastBatch ? (
        <BatchResult event={lastBatch} saveJson={saveJson} saveImages={saveImages} />
      ) : null}
    </Modal>
  )
}

function BatchResult({ event, saveJson, saveImages }: { event: BatchDoneEvent; saveJson: boolean; saveImages: boolean }) {
  const { t } = useTranslation('testing')
  const lines: string[] = []
  if (event.cancelled || event.stopped) {
    lines.push(t('batch.stopped'))
  }
  const s = event.summary
  if (s) {
    lines.push(t('batch.doneLine', { images: s.images, detections: s.detections }))
    const tops = Object.entries(s.per_class ?? {}).sort((a, b) => b[1].count - a[1].count).slice(0, 5)
    if (tops.length) {
      lines.push(t('batch.perClass') + tops.map(([k, v]) => t('batch.perClassItem', {
        name: k, count: v.count, scoreLabel: t('batch.avgScore'), score: v.avg_score.toFixed(2),
      })).join(t('batch.listSep')))
    }
    if (s.latency_ms) {
      lines.push(t('batch.latency', { min: s.latency_ms.min_ms.toFixed(0), p50: s.latency_ms.p50_ms.toFixed(0), avg: s.latency_ms.avg_ms.toFixed(0), max: s.latency_ms.max_ms.toFixed(0) }))
    }
    if (s.slow_outliers?.count) {
      lines.push(t('batch.slowOutliers', { count: s.slow_outliers.count, median: s.slow_outliers.median_ms.toFixed(0) }))
    }
    if (s.vram_mb) {
      lines.push(t('batch.vram', { used: s.vram_mb.used, total: s.vram_mb.total }))
    }
  }
  if (saveJson && event.out_dir) lines.push(t('batch.jsonOut') + `${event.out_dir.replace(/[\\/]+$/, '')}/检出结果`)
  if (saveImages && event.out_dir) lines.push(t('batch.imagesOut') + `${event.out_dir.replace(/[\\/]+$/, '')}/可视化`)
  if (!s && !event.cancelled && !event.stopped) lines.push(t('batch.noResults'))
  return (
    <Alert
      type={event.cancelled ? 'warning' : 'success'}
      showIcon
      message={<span data-testid="batch-result-title">{event.cancelled || event.stopped ? t('batch.stopped') : t('batch.doneTitle')}</span>}
      description={<pre className="result-stats" data-testid="batch-result">{lines.join('\n')}</pre>}
    />
  )
}
