import { showBridgeError } from '../../bridge/errorHints'
import { useState } from 'react'
import { App as AntdApp, Button, Input, Progress, Select } from 'antd'
import { useTranslation } from 'react-i18next'
import { systemApi, toolsApi } from '../../bridge/api'
import { useBridgeEvent, useBridgeReadyEffect } from '../../bridge/react'
import type { ToolsState } from '../../bridge/contracts'

const EMPTY_STATE: ToolsState = { running: false, kind: '', frac: null, text: '', result: '', error: '' }

/** 加速导出窗（对齐 Qt AccelPanel：文件模式 / 目标 / 源权重 / 尺寸 / 精度）。 */
export default function AccelView() {
  const { t } = useTranslation('modeltools')
  const { message } = AntdApp.useApp()
  const [backend, setBackend] = useState<'engine' | 'ovir' | 'onnx'>('engine')
  const [src, setSrc] = useState('')
  // 支持方形（640）或矩形（如 586x1920），与后端 _parse_imgsz 同口径
  const [imgsz, setImgsz] = useState<string>('640')
  const [precision, setPrecision] = useState<'fp16' | 'fp32'>('fp16')
  const [job, setJob] = useState<ToolsState>(EMPTY_STATE)

  useBridgeReadyEffect(() => {
    void toolsApi.state().then((s) => setJob(s.kind === 'export' ? s : EMPTY_STATE)).catch(() => undefined)
  })
  useBridgeEvent('tools.progress', (d) => {
    if (d.kind === 'export') setJob((s) => ({
      ...s, running: true, kind: 'export',
      // TRT 构建阶段 worker 无细粒度 frac：保留上一有效进度，不清零
      frac: d.frac ?? s.frac, text: d.text,
    }))
  })
  useBridgeEvent('tools.done', (d) => {
    if (d.kind === 'export') {
      setJob((s) => ({ ...s, running: false, frac: 1, result: d.result, text: '' }))
      void message.success(t('accel.done', { msg: d.result }))
    }
  })
  useBridgeEvent('tools.failed', (d) => {
    if (d.kind === 'export') setJob((s) => ({ ...s, running: false, result: d.message, error: d.message }))
  })

  const browse = async () => {
    try {
      const r = await systemApi.pickFile('weights')
      if (r.path) setSrc(r.path)
    } catch (e) {
      showBridgeError(e)
    }
  }

  const start = async () => {
    if (!src) { void message.info(t('accel.needSrc')); return }
    try {
      const r = await toolsApi.export({
        backend,
        src,
        dst: '',
        imgsz: imgsz.trim() || '640',
        half: backend === 'engine' && precision === 'fp16',
      })
      void message[r.started ? 'success' : 'error'](
        r.started ? t('accel.started', { msg: r.message ?? '' }) : (r.message ?? ''))
      setJob((s) => ({ ...s, running: r.started, result: '' }))
    } catch (e) {
      showBridgeError(e)
    }
  }

  const cancel = async () => {
    try {
      await toolsApi.cancel('export')
      setJob((s) => ({ ...s, running: false, frac: null, result: t('accel.cancelled'), text: '' }))
    } catch (e) {
      showBridgeError(e)
    }
  }

  const pct = job.frac === null || job.frac === undefined
    ? null : Math.max(0, Math.min(100, Math.round(job.frac <= 1 ? job.frac * 100 : job.frac)))
  // frac=null + text = 引擎层不确定时长阶段（TensorRT 构建 1~10 分钟）：
  // 显示 active 动画进度条，不能显示 0% 误导用户"进度消失/置零"
  const indeterminate = pct === null && !!job.text

  return (
    <section className="tools-view" data-testid="accel-view">
      <header className="tools-view-head">
        <h1>{t('accel.title')}</h1>
        <p>{t('accel.subtitle')}</p>
      </header>

      <fieldset className="tools-group">
        <legend>{t('accel.group')}</legend>
        <p className="tools-hint">{t('accel.fileMode')}</p>
        <div className="tools-form-row">
          <span className="tools-form-label">{t('accel.target')}</span>
          <Select
            value={backend}
            onChange={(v) => setBackend(v)}
            data-testid="accel-target"
            style={{ width: '100%' }}
            options={[
              { value: 'engine', label: t('accel.targetEngine') },
              { value: 'ovir', label: t('accel.targetOvir') },
              { value: 'onnx', label: t('accel.targetOnnx') },
            ]}
          />
        </div>
        <div className="tools-form-row">
          <span className="tools-form-label">{t('accel.src')}</span>
          <Input
            value={src}
            onChange={(e) => setSrc(e.target.value)}
            placeholder="*.pt"
            data-testid="accel-src"
          />
          <Button onClick={() => void browse()} data-testid="accel-browse">{t('common.browseFile')}</Button>
        </div>
        <div className="tools-form-row">
          <span className="tools-form-label">{t('accel.imgsz')}</span>
          <Input value={imgsz} onChange={(e) => setImgsz(e.target.value)} placeholder="640 / 586x1920" data-testid="accel-imgsz" />
        </div>
        <div className="tools-form-row">
          <span className="tools-form-label">{t('accel.precision')}</span>
          <Select
            value={precision}
            onChange={(v) => setPrecision(v)}
            disabled={backend !== 'engine'}
            data-testid="accel-precision"
            style={{ width: '100%' }}
            options={[
              { value: 'fp16', label: t('accel.fp16') },
              { value: 'fp32', label: t('accel.fp32') },
            ]}
          />
        </div>
        <Button type="primary" block loading={job.running} onClick={() => void start()} data-testid="accel-export">
          {backend === 'engine'
            ? t('accel.exportEngine')
            : backend === 'ovir' ? t('accel.exportOvir') : t('accel.exportOnnx')}
        </Button>
      </fieldset>

      <div className="tools-job-area">
        <div className="tools-progress-row">
          <span className="tools-form-label">{t('accel.progress')}</span>
          <Progress
            percent={indeterminate ? 100 : (pct ?? 0)}
            status={indeterminate ? 'active' : 'normal'}
            size="small"
            showInfo={false}
            data-testid="accel-progress"
            style={{ flex: 1 }}
          />
          <span className="tools-percent">
            {indeterminate ? t('accel.building') : `${pct ?? 0}%`}
          </span>
        </div>
        <p className="tools-result" data-testid="accel-result">{job.result || job.text || ''}</p>
        <Button danger block disabled={!job.running} onClick={() => void cancel()} data-testid="accel-kill">
          {t('accel.kill')}
        </Button>
        <div className="tools-hint">
          <p>{t('accel.note1')}</p>
          <p>{t('accel.note2')}</p>
          <p>{t('accel.note3')}</p>
          <p>{t('accel.note4')}</p>
          <p>{t('accel.note5')}</p>
          <p>{t('accel.note6')}</p>
        </div>
      </div>
    </section>
  )
}
