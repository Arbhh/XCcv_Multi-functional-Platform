import { showBridgeError } from '../../bridge/errorHints'
import { useState } from 'react'
import { Alert, App as AntdApp, Button, InputNumber, Progress, Radio, Select } from 'antd'
import { useTranslation } from 'react-i18next'
import { projectApi, toolsApi, trainingApi } from '../../bridge/api'
import { useBridgeEvent, useBridgeReadyEffect } from '../../bridge/react'
import type { ModelSpec, ProjectDetail, ProjectSummary, ToolsState } from '../../bridge/contracts'
import { modelDescText, taskLabelText } from '../../bridge/modelLabels'

const EMPTY_STATE: ToolsState = { running: false, kind: '', frac: null, text: '', result: '', error: '' }

function resizeOf(detail: ProjectDetail | null): { w: number; h: number } {
  const ops = detail?.params?.augment_ops as Record<string, unknown> | undefined
  const resize = ops?.resize as Record<string, unknown> | undefined
  return {
    w: Number(resize?.width ?? 640) || 640,
    h: Number(resize?.height ?? 640) || 640,
  }
}

/** 剪枝窗（对齐 Qt PrunePanel：项目/记录 → 模式 → 架构/比例 → 执行/终止）。 */
export default function PruneView() {
  const { t } = useTranslation('modeltools')
  const { message } = AntdApp.useApp()
  const [projects, setProjects] = useState<ProjectSummary[]>([])
  const [project, setProject] = useState('')
  const [detail, setDetail] = useState<ProjectDetail | null>(null)
  const [runDir, setRunDir] = useState('')
  const [models, setModels] = useState<ModelSpec[]>([])
  const [arch, setArch] = useState('')
  const [mode, setMode] = useState<'pre' | 'post'>('pre')
  const [ratio, setRatio] = useState(30)
  const [job, setJob] = useState<ToolsState>(EMPTY_STATE)

  useBridgeReadyEffect(() => {
    void projectApi.list().then((r) => setProjects(r.projects ?? [])).catch(() => undefined)
    void toolsApi.state().then((s) => setJob(s.kind === 'prune' ? s : EMPTY_STATE)).catch(() => undefined)
  })
  useBridgeEvent('tools.progress', (d) => {
    if (d.kind === 'prune') setJob((s) => ({ ...s, running: true, kind: 'prune', frac: d.frac, text: d.text }))
  })
  useBridgeEvent('tools.done', (d) => {
    if (d.kind === 'prune') {
      setJob((s) => ({ ...s, running: false, frac: 1, result: d.result, text: '' }))
      void message.success(t('prune.done', { msg: d.result }))
    }
  })
  useBridgeEvent('tools.failed', (d) => {
    if (d.kind === 'prune') {
      setJob((s) => ({ ...s, running: false, result: d.message, error: d.message }))
      void message.error(t('prune.failed', { msg: d.message }))
    }
  })

  const chooseProject = async (name: string) => {
    setProject(name)
    setRunDir('')
    setDetail(null)
    setModels([])
    if (!name) return
    try {
      const d = await projectApi.get(name)
      setDetail(d)
      setArch(d.project.model_name || '')
      const r = await trainingApi.models(d.project.task)
      setModels(r.models ?? [])
    } catch (e) {
      showBridgeError(e)
    }
  }

  const start = async () => {
    if (!project) { void message.info(t('prune.needProject')); return }
    if (mode === 'post' && !runDir) { void message.info(t('prune.needRecord')); return }
    try {
      const r = await toolsApi.prune({
        mode,
        ratio: ratio / 100,
        project,
        ...(mode === 'post' ? { run_dir: runDir } : {}),
        model_name: arch,
      })
      void message[r.started ? 'success' : 'error'](
        r.started ? t('prune.started', { msg: r.message ?? '' }) : (r.message ?? ''))
      setJob((s) => ({ ...s, running: r.started, result: '' }))
    } catch (e) {
      showBridgeError(e)
    }
  }

  const cancel = async () => {
    try {
      await toolsApi.cancel('prune')
      setJob((s) => ({ ...s, running: false, result: t('prune.cancelled') }))
    } catch (e) {
      showBridgeError(e)
    }
  }

  const run = detail?.runs?.find((r) => r.run_dir === runDir)
  const manifest = run
    ? `${run.model_name} · ${run.status_text} · ${t('prune.epochs', { done: run.epochs_done, total: run.epochs_planned })} · ${run.start_time}`
    : t('prune.noManifest')
  const size = resizeOf(detail)
  const task = detail?.project.task ?? ''
  // 无监督异常检测与 OCR 不支持通道剪枝（记忆库/RNN 结构无法通道剪枝）
  const unsupportedTask = task === 'anomaly' || task === 'ocr'
  // YOLO 剪枝默认关闭，maskrcnn18 暂不支持——前置给出告警提示（不硬禁用以兼容
  // 环境变量开关及历史回归流程）
  const archWarn = !unsupportedTask && mode === 'pre'
    && (arch.startsWith('yolo') || arch === 'maskrcnn18')
  const pct = job.frac === null || job.frac === undefined
    ? null : Math.max(0, Math.min(100, Math.round(job.frac <= 1 ? job.frac * 100 : job.frac)))

  return (
    <section className="tools-view" data-testid="prune-view">
      <header className="tools-view-head">
        <h1>{t('prune.title')}</h1>
        <p>{t('prune.subtitle')}</p>
      </header>

      <fieldset className="tools-group">
        <legend>{t('prune.groupModel')}</legend>
        <div className="tools-form-row">
          <span className="tools-form-label">{t('prune.project')}</span>
          <Select
            value={project || undefined}
            onChange={(v) => void chooseProject(v)}
            placeholder={t('prune.needProject')}
            data-testid="prune-project"
            style={{ width: '100%' }}
            options={projects.map((p) => ({
              value: p.name,
              label: p.task ? `${p.name}  [${taskLabelText(p.task, p.task_label)}]` : p.name,
            }))}
          />
        </div>
        <div className="tools-form-row">
          <span className="tools-form-label">{t('prune.record')}</span>
          <Select
            value={runDir || undefined}
            onChange={setRunDir}
            disabled={mode === 'pre'}
            placeholder={t('prune.needRecord')}
            data-testid="prune-record"
            style={{ width: '100%' }}
            options={(detail?.runs ?? []).map((r) => ({
              value: r.run_dir,
              label: `${r.start_time}  ${r.status_text}`,
            }))}
          />
        </div>
        <p className="tools-manifest" data-testid="prune-manifest">{t('prune.manifest', { text: manifest })}</p>
      </fieldset>

      {unsupportedTask && (
        <Alert type="warning" showIcon data-testid="prune-unsupported"
          message={t('prune.unsupportedTask')} style={{ marginBottom: 12 }} />
      )}
      {archWarn && (
        <Alert type="info" showIcon data-testid="prune-arch-warn"
          message={t('prune.unsupportedArch')} style={{ marginBottom: 12 }} />
      )}

      <fieldset className="tools-group">
        <legend>{t('prune.groupMode')}</legend>
        <Radio.Group
          value={mode}
          onChange={(e) => setMode(e.target.value as 'pre' | 'post')}
          data-testid="prune-mode"
          className="tools-mode-group"
        >
          <Radio value="pre">{t('prune.modePre')}</Radio>
          <Radio value="post">{t('prune.modePost')}</Radio>
        </Radio.Group>
      </fieldset>

      <fieldset className="tools-group">
        <legend>{mode === 'pre' ? t('prune.modePre') : t('prune.modePost')}</legend>
        <div className="tools-form-row">
          <span className="tools-form-label">{t('prune.arch')}</span>
          <Select
            value={arch || undefined}
            onChange={setArch}
            disabled={mode === 'post' || unsupportedTask}
            showSearch
            data-testid="prune-arch"
            style={{ width: '100%' }}
            options={Array.from(new Set([arch, ...models.map((m) => m.name)]))
              .filter(Boolean)
              .map((name) => ({
                value: name,
                label: `${name}  (${modelDescText(name, models.find((m) => m.name === name)?.desc ?? name)})`,
              }))}
          />
        </div>
        <div className="tools-form-row">
          <span className="tools-form-label">{t('prune.ratio')}</span>
          <InputNumber
            min={5}
            max={90}
            value={ratio}
            onChange={(v) => setRatio(Number(v ?? 30))}
            formatter={(v) => `${v} %`}
            parser={(v) => Number((v ?? '').replace('%', '').trim())}
            data-testid="prune-ratio"
          />
        </div>
        <p className="tools-hint">{t('prune.inputSize', { w: size.w, h: size.h })}</p>
        <Button type="primary" block loading={job.running} disabled={unsupportedTask}
          onClick={() => void start()} data-testid="prune-start">
          {mode === 'pre' ? t('prune.startPre') : t('prune.startPost')}
        </Button>
      </fieldset>

      <div className="tools-job-area">
        <p className="tools-result" data-testid="prune-result">{job.result || job.text || ''}</p>
        {job.running && <Progress percent={pct ?? 0} size="small" data-testid="prune-progress" />}
        <Button danger block disabled={!job.running} onClick={() => void cancel()} data-testid="prune-kill">
          {t('prune.kill')}
        </Button>
        <p className="tools-hint">{mode === 'pre' ? t('prune.notePre') : t('prune.notePost')}</p>
      </div>
    </section>
  )
}
