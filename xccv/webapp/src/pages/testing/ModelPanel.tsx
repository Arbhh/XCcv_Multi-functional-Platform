import { showBridgeError } from '../../bridge/errorHints'
import { App as AntdApp, Button, Select } from 'antd'
import { useTranslation } from 'react-i18next'
import { projectApi, systemApi, testingApi } from '../../bridge/api'
import { useBridgeReadyEffect } from '../../bridge/react'
import type { TestingT } from '../../i18n'
import { useTestingStore } from './useTestingStore'

function formText(model: { form: string; task: string; build_cc: number[] | null }, t: TestingT): string {
  if (model.form === 'trt') return t('model.formTrt', { cc: model.build_cc?.join('') ?? '?' })
  if (model.form === 'ov') return t('model.formOv')
  if (model.form === 'onnx') return t('model.formOnnx')
  // 无监督异常检测与 OCR 不支持加速导出——不展示「去导出 TensorRT」误导文案
  if (model.task === 'anomaly' || model.task === 'ocr') return t('model.formPtNoAccel')
  return t('model.formPt')
}

/** 左列上：模型来源（项目最新权重 / 权重文件）与已加载模型信息 */
export default function ModelPanel() {
  const { t } = useTranslation('testing')
  const { message } = AntdApp.useApp()
  const projects = useTestingStore((s) => s.projects)
  const project = useTestingStore((s) => s.project)
  const detail = useTestingStore((s) => s.projectDetail)
  const model = useTestingStore((s) => s.model)
  const loading = useTestingStore((s) => s.loadingModel)

  // 桥就绪后初始化（握手期挂载时自动等到 ready 再拉，避免首轮调用全失败）
  useBridgeReadyEffect(() => {
    void (async () => {
      try {
        await useTestingStore.getState().loadProjects()
        const st = useTestingStore.getState()
        if (!st.project && st.projects[0]) void st.selectProject(st.projects[0].name)
        // 宿主内已有加载好的模型（切页/重开页面）：直接接续；
        // 请求在途期间用户已开始加载别的权重则不覆盖
        const { info } = await testingApi.modelInfo()
        const now = useTestingStore.getState()
        if (info && !now.model && !now.loadingModel) useTestingStore.setState({ model: info })
      } catch {
        // 个别调用失败：保持未加载，不阻塞其余初始化
      }
    })()
  })

  const guardBusy = (): boolean => {
    if (loading) {
      void message.info(t('model.loadingNow'))
      return true
    }
    return false
  }

  const loadLatest = async () => {
    if (guardBusy()) return
    if (!project) {
      void message.info(t('model.pickProject'))
      return
    }
    const d = detail ?? await projectApi.get(project).catch(() => null)
    const run = d?.runs.find((r) => r.has_best)
    if (!run) {
      void message.warning(t('model.noWeights', { name: project }))
      return
    }
    await useTestingStore.getState().loadModel(`${run.run_dir.replace(/[\\/]+$/, '')}/best.pt`).catch(() => undefined)
  }

  const pick = async () => {
    if (guardBusy()) return
    try {
      const r = await systemApi.pickFile('weights')
      if (!r.path) return
      if (/\.json$/i.test(r.path)) {
        void message.info(t('model.jsonFlowHint'))
        return
      }
      await useTestingStore.getState().loadModel(r.path).catch(() => undefined)
    } catch (err) {
      showBridgeError(err)
    }
  }

  const current = projects.find((p) => p.name === project)
  const taskLabel = current ? t(`task.${current.task}`) : ''
  const modelTask = model ? t(`task.${model.task}`) : ''

  return (
    <div className="panel">
      <div className="panel-title">{t('model.title')}</div>
      <Select
        aria-label={t('model.project')}
        className="full"
        placeholder={projects.length ? t('model.project') : t('model.noProject')}
        value={project || undefined}
        options={projects.map((p) => ({ value: p.name, label: p.name }))}
        onChange={(v) => void useTestingStore.getState().selectProject(v)}
        popupMatchSelectWidth={false}
      />
      <div className="panel-hint">
        {current ? t('model.hint', { task: taskLabel, dir: current.model_dir }) : ''}
      </div>
      {/* 桌面端两颗均为默认按钮；间距用相邻兄弟 margin（壳内核不支持 flex gap） */}
      <div className="btn-row">
        <Button loading={!!loading} onClick={() => void loadLatest()}>
          {t('model.loadLatest')}
        </Button>
        <Button loading={!!loading} onClick={() => void pick()}>
          {t('model.pick')}
        </Button>
      </div>
      {loading && <div className="panel-hint">{t('model.loading', { name: loading })}</div>}
      {model && !loading && (
        <div className="model-info" data-testid="model-info">
          <div className="model-info-name" title={model.path}>{t('model.weight', { name: model.name })}</div>
          <div>
            {t('model.task', { task: modelTask })}
            {model.model_name ? ` (${model.model_name})` : ''}
          </div>
          {model.task !== 'anomaly' && model.task !== 'ocr' && (
            <div>{t('model.classes', { n: model.classes.length })}</div>
          )}
          <div>{t('model.device', { device: model.device })}</div>
          <div className="panel-hint" title={formText(model, t)}>{t('model.form', { form: formText(model, t) })}</div>
        </div>
      )}
      {!model && !loading && <div className="panel-hint">{t('model.none')}</div>}
    </div>
  )
}
