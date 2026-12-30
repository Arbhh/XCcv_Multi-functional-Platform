import { showBridgeError } from '../../bridge/errorHints'
import { useState } from 'react'
import { App as AntdApp, Button, Empty, Form, Input, Modal, Select, Tag } from 'antd'
import { DeleteOutlined, PlusOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import { projectApi, systemApi, trainingApi } from '../../bridge/api'
import { useBridgeEvent, useBridgeReadyEffect } from '../../bridge/react'
import { BridgeStatusBar } from '../../app/BridgeStatusBar'
import type { ModelSpec, ProjectSummary } from '../../bridge/contracts'
import ProjectView from './ProjectView'
import { relativeTime } from './relativeTime'
import { useTrainingStore, useTrainingEvents } from './useTrainingStore'
import { taskLabelText, modelDescText } from '../../bridge/modelLabels'
import './training.css'

const TASKS = ['detection', 'segmentation', 'classification', 'anomaly', 'ocr'] as const

/** 任务→卡片图标（对齐 Qt _TASK_MODEL_ICON：assets 任务图标体系；
 * anomaly/OCR 复用分类图标，与 Qt 口径一致）。 */
const TASK_ICON: Record<string, string> = {
  detection: 'icons/model_detection.png',
  segmentation: 'icons/model_segmentation.png',
  classification: 'icons/model_classification.png',
  anomaly: 'icons/model_classification.png',
  ocr: 'icons/model_classification.png',
}

/** 训练平台列表窗（对齐 Qt TrainingWindow：头部「XCcv 训练平台」+ 新建项目
 * 按钮 + 3 列项目卡片网格——卡片含任务图标/任务徽章/更新·创建时间/模型/
 * 打开箭头/删除；点卡片=宿主另开独立项目窗，列表保持）。 */
export default function TrainingPage() {
  const { t } = useTranslation('training')
  const { message } = AntdApp.useApp()
  const projects = useTrainingStore((s) => s.projects)
  const selected = useTrainingStore((s) => s.selected)
  const loadProjects = useTrainingStore((s) => s.loadProjects)
  const restore = useTrainingStore((s) => s.restore)
  const openProject = useTrainingStore((s) => s.openProject)
  const setMessage = useTrainingStore((s) => s.setMessage)
  const createProject = useTrainingStore((s) => s.createProject)
  const [creating, setCreating] = useState(false)
  const [delTarget, setDelTarget] = useState<ProjectSummary | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [taskModels, setTaskModels] = useState<ModelSpec[]>([])
  const [modelsLoading, setModelsLoading] = useState(false)
  const [form] = Form.useForm<{
    name: string; dataset_dir: string; model_dir?: string
    task: string; model_name?: string
  }>()

  useBridgeReadyEffect(() => {
    setMessage(null)
    void loadProjects()
    void restore()
    // 桥就绪补填模型列表（弹窗可能在握手期打开，首轮 models 调用
    // 全部失败且不重试——就绪时若弹窗已开，按当前任务类型补填一次）
    if (creating) void fillModels(form.getFieldValue('task') || 'detection')
    const preset = new URLSearchParams(window.location.search).get('project')
    if (preset) void openProject(preset)
  })

  useBridgeEvent('training.projects_changed', () => {
    void loadProjects()
  })
  // 训练事件流（顶层订阅：页签切换不丢事件；完成/失败给 toast）
  useTrainingEvents()

  const openProjectCard = async (name: string) => {
    try {
      const r = await trainingApi.openProjectWindow(name)
      if (r.opened) return
    } catch {
      // 钩子不可达：页内兜底
    }
    await openProject(name)
  }

  /** 新建对话框打开：清空上次输入（Qt training_window.py 每次 new
   * CreateProjectDialog 的对话框实例语义）并按默认任务立即填充模型列表
   * （修首次打开模型列表为空）。 */
  const openCreate = () => {
    setCreating(true)
    form.resetFields()
    void fillModels('detection')
  }

  const confirmDelete = (p: ProjectSummary) => {
    // 删除确认走受控 Modal（forceRender：portal 与样式表随启动期就位，
    // 避免 modal.confirm 静态 portal 首帧闪现（同根因）
    setDelTarget(p)
  }

  const doDelete = async () => {
    const p = delTarget
    if (!p) return
    setDeleting(true)
    try {
      await projectApi.delete(p.name)
      await loadProjects()
      void message.success(t('del.done', { name: p.name }))
      setDelTarget(null)
    } catch (e) {
      showBridgeError(e)
    } finally {
      setDeleting(false)
    }
  }

  const fillModels = async (task: string) => {
    setTaskModels([])
    setModelsLoading(true)
    form.setFieldValue('model_name', undefined)
    try {
      const r = await trainingApi.models(task)
      setTaskModels(r.models)
    } catch (e) {
      void message.error(t('msg.loadFail', { msg: (e as Error).message }))
    } finally {
      setModelsLoading(false)
    }
  }

  const browse = async (field: 'dataset_dir' | 'model_dir') => {
    try {
      const r = await systemApi.pickDir()
      if (r.path) form.setFieldValue(field, r.path)
    } catch (e) {
      showBridgeError(e)
    }
  }

  const submitCreate = async () => {
    let v: { name: string; dataset_dir: string; model_dir?: string; task: string; model_name?: string }
    try {
      v = await form.validateFields()
    } catch {
      return
    }
    const name = v.name.trim()
    try {
      await createProject({
        name,
        dataset_dir: v.dataset_dir.trim(),
        task: v.task,
        model_dir: v.model_dir?.trim() || undefined,
        model_name: v.model_name || undefined,
      })
      setCreating(false)
      void message.success(t('msg.createOk', { name }))
      // 对齐 Qt _create_project → _open_project（training_window.py:580-581）：
      // 成功即另开宿主独立项目窗，列表窗保持常驻；浏览器态无宿主钩子时
      // 兜底页内项目详情
      try {
        const r = await trainingApi.openProjectWindow(name)
        if (r.opened) return
      } catch {
        // 浏览器态：页内兜底
      }
      await openProject(name)
    } catch (e) {
      void message.error(t('msg.createFail', { msg: (e as Error).message }))
    }
  }

  return (
    <div className="training-page">
      <div className="training-toolbar">
        <span className="project-title">{t('title')}</span>
        <span className="training-toolbar-spring" />
        <BridgeStatusBar />
        <Button type="primary" icon={<PlusOutlined />} onClick={openCreate}
          data-testid="training-create">
          {t('create')}
        </Button>
      </div>
      <div className="training-body">
        {selected ? (
          <ProjectView />
        ) : (
          <>
            <div className="panel-hint" style={{ marginBottom: 12 }}>{t('listHint')}</div>
            {projects.length === 0 ? (
              <Empty description={t('empty')} />
            ) : (
              <div className="project-grid">
                {projects.map((p) => (
                  <div key={p.name} className="project-card" data-testid="project-card"
                    data-name={p.name}
                    onClick={() => void openProjectCard(p.name)}>
                    <div className="project-card-head">
                      <img className="card-task-icon" src={TASK_ICON[p.task] ?? TASK_ICON.classification}
                        alt="" draggable={false} />
                      <span className="project-card-name">{p.name}</span>
                      <Tag className={`badge badge-${p.task || 'other'}`} bordered={false}>
                        {taskLabelText(p.task || 'detection', p.task_label)}
                      </Tag>
                    </div>
                    <div className="project-card-line">{t('card.updated', { t: relativeTime(p.updated_at, t) })}</div>
                    <div className="project-card-line">{t('card.created', { t: p.created_at || '—' })}</div>
                    <div className="project-card-line">{t('card.model', { m: p.model_name || t('f.modelPh') })}</div>
                    <div className="project-card-foot">
                      <span className="card-open-hint">{t('card.open')} →</span>
                      <Button className="link-danger" size="small" type="text" icon={<DeleteOutlined />}
                        onClick={(e) => { e.stopPropagation(); confirmDelete(p) }}
                        data-testid="project-delete">
                        {t('card.delete')}
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </>
        )}
      </div>

      <Modal
        open={delTarget !== null}
        title={t('del.title')}
        okText={t('del.ok')}
        okButtonProps={{ danger: true, loading: deleting }}
        cancelText={t('del.cancel')}
        onCancel={() => setDelTarget(null)}
        onOk={() => void doDelete()}
        forceRender
      >
        {delTarget ? t('del.confirm', { name: delTarget.name }) : ''}
      </Modal>

      <Modal
        open={creating}
        title={t('createTitle')}
        okText={t('createOk')}
        onCancel={() => setCreating(false)}
        onOk={() => void submitCreate()}
        forceRender
        destroyOnClose
      >
        <Form form={form} layout="vertical" initialValues={{ task: 'detection' }}>
          <Form.Item name="name" label={t('f.name')} rules={[{ required: true }]}
            extra={t('f.nameRule')}>
            <Input placeholder={t('f.namePh')} maxLength={64} />
          </Form.Item>
          <Form.Item name="dataset_dir" label={t('f.dataset')} rules={[{ required: true }]}>
            <Input readOnly addonAfter={
              <Button size="small" type="text" onClick={() => void browse('dataset_dir')}>
                {t('f.browse')}
              </Button>
            } />
          </Form.Item>
          <Form.Item name="model_dir" label={t('f.modelDir')} extra={t('f.modelDirHint')}>
            <Input readOnly addonAfter={
              <Button size="small" type="text" onClick={() => void browse('model_dir')}>
                {t('f.browse')}
              </Button>
            } />
          </Form.Item>
          <Form.Item name="task" label={t('f.task')} rules={[{ required: true }]}>
            <Select options={TASKS.map((v) => ({ value: v, label: t(`task.${v}`) }))}
              onChange={(v) => void fillModels(String(v))} />
          </Form.Item>
          <Form.Item name="model_name" label={t('f.model')}>
            <Select placeholder={t('f.modelPh')} allowClear showSearch
              loading={modelsLoading}
              options={taskModels.map((m) => ({ value: m.name, label: `${m.name}  (${modelDescText(m.name, m.desc)})` }))} />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  )
}

/** 项目窗页面（壳 ProjectWebWindow 承载，?view=project）：直接渲染项目视图，
 * 无列表工具条——对齐 Qt 项目窗（独立窗口只有项目本体，关闭走标题栏）。 */
export function ProjectStandalone() {
  const detail = useTrainingStore((s) => s.detail)
  const message = useTrainingStore((s) => s.message)
  const openProject = useTrainingStore((s) => s.openProject)
  // URLSearchParams.get 已做一次 URI 解码，不再二次 decodeURIComponent
  // （旧缺陷双解码：项目名含 % 或 + 字符时解析错值）
  const projectName = new URLSearchParams(window.location.search).get('project') ?? ''
  useTrainingEvents()

  useBridgeReadyEffect(() => {
    if (projectName) void openProject(projectName)
  })

  if (!detail) {
    return (
      <div className="training-page">
        <div className="training-body">
          <Empty description={message ? message.text : projectName ? '…' : ''} />
        </div>
      </div>
    )
  }
  return <ProjectView standalone />
}
