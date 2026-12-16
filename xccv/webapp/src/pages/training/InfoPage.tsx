import { showBridgeError } from '../../bridge/errorHints'
import { useCallback, useEffect, useState } from 'react'
import { App as AntdApp, Button, Input } from 'antd'
import { HeartOutlined, SyncOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import { systemApi, trainingApi } from '../../bridge/api'
import { useTrainingStore } from './useTrainingStore'
import DatasetCharts from './DatasetCharts'
import AugmentPanel from './AugmentPanel'
import TrainParamsPanel from './TrainParamsPanel'
import DataHealthDialog from './DataHealthDialog'
import { DataGridPanel } from '../grid/DataGridPanel'
import type { DatasetStats } from '../../bridge/contracts'
import { taskLabelText } from '../../bridge/modelLabels'

/** 信息页（对齐 Qt InfoPage：项目信息表单 / 数据集可视化三图 + 数据体检 +
 * 数据网格 / 图像增强策略 / 训练参数双轨；模型对比窗在训练可视化页）。
 * 表单为一行一字段的 qt-row 结构（Qt QFormLayout 同构，杜绝网格错流）。 */
export default function InfoPage() {
  const { t } = useTranslation('training')
  const { message } = AntdApp.useApp()
  const selected = useTrainingStore((s) => s.selected)
  const detail = useTrainingStore((s) => s.detail)
  const params = useTrainingStore((s) => s.params)
  const setParam = useTrainingStore((s) => s.setParam)
  const saveParams = useTrainingStore((s) => s.saveParams)
  const startTraining = useTrainingStore((s) => s.startTraining)
  const [stats, setStats] = useState<DatasetStats | null>(null)
  const [healthOpen, setHealthOpen] = useState(false)

  const loadStats = useCallback(async () => {
    if (!selected) return
    try {
      setStats(await trainingApi.stats(selected))
    } catch (e) {
      void message.warning(t('msg.statsFail', { msg: (e as Error).message }))
      setStats(null)
    }
  }, [selected, message, t])

  useEffect(() => {
    setStats(null)
    void loadStats()
  }, [selected, loadStats])

  const saveInfo = async () => {
    try {
      const n = await saveParams()
      void message.success(t('act.saved', { n }))
      void loadStats()
    } catch (e) {
      void message.error(t('msg.saveFail', { msg: (e as Error).message }))
    }
  }

  const browseDir = async (key: 'dataset_dir' | 'model_dir') => {
    try {
      const r = await systemApi.pickDir(String(params[key] ?? '') || undefined)
      if (r.path) setParam(key, r.path)
    } catch (e) {
      showBridgeError(e)
    }
  }

  const start = async () => {
    if (!String(params.model_name ?? '').trim()) {
      void message.info(t('train.needModel'))
      return
    }
    try {
      await saveParams()
      await startTraining()
    } catch (e) {
      void message.error(t('msg.saveFail', { msg: (e as Error).message }))
    }
  }

  const nImages = stats?.n_images ?? 0
  // 统计横幅按任务分口径：异常检测（OK/NG 目录式，无标注语义）与分类
  // （全图有标签）此前照搬检测文案，出现「已标注 0 张 / OK 负样本 0 张」误导
  const task = detail?.project.task || 'detection'
  const nNg = Math.max(0, nImages - (stats?.n_ok ?? 0))
  const hint = !stats ? ''
    : task === 'anomaly'
      ? t('stats.hintAnomaly', { n: nImages, ok: stats.n_ok, ng: nNg, classes: stats.classes.length })
      : task === 'classification'
        ? t('stats.hintCls', { n: nImages, classes: stats.classes.length })
        : t('stats.hint', { n: nImages, labeled: stats.n_labeled, classes: stats.classes.length, ok: stats.n_ok, ignore: stats.n_ignore })

  return (
    <div className="info-page" data-testid="training-info">
      <fieldset className="qt-group">
        <legend>{t('g.info')}</legend>
        <div className="qt-form">
          <div className="qt-row">
            <div className="qt-field grow">
              <label className="qt-label">{t('f.name')}</label>
              <Input value={detail?.project.name ?? ''} disabled />
            </div>
          </div>
          <div className="qt-row">
            <div className="qt-field grow">
              <label className="qt-label">{t('f.dataset')}</label>
              <Input readOnly value={String(params.dataset_dir ?? '')}
                onChange={(e) => setParam('dataset_dir', e.target.value)} />
              <Button size="small" onClick={() => void browseDir('dataset_dir')}>
                {t('f.browse')}
              </Button>
            </div>
          </div>
          <div className="qt-row">
            <div className="qt-field grow">
              <label className="qt-label">{t('f.modelDir')}</label>
              <Input readOnly value={String(params.model_dir ?? '')}
                onChange={(e) => setParam('model_dir', e.target.value)} />
              <Button size="small" onClick={() => void browseDir('model_dir')}>
                {t('f.browse')}
              </Button>
            </div>
          </div>
          <div className="qt-row">
            <div className="qt-field grow">
              <label className="qt-label">{t('f.task')}</label>
              <span className="readonly-text">
                {taskLabelText(detail?.project.task || 'detection', detail?.project.task_label)}
              </span>
            </div>
          </div>
          <div className="qt-row">
            <div className="qt-field grow">
              <label className="qt-label">{t('f.created')}</label>
              <span className="readonly-text">{String(params.created_at ?? '')}</span>
            </div>
          </div>
        </div>
        <div className="train-actions">
          <Button type="primary" onClick={() => void saveInfo()}>{t('act.saveInfo')}</Button>
        </div>
      </fieldset>

      <fieldset className="qt-group" data-testid="dataset-viz">
        <legend>{t('g.stats')}</legend>
        <div className="stats-head">
          <span className="panel-hint">{hint}</span>
          <span style={{ flex: 1 }} />
          <Button size="small" icon={<HeartOutlined />} data-testid="dataset-health"
            onClick={() => setHealthOpen(true)}>
            {t('stats.health')}
          </Button>
          <Button size="small" icon={<SyncOutlined />} onClick={() => void loadStats()}>
            {t('stats.refresh')}
          </Button>
        </div>
        <DatasetCharts stats={stats} task={task} trainRatio={Number(params.train_ratio ?? 0.8)}
          valRatio={Number(params.val_ratio ?? 0.2)} />
        <DataGridPanel datasetDir={String(params.dataset_dir ?? '')} task={task} />
      </fieldset>

      <AugmentPanel />

      <TrainParamsPanel onStart={() => void start()} />

      <DataHealthDialog open={healthOpen} onClose={() => setHealthOpen(false)}
        project={selected} datasetDir={String(params.dataset_dir ?? '')} task={task} />
    </div>
  )
}
