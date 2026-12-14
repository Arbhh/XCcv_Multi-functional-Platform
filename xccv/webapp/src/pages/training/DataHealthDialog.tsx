import { useEffect, useState } from 'react'
import { App as AntdApp, Button, Modal, Spin } from 'antd'
import { useTranslation } from 'react-i18next'
import { systemApi, trainingApi } from '../../bridge/api'
import type { DatasetHealth } from '../../bridge/contracts'

interface Props {
  open: boolean
  onClose: () => void
  /** 项目名（体检数据源）；datasetDir 用于「去标注平台处理」定位 */
  project: string
  datasetDir: string
  /** 任务类型：分类/无监督异常检测为目录式数据（无标注文件），
   * 「去标注平台处理」入口不适用则隐藏 */
  task?: string
}

/** 数据体检报告（Qt HealthReportDialog report 模式同构：仅提示/警告两档 +
 * 「去标注平台处理」闭环；阈值在 ⚙ 开发者选项调整）。 */
export default function DataHealthDialog({ open, onClose, project, datasetDir, task }: Props) {
  const { t } = useTranslation('training')
  const { message } = AntdApp.useApp()
  const [report, setReport] = useState<DatasetHealth | null>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    if (!open || !project) return
    let alive = true
    setLoading(true)
    setReport(null)
    trainingApi.health(project).then((r) => {
      if (alive) setReport(r)
    }).catch((e) => {
      void message.error(t('health.fail', { msg: (e as Error).message }))
      onClose()
    }).finally(() => { if (alive) setLoading(false) })
    return () => { alive = false }
  }, [open, project])

  const nWarn = report?.issues.filter((i) => i.level === 'warn').length ?? 0
  const nInfo = (report?.issues.length ?? 0) - nWarn

  const gotoAnnotate = async () => {
    try {
      const r = await systemApi.launchAnnotation(datasetDir || undefined)
      if (r.opened) void message.success(t('health.annotated'), 5)
      else void message.warning(r.error || t('health.fail', { msg: 'unsupported' }))
    } catch {
      // 浏览器态无宿主钩子：仅提示不可用
      void message.warning(t('health.annotatedFail'))
    }
  }

  const labelmeTask = task !== 'classification' && task !== 'anomaly'

  return (
    <Modal open={open} onCancel={onClose} forceRender width={640}
      title={t('health.title')}
      footer={[
        ...(labelmeTask ? [
          <Button key="annotate" onClick={() => void gotoAnnotate()}>
            {t('health.toAnnotate')}
          </Button>,
        ] : []),
        <span key="spring" style={{ flex: 1 }} />,
        <Button key="close" type="primary" onClick={onClose}>{t('health.close')}</Button>,
      ]}>
      {loading && (
        <div className="health-loading" data-testid="health-loading">
          <Spin /> <span>{t('health.running')}</span>
        </div>
      )}
      {!loading && report && (
        <div className="health-body" data-testid="health-report">
          <div className="health-chips">
            {nWarn > 0 && <b className="warn">⚠ {t('health.warnN', { n: nWarn })}</b>}
            {nInfo > 0 && <b className="info">· {t('health.infoN', { n: nInfo })}</b>}
            {report.issues.length === 0 && <b className="info">{t('health.clean')}</b>}
          </div>
          <div className="panel-hint">
            {t('health.summary', { n: report.n_images, classes: report.classes.length })}
          </div>
          <div className="health-rows">
            {report.issues.map((i) => (
              <div key={i.code} className={`health-row ${i.level}`} data-code={i.code}>
                <div className="cap">
                  <b className={i.level}>{i.level === 'warn' ? t('health.levelWarn') : t('health.levelInfo')}</b>
                  <span>{i.title}</span>
                </div>
                {i.detail && <div className="detail">{i.detail}</div>}
                {i.suggestion && <div className="suggest">{t('health.suggest')}{i.suggestion}</div>}
              </div>
            ))}
          </div>
        </div>
      )}
    </Modal>
  )
}
