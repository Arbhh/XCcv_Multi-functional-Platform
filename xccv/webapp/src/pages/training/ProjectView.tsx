import { useEffect, useState } from 'react'
import { Button, Tag } from 'antd'
import { ArrowLeftOutlined, SettingOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import SegTabs from '../../app/SegTabs'
import { BridgeStatusBar } from '../../app/BridgeStatusBar'
import InfoPage from './InfoPage'
import TrainView from './TrainView'
import DevOptionsModal from './DevOptionsModal'
import { useTrainingStore } from './useTrainingStore'
import { taskLabelText } from '../../bridge/modelLabels'

type Page = 'info' | 'train'

/**
 * 项目窗（对齐 Qt ProjectWindow 顶栏：项目名 + 任务徽章（按任务色分类）+
 * 「项目信息/训练可视化」页签 + ⚙ 开发者选项）。信息页承载全部参数编辑
 * （项目信息/数据集可视化/增强策略/训练参数），训练可视化页承载记录/进度/
 * 曲线/混淆矩阵/参数回显。壳项目窗（standalone）无返回按钮，关闭走标题栏。
 * 开始训练后自动跳转训练可视化页（对齐 Qt _begin_training 的 _switch_detail(1)）。
 */
export default function ProjectView({ standalone = false }: { standalone?: boolean }) {
  const { t } = useTranslation('training')
  const detail = useTrainingStore((s) => s.detail)
  const closeProject = useTrainingStore((s) => s.closeProject)
  const running = useTrainingStore((s) => s.running)
  const [page, setPage] = useState<Page>('info')
  const [devOpen, setDevOpen] = useState(false)

  useEffect(() => {
    if (running) setPage('train')
  }, [running])

  if (!detail) return null
  const task = detail.project.task || 'detection'
  return (
    <div className="project-view" data-testid="project-view">
      <div className="project-head">
        {!standalone && (
          <Button icon={<ArrowLeftOutlined />} onClick={() => closeProject()}>
            {t('back')}
          </Button>
        )}
        <span className="project-title">{detail.project.name}</span>
        <Tag className={`badge badge-${task}`} bordered={false}>
          {taskLabelText(task, detail.project.task_label)}
        </Tag>
        <span style={{ flex: 1 }} />
        <BridgeStatusBar />
        <SegTabs
          ariaLabel={t('page.info')}
          value={page}
          onChange={(v) => setPage(v as Page)}
          options={[
            { label: t('page.info'), value: 'info' },
            { label: t('page.train'), value: 'train' },
          ]}
        />
        <Button type="text" icon={<SettingOutlined />} title={t('devOptions.tip')}
          aria-label={t('devOptions.tip')} data-testid="dev-options"
          onClick={() => setDevOpen(true)} />
      </div>
      {page === 'info' ? <InfoPage /> : <TrainView />}
      <DevOptionsModal open={devOpen} onClose={() => setDevOpen(false)} />
    </div>
  )
}
