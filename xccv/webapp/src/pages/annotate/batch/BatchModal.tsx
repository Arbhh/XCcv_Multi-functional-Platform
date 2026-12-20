/**
 * 批量预标注配置弹窗（文件操作卡入口）：权重选择（记忆于 AI 偏好 batch_weights）
 * 与跳过已标注开关；开始后关闭弹窗，进度/取消由顶部批量横幅接管（store.batch）。
 * Modal 受控 + forceRender（Chromium 83 壳首帧规则）。
 */
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Button, Modal } from 'antd'
import { systemApi } from '../../../bridge/api'
import { getAnnotPrefs, setAnnotPrefs } from '../../../app/preferences'
import { useAnnotateStore } from '../store'

export default function BatchModal() {
  const { t } = useTranslation('annotate')
  const open = useAnnotateStore((s) => s.batchDialogOpen)
  const setBatchDialogOpen = useAnnotateStore((s) => s.setBatchDialogOpen)
  const startBatch = useAnnotateStore((s) => s.startBatch)
  const batch = useAnnotateStore((s) => s.batch)
  const [weights, setWeights] = useState(() => getAnnotPrefs().ai.batch_weights)
  const [skipExisting, setSkipExisting] = useState(true)

  const close = () => setBatchDialogOpen(false)

  const pickWeights = async () => {
    try {
      const res = await systemApi.pickFile('weights')
      if (res.path) {
        setWeights(res.path)
        setAnnotPrefs({ ai: { ...getAnnotPrefs().ai, batch_weights: res.path } })
      }
    } catch {
      // 文件对话框不可用：保留当前权重
    }
  }

  return (
    <Modal
      open={open && !batch}
      title={t('batch.title')}
      onCancel={close}
      forceRender
      width={520}
      footer={[
        <Button key="cancel" data-testid="annot-batch-close" onClick={close}>
          {t('batch.cancel')}
        </Button>,
        <Button
          key="start"
          type="primary"
          data-testid="annot-batch-start"
          onClick={() => void startBatch(weights, skipExisting)}
        >
          {t('batch.start')}
        </Button>,
      ]}
    >
      <div className="annot-settings" data-testid="annot-batch-modal">
        <div className="annot-set-row">
          <span className="annot-set-row-label annot-set-row-wrap">
            {weights || t('batch.weightsNone')}
          </span>
          <button
            type="button"
            className="annot-set-btn"
            data-testid="annot-batch-pick-weights"
            onClick={() => void pickWeights()}
          >
            {t('batch.pickWeights')}
          </button>
        </div>
        <label className="annot-check-row">
          <input
            type="checkbox"
            checked={skipExisting}
            data-testid="annot-batch-skip"
            onChange={(e) => setSkipExisting(e.target.checked)}
          />
          <span>{t('batch.skipExisting')}</span>
        </label>
        <div className="annot-muted annot-set-hint">{t('batch.scopeHint')}</div>
      </div>
    </Modal>
  )
}
