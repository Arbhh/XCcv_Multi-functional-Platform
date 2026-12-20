/**
 * AI 复核结果面板（疑似漏标逐条人工确认）：默认全选，勾选的候选按模型输出
 * 原样接受为标注（rectangle 2 角点 / polygon 全顶点），不勾选即放弃；面板打开
 * 期间画布常显琥珀虚线候选框（renderReview）。
 * Modal 受控 + forceRender（Chromium 83 壳首帧规则）。
 */
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Button, Modal } from 'antd'
import { useAnnotateStore } from '../store'

export default function ReviewModal() {
  const { t } = useTranslation('annotate')
  const suspects = useAnnotateStore((s) => s.reviewSuspects)
  const acceptReview = useAnnotateStore((s) => s.acceptReview)
  const closeReview = useAnnotateStore((s) => s.closeReview)
  const [checked, setChecked] = useState<number[]>([])

  useEffect(() => {
    if (suspects) setChecked(suspects.map((_, i) => i))
  }, [suspects])

  const toggle = (i: number) => {
    setChecked((prev) => (prev.includes(i) ? prev.filter((x) => x !== i) : [...prev, i]))
  }

  return (
    <Modal
      open={!!suspects}
      title={t('review.title')}
      onCancel={() => closeReview()}
      forceRender
      width={640}
      footer={[
        <Button key="discard" data-testid="annot-review-discard" onClick={() => closeReview()}>
          {t('review.discard')}
        </Button>,
        <Button
          key="accept"
          type="primary"
          data-testid="annot-review-accept"
          disabled={!checked.length}
          onClick={() => acceptReview(checked)}
        >
          {t('review.accept')}
        </Button>,
      ]}
    >
      <div data-testid="annot-review-modal">
        <div className="annot-hint">{t('review.intro')}</div>
        <div className="annot-review-head">
          <span className="annot-review-check-space" />
          <span className="annot-review-label">{t('review.class')}</span>
          <span className="annot-review-score">{t('review.conf')}</span>
          <span className="annot-review-pos">{t('review.pos')}</span>
        </div>
        <div className="annot-review-list">
          {(suspects ?? []).map((s, i) => {
            const [x1, y1, x2, y2] = s.bounds
            return (
              <label key={i} className="annot-review-row" data-testid={`annot-review-row-${i}`}>
                <input
                  type="checkbox"
                  checked={checked.includes(i)}
                  data-testid={`annot-review-check-${i}`}
                  onChange={() => toggle(i)}
                />
                <span className="annot-review-label">{s.shape.label || '—'}</span>
                <span className="annot-review-score">{s.score.toFixed(2)}</span>
                <span className="annot-review-pos">
                  ({Math.round(x1)},{Math.round(y1)})-({Math.round(x2)},{Math.round(y2)})
                </span>
              </label>
            )
          })}
        </div>
      </div>
    </Modal>
  )
}
