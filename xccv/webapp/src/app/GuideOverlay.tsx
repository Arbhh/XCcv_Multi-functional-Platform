import { useState } from 'react'
import { Button, Modal } from 'antd'
import { useTranslation } from 'react-i18next'

const GUIDE_STEPS = ['annotate', 'training', 'testing', 'deploy'] as const

/** 新手引导：首次启动四步流程卡（标注→训练→测试→部署），
 * 可跳过；完成/跳过都落 localStorage 标记（xcv.guide.done），设置里可重置。 */
export default function GuideOverlay({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useTranslation('common')
  const [step, setStep] = useState(0)
  const total = GUIDE_STEPS.length
  const close = () => {
    localStorage.setItem('xcv.guide.done', '1')
    onClose()
  }
  return (
    <Modal open={open} title={t('home.guide.title')} width={520}
      forceRender footer={null} onCancel={close}>
      <div className="guide-card">
        <div className="guide-dots">
          {GUIDE_STEPS.map((s, i) => (
            <span key={s} className={i === step ? 'guide-dot guide-dot-on' : 'guide-dot'} />
          ))}
          <span className="guide-pos">{t('home.guide.step', { n: step + 1, total })}</span>
        </div>
        <h3>{t(`home.guide.${GUIDE_STEPS[step]}T`)}</h3>
        <p>{t(`home.guide.${GUIDE_STEPS[step]}D`)}</p>
        <div className="guide-actions">
          <Button type="link" onClick={close}>{t('home.guide.skip')}</Button>
          <span style={{ flex: 1 }} />
          {step > 0 && (
            <Button onClick={() => setStep(step - 1)}>{t('home.guide.prev')}</Button>
          )}
          {step < total - 1 ? (
            <Button type="primary" onClick={() => setStep(step + 1)}>{t('home.guide.next')}</Button>
          ) : (
            <Button type="primary" onClick={close}>{t('home.guide.done')}</Button>
          )}
        </div>
      </div>
    </Modal>
  )
}
