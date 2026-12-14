import { showBridgeError } from '../../bridge/errorHints'
import { useEffect, useState } from 'react'
import { App as AntdApp, Button, Checkbox, InputNumber, Modal } from 'antd'
import { useTranslation } from 'react-i18next'
import { devApi } from '../../bridge/api'
import type { DevOptions } from '../../bridge/contracts'

const DEFAULTS: DevOptions = {
  imbalance_share: 0.05, min_cls_samples: 15, min_det_instances: 30,
  dup_hamming: 4, dup_scan_cap: 2000, size_outlier_mad: 3.0,
  preflight_enabled: true, preflight_info_popup: true,
}

/** 开发者选项（Qt DevOptionsDialog 同构：数据体检/训练前预检的阈值与开关；
 * 训练平台齿轮入口，platform_data/dev_options.json 单一来源）。 */
export default function DevOptionsModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useTranslation('training')
  const { message } = AntdApp.useApp()
  const [opt, setOpt] = useState<DevOptions>(DEFAULTS)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    if (!open) return
    let alive = true
    devApi.get().then((r) => { if (alive) setOpt(r.options) })
      .catch((e) => void message.error(t('devOptions.loadFail', { msg: (e as Error).message })))
    return () => { alive = false }
  }, [open, message, t])

  const num = (key: keyof DevOptions) => ({
    value: opt[key] as number,
    onChange: (v: number | null) => setOpt((p) => ({ ...p, [key]: Number(v ?? 0) })),
    size: 'small' as const,
  })
  // 份额 0.05 → 界面按百分数 5 展示（Qt sp_imbalance.setValue(share*100) 同口径）
  const imbalancePct = {
    value: Math.round(opt.imbalance_share * 10000) / 100,
    onChange: (v: number | null) =>
      setOpt((p) => ({ ...p, imbalance_share: Number(v ?? 0) / 100 })),
    size: 'small' as const,
  }

  const save = async () => {
    setSaving(true)
    try {
      const r = await devApi.save(opt)
      setOpt(r.options)
      void message.success(t('devOptions.saved'))
      onClose()
    } catch (e) {
      showBridgeError(e)
    } finally {
      setSaving(false)
    }
  }

  const field = (label: string, tip: string, node: React.ReactNode) => (
    <div className="qt-field dev-field" title={tip}>
      <label className="qt-label">{label}</label>
      {node}
    </div>
  )

  return (
    <Modal open={open} onCancel={onClose} forceRender title={t('devOptions.title')}
      width={560} footer={[
        <Button key="reset" onClick={() => setOpt(DEFAULTS)}>{t('devOptions.reset')}</Button>,
        <span key="spring" style={{ flex: 1 }} />,
        <Button key="cancel" onClick={onClose}>{t('act.cancel')}</Button>,
        <Button key="save" type="primary" loading={saving} onClick={() => void save()}>
          {t('devOptions.save')}
        </Button>,
      ]}>
      <div className="qt-form dev-form">
        {field(t('devOptions.imbalance'), t('devOptions.tipImbalance'),
          <InputNumber {...imbalancePct} min={1} max={50} step={1} addonAfter="%" />)}
        {field(t('devOptions.minCls'), t('devOptions.tipCls'),
          <InputNumber {...num('min_cls_samples')} min={1} max={1000} />)}
        {field(t('devOptions.minDet'), t('devOptions.tipDet'),
          <InputNumber {...num('min_det_instances')} min={1} max={5000} />)}
        {field(t('devOptions.dupHamming'), t('devOptions.tipDup'),
          <InputNumber {...num('dup_hamming')} min={0} max={32} />)}
        {field(t('devOptions.dupCap'), t('devOptions.tipCap'),
          <InputNumber {...num('dup_scan_cap')} min={100} max={100000} step={100} />)}
        {field(t('devOptions.mad'), t('devOptions.tipMad'),
          <InputNumber {...num('size_outlier_mad')} min={1} max={10} step={0.5} />)}
        <div className="qt-check-row">
          <Checkbox checked={opt.preflight_enabled}
            onChange={(e) => setOpt((p) => ({ ...p, preflight_enabled: e.target.checked }))}>
            {t('devOptions.preflightOn')}
          </Checkbox>
        </div>
        <div className="qt-check-row">
          <Checkbox checked={opt.preflight_info_popup}
            onChange={(e) => setOpt((p) => ({ ...p, preflight_info_popup: e.target.checked }))}>
            {t('devOptions.infoPopup')}
          </Checkbox>
        </div>
        <div className="panel-hint">{t('devOptions.note')}</div>
      </div>
    </Modal>
  )
}
