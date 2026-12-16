import { useEffect, useRef, useState } from 'react'
import { App as AntdApp, Button, Checkbox, InputNumber } from 'antd'
import { SyncOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import { trainingApi } from '../../bridge/api'
import { p } from '../../lib/punct'
import { useTrainingStore } from './useTrainingStore'

/** 增强算子清单（对齐 Qt AUGMENT_ROWS：键/中文名/参数/默认值/范围）。 */
export interface AugRow {
  op: string
  labelKey: string
  params: { key: string; def: number; min: number; max: number; step?: number; int?: boolean }[]
}

export const AUGMENT_ROWS: AugRow[] = [
  { op: 'resize', labelKey: 'aug.resize', params: [
    { key: 'width', def: 640, min: 2, max: 8192, int: true }, { key: 'height', def: 640, min: 2, max: 8192, int: true }] },
  { op: 'random_rescale', labelKey: 'aug.rescale', params: [
    { key: 'min_scale', def: 0.8, min: 0.1, max: 2 }, { key: 'max_scale', def: 1.2, min: 0.1, max: 3 }] },
  { op: 'random_flip_h', labelKey: 'aug.flipH', params: [] },
  { op: 'random_flip_v', labelKey: 'aug.flipV', params: [] },
  { op: 'rotate90', labelKey: 'aug.rotate90', params: [] },
  { op: 'random_crop', labelKey: 'aug.crop', params: [
    { key: 'ratio', def: 1, min: 0.1, max: 10 }, { key: 'min_cover', def: 0.7, min: 0.1, max: 1 }] },
  { op: 'random_brightness', labelKey: 'aug.brightness', params: [
    { key: 'max_delta', def: 20, min: 1, max: 100, int: true }] },
  { op: 'random_contrast', labelKey: 'aug.contrast', params: [
    { key: 'low', def: 0.8, min: 0.1, max: 3 }, { key: 'high', def: 1.2, min: 0.1, max: 3 }] },
  { op: 'random_hsv_shift', labelKey: 'aug.hsv', params: [
    { key: 'h_delta', def: 6, min: 1, max: 90, int: true }, { key: 's_delta', def: 0.15, min: 0.05, max: 1 }, { key: 'v_delta', def: 0.15, min: 0.05, max: 1 }] },
  { op: 'gaussian_blur', labelKey: 'aug.blur', params: [
    { key: 'ksize', def: 3, min: 1, max: 15, int: true }, { key: 'sigma', def: 0.6, min: 0.1, max: 5 }] },
  { op: 'gaussian_noise', labelKey: 'aug.noise', params: [
    { key: 'sigma', def: 3, min: 1, max: 60, int: true }] },
  { op: 'random_erase', labelKey: 'aug.erase', params: [
    { key: 'max_ratio', def: 0.1, min: 0.05, max: 0.9 }] },
]

/** 图像增强策略面板（对齐 Qt 信息页 g3：勾选后启用 + 每算子启用概率 +
 * 效果预览（随机数据集图，与训练侧同口径掷硬币））。 */
export default function AugmentPanel() {
  const { t } = useTranslation('training')
  const { message } = AntdApp.useApp()
  const selected = useTrainingStore((s) => s.selected)
  const params = useTrainingStore((s) => s.params)
  const setParam = useTrainingStore((s) => s.setParam)
  const [preview, setPreview] = useState<{ data_url: string; info: { file: string; src_w: number; src_h: number; out_w: number; out_h: number; applied: string[] } } | null>(null)
  const [previewing, setPreviewing] = useState(false)
  const ops = (params.augment_ops ?? {}) as Record<string, Record<string, number>>
  const probs = (params.augment_probs ?? {}) as Record<string, number>

  const loadPreview = async (currentOps?: Record<string, Record<string, number>>) => {
    if (!selected) return
    setPreviewing(true)
    try {
      const r = await trainingApi.augmentPreview(selected, currentOps)
      setPreview(r)
    } catch (e) {
      void message.warning((e as Error).message)
      setPreview(null)
    } finally {
      setPreviewing(false)
    }
  }

  // 挂载/项目切换：首次预览（用项目已保存口径）
  const projRef = useRef(selected)
  useEffect(() => {
    projRef.current = selected
    void loadPreview()
  }, [selected])

  const setOpEnabled = (op: string, on: boolean, row: AugRow) => {
    const next: Record<string, Record<string, number>> = { ...ops }
    if (on) {
      const cur = ops[op] ?? {}
      next[op] = { ...Object.fromEntries(row.params.map((p) => [p.key, p.def])), ...cur }
    } else {
      delete next[op]
    }
    setParam('augment_ops', next)
  }

  const setOpParam = (op: string, key: string, v: number) => {
    setParam('augment_ops', { ...ops, [op]: { ...(ops[op] ?? {}), [key]: v } })
  }

  const setProb = (op: string, v: number) => {
    setParam('augment_probs', { ...probs, [op]: v })
  }

  const save = async () => {
    try {
      const n = await useTrainingStore.getState().saveParams()
      void message.success(t('act.saved', { n }))
      void loadPreview(ops)
    } catch (e) {
      void message.error(t('msg.saveFail', { msg: (e as Error).message }))
    }
  }

  return (
    <fieldset className="qt-group" data-testid="augment-panel">
      <legend>{t('aug.title')}</legend>
      <AugmentTaskNote />
      <div className="aug-grid">
        {AUGMENT_ROWS.map((row) => {
          const on = row.op in ops
          return (
            <div key={row.op} className="aug-row">
              <Checkbox checked={on} onChange={(e) => setOpEnabled(row.op, e.target.checked, row)}>
                {t(row.labelKey)}
              </Checkbox>
              {row.params.map((p) => (
                <span key={p.key} className="aug-param">
                  <span className="aug-pk">{p.key}</span>
                  <InputNumber size="small" min={p.min} max={p.max} step={p.step ?? (p.int ? 1 : 0.05)}
                    precision={p.int ? 0 : 2} value={ops[row.op]?.[p.key] ?? p.def}
                    disabled={!on} onChange={(v) => typeof v === 'number' && setOpParam(row.op, p.key, v)} />
                </span>
              ))}
              <span className="aug-param">
                <span className="aug-pk">{t('aug.prob')}</span>
                <InputNumber size="small" min={0.05} max={1} step={0.05} precision={2}
                  value={probs[row.op] ?? 0.5} disabled={!on}
                  onChange={(v) => typeof v === 'number' && setProb(row.op, v)} />
              </span>
            </div>
          )
        })}
      </div>
      <div className="aug-actions">
        <Button size="small" onClick={() => void save()}>{t('aug.save')}</Button>
        <Button size="small" icon={<SyncOutlined />} loading={previewing} onClick={() => void loadPreview(ops)}>
          {t('aug.another')}
        </Button>
      </div>
      <div className="aug-preview">
        {preview ? (
          <img src={preview.data_url} alt={preview.info.file} data-testid="augment-preview-img" />
        ) : (
          <div className="aug-preview-empty">{t('aug.none')}</div>
        )}
        <div className="panel-hint" data-testid="augment-preview-info">
          {preview
            ? `${preview.info.file}  ${t('aug.src')} ${preview.info.src_w}×${preview.info.src_h}  ${t('aug.out')} ${preview.info.out_w}×${preview.info.out_h}  ${t('aug.applied')}: ${preview.info.applied.join(p('listSep')) || '—'}`
            : ''}
        </div>
      </div>
    </fieldset>
  )
}

/** 任务适用性提示（勾选前明示）：免训练范式（无监督异常检测）不消费通用
 * 增强算子（仅 subspacead 的增强样本数生效）；OCR 行图定长裁剪，翻转/旋转
 * 会破坏文字方向。 */
function AugmentTaskNote() {
  const { t } = useTranslation('training')
  const detail = useTrainingStore((s) => s.detail)
  const models = useTrainingStore((s) => s.models)
  const params = useTrainingStore((s) => s.params)
  const model = models.find((m) => m.name === String(params.model_name ?? ''))
  const task = String(detail?.project.task ?? '')
  const key = model?.train_mode === 'free'
    ? 'aug.noteFree'
    : task === 'ocr' ? 'aug.noteOcr' : ''
  return key
    ? <div className="panel-hint" data-testid="augment-note">{t(key)}</div>
    : null
}
