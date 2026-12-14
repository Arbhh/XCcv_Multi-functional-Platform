import { Checkbox, InputNumber, Slider, Tooltip } from 'antd'
import { useTranslation } from 'react-i18next'
import { useTestingStore, isConfLike } from './useTestingStore'

function SliderRow({ label, value, min, max, step, disabled, tip, onChange }: {
  label: string
  value: number
  min: number
  max: number
  step: number
  disabled?: boolean
  tip?: string
  onChange: (v: number) => void
}) {
  const { t } = useTranslation('testing')
  return (
    <div className="slider-row">
      <div className="slider-head">
        <Tooltip title={tip} placement="topLeft">
          <span className="slider-label">{label}</span>
        </Tooltip>
        <Tooltip title={t('params.inputTip')}>
          <InputNumber
            aria-label={label}
            size="small"
            className="slider-input"
            value={Number(value.toFixed(2))}
            min={min}
            max={max}
            step={step}
            disabled={disabled}
            controls={false}
            onChange={(v) => typeof v === 'number' && onChange(v)}
          />
        </Tooltip>
      </div>
      <Slider
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={onChange}
        tooltip={{ formatter: (v) => Number(v).toFixed(2) }}
      />
    </div>
  )
}

/** 右列上：预测参数（阈值滑条 + 显示开关 + 分块推理） */
export default function ParamsPanel() {
  const { t } = useTranslation('testing')
  const model = useTestingStore((s) => s.model)
  const conf = useTestingStore((s) => s.conf)
  const iou = useTestingStore((s) => s.iou)
  const score = useTestingStore((s) => s.score)
  const tiled = useTestingStore((s) => s.tiled)
  const showLabels = useTestingStore((s) => s.showLabels)
  const showMasks = useTestingStore((s) => s.showMasks)
  const showArea = useTestingStore((s) => s.showArea)
  const setThresholds = useTestingStore((s) => s.setThresholds)
  const setDisplay = useTestingStore((s) => s.setDisplay)

  const loaded = !!model
  const confLike = isConfLike(model)
  const isCls = model?.task === 'classification'
  const isOcr = model?.task === 'ocr'
  // 分块推理仅检测模型有效（引擎侧同口径；分割掩码/异常图像分/OCR 文本
  // 无法跨块合并）——非检测任务禁用并提示
  const tiledOk = loaded && model?.task === 'detection'
  const sem = model?.score_semantics

  return (
    <div className="panel" data-testid="params-panel">
      <div className="panel-title">{t('params.title')}</div>
      {confLike ? (
        <>
          <SliderRow
            label={t('params.conf')} value={conf} min={0.01} max={1} step={0.01}
            disabled={!loaded || isCls || isOcr} tip={sem?.higher}
            onChange={(v) => setThresholds({ conf: v })}
          />
          <SliderRow
            label={t('params.iou')} value={iou} min={0.1} max={0.9} step={0.01}
            disabled={!loaded || isCls || isOcr}
            onChange={(v) => setThresholds({ iou: v })}
          />
        </>
      ) : (
        <SliderRow
          label={t('params.scoreThr')} value={score} min={0} max={50} step={0.1}
          disabled={!loaded}
          tip={`${sem?.higher ?? ''} ${t('params.scoreTip', { key: sem?.key ?? 'score' })} ${t('params.scoreRange')}`}
          onChange={(v) => setThresholds({ score: v })}
        />
      )}
      <Checkbox
        className="full"
        checked={showLabels}
        onChange={(e) => setDisplay({ showLabels: e.target.checked })}
      >
        {t('params.showLabels')}
      </Checkbox>
      {/* 桌面端恒显示该开关（非分割任务勾选无副作用），顺序与 Qt 一致 */}
      <Checkbox
        className="full"
        checked={showMasks}
        onChange={(e) => setDisplay({ showMasks: e.target.checked })}
      >
        {t('params.showMasks')}
      </Checkbox>
      {!isCls && (
        <Checkbox
          className="full"
          checked={showArea}
          onChange={(e) => setDisplay({ showArea: e.target.checked })}
        >
          {t('params.showArea')}
        </Checkbox>
      )}
      <Tooltip title={tiledOk ? t('params.tiledTip') : t('params.tiledDetOnly')} placement="bottomLeft">
        <Checkbox
          className="full"
          checked={tiled}
          disabled={!tiledOk}
          onChange={(e) => setThresholds({ tiled: e.target.checked })}
        >
          {t('params.tiled')}
        </Checkbox>
      </Tooltip>
    </div>
  )
}
