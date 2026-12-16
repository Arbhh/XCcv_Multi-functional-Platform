import { Checkbox, InputNumber, Select, Tooltip } from 'antd'
import { useTranslation } from 'react-i18next'
import { reviewApi } from '../../bridge/api'
import { usePrefs } from '../../app/preferences'
import type { TestingT } from '../../i18n'
import { REVIEW_COLORS } from '../../lib/format'
import { p } from '../../lib/punct'
import SweepChart from './SweepChart'
import { enabledThresholds, useReviewStore } from './useReviewStore'

/** 维度显示名：score 维取模型分数语义名，其余按维度规格翻译 */
export function dimLabel(dim: string, scoreLabel: string | undefined, t: TestingT): string {
  return dim === 'score' ? (scoreLabel || t('dim.score')) : t(`dim.${dim}`)
}

function fmtMetric(v: number | null | undefined, digits = 3): string {
  return v === null || v === undefined ? '—' : v.toFixed(digits)
}

/** 左列：维度阈值面板（曲线 + 可拖阈值线 + 输入框 + 指标 + 两个落盘动作） */
export default function ThresholdPanel() {
  const { t } = useTranslation('testing')
  const summary = useReviewStore((s) => s.summary)
  const dimState = useReviewStore((s) => s.dimState)
  const currentDim = useReviewStore((s) => s.currentDim)
  const scope = useReviewStore((s) => s.scope)
  const sweep = useReviewStore((s) => s.sweep)
  const metrics = useReviewStore((s) => s.metrics)
  const setCurrentDim = useReviewStore((s) => s.setCurrentDim)
  const setThreshold = useReviewStore((s) => s.setThreshold)
  const setEnabled = useReviewStore((s) => s.setEnabled)
  const setMessage = useReviewStore((s) => s.setMessage)
  const dark = usePrefs().theme === 'dark'

  const axis = summary?.axes[currentDim]
  const state = dimState[currentDim]
  const mode = summary?.task ?? 'detection'

  const dims = Object.keys(dimState)
  const xMax = axis?.x_max ?? 1
  const decimals = axis?.decimals ?? 2
  const step = axis?.step ?? 0.05
  const thr = state?.thr ?? 0

  // 曲线按范围解耦（桌面端口径）：已评估 = 正确/漏检/过检；未评估 = OK/NG；
  // 无 GT 的生产图只有"有检出过阈图数"一条。白名单过滤，多余键不进图。
  const scopeKeys: Array<'correct' | 'missed' | 'over' | 'ok' | 'ng'> = sweep
    ? scope === 'unjudged'
      ? ['ok', 'ng']
      : sweep.no_gt
        ? ['over']
        : ['correct', 'missed', 'over']
    : []
  const series = sweep
    ? scopeKeys
      .filter((k) => sweep.series[k])
      .map((k) => ({
        key: k,
        label: k === 'over' && mode === 'classification' ? t('review.groupWrong') : t(`review.group${cap(k)}`),
        color: k === 'missed' ? REVIEW_COLORS.curveMissed : REVIEW_COLORS[k],
        values: sweep.series[k],
      }))
    : []

  const apply = async () => {
    if (!summary) return
    try {
      const r = await reviewApi.applyConf(dimState.score?.thr ?? 0)
      setMessage({
        kind: 'success',
        text: t('threshold.applied', { label: r.label, conf: r.conf.toFixed(2), path: r.flow_path }),
      })
    } catch (e) {
      setMessage({ kind: 'error', text: (e as Error).message })
    }
  }

  const generate = async () => {
    if (!summary) return
    const dimsEnabled = enabledThresholds(dimState)
    if (Object.keys(dimsEnabled).length === 0) {
      setMessage({ kind: 'warn', text: t('threshold.needDim') })
      return
    }
    try {
      const r = await reviewApi.generateFlow(dimsEnabled)
      const dimsText = Object.entries(r.dims).map(([k, v]) => `${k}=${Number(v).toFixed(2)}`).join(p('listSep'))
      setMessage({ kind: 'success', text: t('threshold.generated', { path: r.path, dims: dimsText }) })
    } catch (e) {
      setMessage({ kind: 'error', text: (e as Error).message })
    }
  }

  if (!summary) return null

  return (
    <div className="panel" data-testid="threshold-panel">
      <Tooltip title={t('threshold.titleTip')} placement="right">
        <div className="panel-title">{t('threshold.title')}</div>
      </Tooltip>
      <div className="threshold-head">
        <span className="threshold-label">{t('threshold.dim')}</span>
        <Select
          aria-label={t('threshold.dim')}
          className="threshold-dim"
          value={currentDim}
          onChange={setCurrentDim}
          popupMatchSelectWidth={false}
          options={dims.map((d) => ({
            value: d,
            label: dimLabel(d, summary.axes[d]?.label, t),
          }))}
        />
        <span className="threshold-label">{t('threshold.thr')}</span>
        <InputNumber
          aria-label={t('threshold.thr')}
          className="threshold-input"
          size="small"
          min={0}
          max={xMax}
          step={step}
          stringMode={false}
          value={Number(thr.toFixed(decimals))}
          onChange={(v) => typeof v === 'number' && setThreshold(currentDim, v)}
        />
        <Tooltip title={t('threshold.plotTip')}>
          <Checkbox
            className="threshold-enable"
            checked={!!state?.enabled}
            onChange={(e) => setEnabled(currentDim, e.target.checked)}
          >
            {t('threshold.enable')}
          </Checkbox>
        </Tooltip>
      </div>
      <div className="threshold-plot">
        {sweep ? (
          <SweepChart
            xs={sweep.xs}
            series={series}
            xMax={sweep.x_max}
            yMax={sweep.y_max}
            ticks={sweep.ticks}
            decimals={sweep.decimals}
            threshold={thr}
            dark={dark}
            xLabel={`${dimLabel(currentDim, axis?.label, t)} · ${t('threshold.count')}`}
            onThresholdChange={(v) => setThreshold(currentDim, v)}
          />
        ) : (
          <div className="threshold-plot-empty" style={{ height: 252 }} />
        )}
      </div>
      <div className="threshold-metrics" data-testid="threshold-metrics">
        {scope === 'unjudged' ? (
          <>
            <Metric label="NG" value={metrics?.ng_img ?? 0} />
            <Metric label="OK" value={metrics?.ok_img ?? 0} />
          </>
        ) : (
          <>
            <Metric label={t('threshold.precision')} value={fmtMetric(metrics?.precision)} />
            <Metric label={t('threshold.recall')} value={fmtMetric(metrics?.recall)} />
            <Metric label={t('threshold.okFp')} value={fmtMetric(metrics?.ok_fp_per_img, 2)} />
          </>
        )}
      </div>
      <div className="btn-row">
        <Tooltip title={t('threshold.applyTip')} placement="bottomLeft">
          <button type="button" className="text-btn" data-testid="apply-conf" onClick={() => void apply()}>
            {t('threshold.apply')}
          </button>
        </Tooltip>
        <Tooltip title={t('threshold.generateTip')} placement="bottomLeft">
          <button type="button" className="text-btn" data-testid="generate-flow" onClick={() => void generate()}>
            {t('threshold.generate')}
          </button>
        </Tooltip>
      </div>
      <div className="threshold-warn">⚠ {t('threshold.warn')}</div>
    </div>
  )
}

function Metric({ label, value }: { label: string; value: number | string }) {
  return (
    <span className="threshold-metric">
      <span className="threshold-metric-label">{label}</span>
      <span className="threshold-metric-value">{value}</span>
    </span>
  )
}

const cap = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1)
