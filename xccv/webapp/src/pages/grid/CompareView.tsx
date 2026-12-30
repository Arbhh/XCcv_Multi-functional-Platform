import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { compareApi } from '../../bridge/api'
import { p } from '../../lib/punct'
import { useBridgeStatus } from '../../bridge/react'
import type { CompareData } from '../../bridge/contracts'
import TrainingChart, { type CurveSeries } from '../training/TrainingChart'
import SeriesPicker, { type SeriesCatalog } from '../training/SeriesPicker'
import EChart from '../training/EChart'
import './grid.css'

export interface CompareViewProps {
  /** 项目名；缺省从 URL ?project= 读取 */
  project?: string
  /** 训练记录目录；缺省从 URL ?run_dirs= / ?runs= 读取（逗号分隔） */
  runDirs?: string[]
  standalone?: boolean
}

const PARAM_ORDER = [
  'model_name', 'epochs', 'batch_size', 'learning_rate', 'weight_decay',
  'train_ratio', 'val_ratio', 'multiply_factor', 'patience', 'eval_interval',
  'device', 'seed', 'industrial_opt', 'freeze_backbone', 'rpn_reduced',
  'mask_head_light', 'use_amp', 'tf32', 'save_epoch_weights', 'augment_ops',
  'k_shot', 'aug_count', 'p2_head', 'anchor_small', 'slim_head', 'tiling',
  'tile_size', 'train_input', 'color_mode', 'use_negatives', 'group_split',
  'deterministic',
]
const METRIC_ORDER = [
  'final_val_top1', 'best_val_top1', 'final_val_top5', 'auroc', 'ap',
  'ok_fp_rate', 'exact_match', 'cer', 'char_acc',
  'map_loose', 'map50', 'map50_95', 'mar_loose', 'precision', 'recall', 'f1',
]
/** 曲线元素目录（labelKey 复用 training 命名空间 series.*——与训练可视化
 * 同源文案；筛选下拉与图例同源走 i18n，增删元素颜色不跳变）。 */
const LOSS_CATALOG: SeriesCatalog[] = [
  { key: 'train_loss', labelKey: 'series.trainLoss' },
  { key: 'val_loss', labelKey: 'series.valLoss' },
]
const METRIC_CATALOG: SeriesCatalog[] = [
  { key: 'val_top1', labelKey: 'series.top1' },
  { key: 'auroc', labelKey: 'series.auroc' },
  { key: 'exact_match', labelKey: 'series.exactMatch' },
  { key: 'map_loose', labelKey: 'series.map' },
  { key: 'map50', labelKey: 'series.map50' },
  { key: 'mar_loose', labelKey: 'series.mar' },
  { key: 'recall', labelKey: 'series.recall' },
]

type CompareRecord = CompareData['records'][number]

function orderedKeys(order: string[], sources: Record<string, unknown>[]): string[] {
  const extra = sources.flatMap((s) => Object.keys(s)).filter((k) => !order.includes(k))
  return [...order, ...Array.from(new Set(extra))]
}

function makeSeries(
  records: CompareRecord[], catalog: SeriesCatalog[], selected: string[],
  labelOf: (labelKey: string) => string,
): CurveSeries[] {
  const out: CurveSeries[] = []
  for (const rec of records) {
    for (const { key, labelKey } of catalog) {
      if (!selected.includes(key)) continue
      if (!(rec.history ?? []).some((h) => typeof h[key] === 'number')) continue
      out.push({
        key: `${rec.run_dir}-${key}`,
        label: `${rec.caption} ${labelOf(labelKey)}`,
        color: rec.color,
        values: rec.history.map((h) => Number(h[key] ?? Number.NaN)),
      })
    }
  }
  return out
}

/** 实验对比（对齐 Qt CompareWindow：图例/告警 + 参数表/指标表/双曲线/混淆矩阵）。 */
export function CompareView({ project, runDirs, standalone }: CompareViewProps) {
  const { t } = useTranslation('grid')
  const { t: tt } = useTranslation('training')
  const bridge = useBridgeStatus()
  const query = new URLSearchParams(window.location.search)
  const projectName = project ?? query.get('project') ?? ''
  const runs = runDirs ?? (query.get('run_dirs') ?? query.get('runs') ?? '').split(',').filter(Boolean)
  const runKey = runs.join('|')
  const [data, setData] = useState<CompareData | null>(null)

  useEffect(() => {
    if (bridge.state !== 'ready' || !projectName || !runKey) return
    let alive = true
    void compareApi.data(projectName, runKey.split('|')).then((r) => {
      if (alive) setData(r)
    }).catch(() => undefined)
    return () => { alive = false }
  }, [bridge.state, projectName, runKey])

  const records = data?.records ?? []
  const fmt = (v: unknown): string => {
    if (v === null || v === undefined || v === '') return '—'
    if (typeof v === 'boolean') return v ? t('compare.on') : t('compare.off')
    if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(Math.round(v * 10000) / 10000)
    if (typeof v === 'object') return JSON.stringify(v)
    return String(v)
  }
  /** 增强算子与每算子概率合并展示（Qt _fmt_augment：resize(1.0)、flip(0.5)） */
  const fmtAugment = (cfg: CompareRecord['config']): string => {
    const ops = (cfg?.augment_ops ?? {}) as Record<string, unknown>
    const probs = (cfg?.augment_probs ?? {}) as Record<string, number>
    const names = Object.keys(ops)
    if (!names.length) return t('compare.augmentNone')
    return names.map((op) => `${op}(${Number(probs[op] ?? 0.5)})`).join(p('listSep'))
  }

  const paramKeys = useMemo(
    () => orderedKeys(PARAM_ORDER, records.map((r) => r.config)), [records])
  const metricKeys = useMemo(
    () => orderedKeys(METRIC_ORDER, records.map((r) => r.final)), [records])
  const metricRows = useMemo(() => {
    const rows = metricKeys.map((key) => ({
      key, label: t(`compare.metrics.${key}`, { defaultValue: key }),
      values: records.map((rec) => fmt(rec.final?.[key])),
    }))
    // Qt metric_rows 末尾三行：完成轮次/训练时长/状态
    rows.push(
      { key: 'epochs_done', label: t('compare.doneEpochs'),
        values: records.map((rec) => String(rec.history?.length ?? 0)) },
      { key: 'duration', label: t('compare.duration'),
        values: records.map((rec) => rec.duration_text || '—') },
      { key: 'status', label: t('compare.status'),
        values: records.map((rec) => rec.status_text || rec.status || '—') },
    )
    return rows
  }, [metricKeys, records, t])

  // 曲线筛选下拉：可用集=各记录逐轮数据真实存在的键；缺省全显（Qt 口径），
  // 勾选面板按元素过滤（同训练可视化「筛选指标」形态）。
  const availableLoss = useMemo(
    () => LOSS_CATALOG.filter(({ key }) => records.some((r) => (r.history ?? []).some((h) => typeof h[key] === 'number' && Number(h[key]) !== 0))).map(({ key }) => key),
    [records])
  const availableMetric = useMemo(
    () => METRIC_CATALOG.filter(({ key }) => records.some((r) => (r.history ?? []).some((h) => typeof h[key] === 'number'))).map(({ key }) => key),
    [records])
  const [lossSel, setLossSel] = useState<string[]>(LOSS_CATALOG.map((s) => s.key))
  const [metricSel, setMetricSel] = useState<string[] | null>(null)   // null=全显
  const lossSeries = useMemo(
    () => makeSeries(records, LOSS_CATALOG, lossSel, (k) => tt(k)), [records, lossSel, tt])
  const metricSeries = useMemo(
    () => makeSeries(records, METRIC_CATALOG, metricSel ?? availableMetric, (k) => tt(k)),
    [records, metricSel, availableMetric, tt])
  const xs = useMemo(
    () => (records[0]?.history ?? []).map((_, i) => i + 1), [records])

  const cmOptions = useMemo(() => records.map((rec) => {
    const matrix = rec.confusion_matrix
    if (!matrix) return null
    const rows = matrix
    const names = [...(rec.classes ?? []), ...(rows.length > (rec.classes?.length ?? 0) ? [t('compare.cmBackground')] : [])]
    const max = rows.flat().reduce((m, v) => Math.max(m, v), 0)
    return {
      tooltip: { position: 'top' },
      grid: { left: 56, right: 20, bottom: 32, top: 20 },
      xAxis: { type: 'category', data: names, name: 'pred' },
      yAxis: { type: 'category', data: names, name: 'true' },
      visualMap: { min: 0, max: Math.max(1, max), calculable: false, inRange: { color: ['#ffffff', '#11809c'] } },
      series: [{
        type: 'heatmap',
        data: rows.flatMap((row, i) => row.map((v, j) => [j, i, v])),
        label: { show: true },
      }],
    }
  }), [records, t])

  return (
    <section className={`grid-compare${standalone ? ' grid-compare-standalone' : ''}`} data-testid="compare-view">
      <header className="grid-compare-head">
        <h1>{t('compare.title')}</h1>
        <div className="grid-compare-legend" data-testid="compare-legend">
          {records.map((rec) => (
            <span key={rec.run_dir} className="grid-legend-item">
              <i style={{ background: rec.color }} />
              {rec.caption}
            </span>
          ))}
        </div>
      </header>

      {(data?.warnings ?? []).length > 0 && (
        <div className="grid-compare-warning" data-testid="compare-warning">
          {data?.warnings.join(p('semiSep'))}
        </div>
      )}

      {!records.length && <p className="grid-empty" data-testid="compare-empty">{t('compare.noData')}</p>}

      {records.length > 0 && <div className="grid-compare-scroll">
        <fieldset className="grid-compare-block">
          <legend>{t('compare.config')}</legend>
          <table className="grid-compare-table" data-testid="compare-config">
            <thead><tr>
              <th>{t('compare.parameter')}</th>
              {records.map((rec) => <th key={rec.run_dir}>{rec.caption}</th>)}
            </tr></thead>
            <tbody>
              {paramKeys.map((key) => {
                const values = key === 'augment_ops'
                  ? records.map((rec) => fmtAugment(rec.config))
                  : records.map((rec) => fmt(rec.config?.[key]))
                const diff = new Set(values).size > 1
                return (
                  <tr key={key} className={diff ? 'grid-diff-row' : ''} data-diff={diff ? '1' : '0'}>
                    <td>{t(`compare.params.${key}`, { defaultValue: key })}</td>
                    {values.map((v, i) => <td key={i}>{v}</td>)}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </fieldset>

        <fieldset className="grid-compare-block">
          <legend>{t('compare.final')}</legend>
          <table className="grid-compare-table" data-testid="compare-final">
            <thead><tr>
              <th>{t('compare.parameter')}</th>
              {records.map((rec) => <th key={rec.run_dir}>{rec.caption}</th>)}
            </tr></thead>
            <tbody>
              {metricRows.map((row) => {
                const diff = new Set(row.values).size > 1
                return (
                  <tr key={row.key} className={diff ? 'grid-diff-row' : ''} data-diff={diff ? '1' : '0'}>
                    <td>{row.label}</td>
                    {row.values.map((v, i) => <td key={i}>{v}</td>)}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </fieldset>

        <fieldset className="grid-compare-block">
          <legend>{t('compare.loss')}</legend>
          {availableLoss.length > 0 && (
            <SeriesPicker testId="compare-loss-series-picker" label={tt('run.filterMetrics')}
              catalog={LOSS_CATALOG} available={availableLoss}
              value={lossSel} onChange={setLossSel} />
          )}
          {/* 免训练范式无损失曲线（全 0 占位不画），提示文案接管 */}
          {lossSeries.length > 0
            ? <TrainingChart xs={xs} series={lossSeries} xLabel={tt('run.epochAxis')} testId="compare-loss" />
            : <p className="grid-empty">{tt('run.noLossFree')}</p>}
        </fieldset>

        <fieldset className="grid-compare-block">
          <legend>{t('compare.metric')}</legend>
          {availableMetric.length > 0 && (
            <SeriesPicker testId="compare-metric-series-picker" label={tt('run.filterMetrics')}
              catalog={METRIC_CATALOG} available={availableMetric}
              value={metricSel ?? availableMetric} onChange={setMetricSel} />
          )}
          <TrainingChart xs={xs} series={metricSeries} xLabel={tt('run.epochAxis')} testId="compare-metric" />
        </fieldset>

        <fieldset className="grid-compare-block" data-testid="compare-cm">
          <legend>{t('compare.cm')}</legend>
          <div className="grid-cm-row">
            {records.map((rec, i) => (
              <div className="grid-cm-cell" key={rec.run_dir}>
                <h3>{rec.caption}</h3>
                {cmOptions[i] ? (
                  <EChart option={cmOptions[i] as Record<string, unknown>} height={240} testId={`compare-cm-${i}`} />
                ) : (
                  <p className="grid-empty">{t('compare.emptyCm')}</p>
                )}
              </div>
            ))}
          </div>
        </fieldset>
      </div>}
    </section>
  )
}
