import { useTranslation } from 'react-i18next'
import type { TestingT } from '../../i18n'
import { classColor, formatMs } from '../../lib/format'
import { p } from '../../lib/punct'
import type { Detection, PredictionResult, ScoreSemantics } from '../../bridge/contracts'
import { useTestingStore } from './useTestingStore'

interface Row {
  text: string
  color: string
}

function rows(prediction: PredictionResult, ctx: {
  classes: string[]
  task: string
  filtered: Detection[]
  showArea: boolean
  sem: ScoreSemantics
  t: TestingT
}): Row[] {
  const { classes, task, filtered, showArea, sem, t } = ctx
  const out: Row[] = []
  if (task === 'classification') {
    for (const c of prediction.classifications.slice(0, 5)) {
      out.push({ text: `${c.label}\t${(c.score * 100).toFixed(1)}%`, color: classColor(0) })
    }
    return out
  }
  // 异常检测首行给图像级分数锚点，框级分数跟在其后
  if (task === 'anomaly' && prediction.image_score !== undefined) {
    out.push({ text: `${sem.name}${p('paren', { text: sem.key })}\t${prediction.image_score.toFixed(2)}`, color: classColor(0) })
  }
  for (const d of filtered) {
    const label = classes[d.label_id] ?? String(d.label_id)
    const [x1, y1, x2, y2] = d.bbox.map((v) => Math.round(v))
    if (task === 'ocr' && d.text !== undefined) {
      out.push({ text: `${p('quote', { text: d.text })}\t${d.score.toFixed(2)}`, color: classColor(d.label_id) })
      continue
    }
    let text = `${label}\t${d.score.toFixed(2)}\t[${x1},${y1},${x2},${y2}]`
    if (d.text !== undefined) text += `\t${p('quote', { text: d.text })}`
    if (showArea) {
      text += d.mask_area !== undefined
        ? `\t${t('result.areaPx', { n: d.mask_area })}`
        : `\t${t('result.areaPx2', { n: Math.round((x2 - x1) * (y2 - y1)) })}`
    }
    out.push({ text, color: classColor(d.label_id) })
  }
  return out
}

/** 右列下：识别结果（统计摘要 + 逐检出列表；分类为 Top-5） */
export default function ResultPanel() {
  const { t } = useTranslation('testing')
  const model = useTestingStore((s) => s.model)
  const current = useTestingStore((s) => s.current)
  const prediction = useTestingStore((s) => s.prediction)
  const predicting = useTestingStore((s) => s.predicting)
  const predictError = useTestingStore((s) => s.predictError)
  const classFilter = useTestingStore((s) => s.classFilter)
  const showArea = useTestingStore((s) => s.showArea)
  const scoreThr = useTestingStore((s) => s.score)

  const task = model?.task ?? ''
  const classes = model?.classes ?? []
  const isCls = task === 'classification'
  const filtered = prediction && classFilter !== null && !isCls
    ? prediction.detections.filter((d) => d.label_id === classFilter)
    : prediction?.detections ?? []
  const name = prediction?.source.file ?? (current ? current.replace(/\\/g, '/').split('/').pop() : '')

  const stats: string[] = []
  if (predicting && !prediction) stats.push(t('result.inferring'))
  if (predictError) stats.push(t('result.predictFailed', { message: predictError }))
  if (prediction && model) {
    const cost = t('result.cost', { cost: formatMs(prediction.cost_ms, (k, a) => t(k, a)) })
    const extra: string[] = []
    if (prediction.inference.flow_applied) {
      extra.push(t('result.flowRemoved', { n: prediction.inference.flow_removed }))
      if (prediction.inference.count_check) extra.push(t('result.countCheck', { verdict: prediction.inference.count_check }))
    }
    if (prediction.flow_error) extra.push(t('result.flowFailed'))
    if (isCls) {
      const top = prediction.classifications[0]
      stats.push(`${name}\n${t('result.classified', {
        label: top?.label ?? '?',
        score: top ? `${(top.score * 100).toFixed(1)}%` : '',
      })}\n${cost}`)
    } else if (task === 'anomaly') {
      const sem = prediction.score_semantics ?? model.score_semantics
      const hasScore = prediction.image_score !== undefined
      const verdictTag = hasScore
        ? ((prediction.image_score as number) >= scoreThr ? t('result.anomalyNg') : t('result.anomalyOk'))
        : ''
      const line = hasScore
        ? `${t('result.imageScore', { name: sem.name, key: sem.key, score: (prediction.image_score as number).toFixed(2) })}  [${verdictTag}]`
        : t('result.noImageScore')
      stats.push(`${name}\n${line}\n${t('result.detectCount', { n: filtered.length })}${extra.join('')}\n${cost}`)
    } else if (task === 'ocr') {
      const recognized = filtered.map((d) => d.text).filter(Boolean).join(' ')
      const line = recognized
        ? t('result.ocrText', { text: recognized })
        : t('result.ocrEmpty')
      stats.push(`${name}\n${line}${extra.join('')}\n${cost}`)
    } else {
      const total = prediction.detections.length
      const count = classFilter !== null && total
        ? t('result.detectCountFiltered', { total, shown: filtered.length })
        : t('result.detectCount', { n: filtered.length })
      stats.push(`${name}\n${count}${extra.join('')}\n${cost}`)
    }
  } else if (!model) {
    stats.push(t('model.none'))
  } else if (!current) {
    stats.push(t('result.loadedHint'))
  }

  return (
    <div className="panel panel-grow" data-testid="result-panel">
      <div className="panel-title">{t('result.title')}</div>
      <pre className="result-stats" data-testid="result-stats">{stats.join('\n')}</pre>
      <div className="result-list" data-testid="result-list">
        {prediction && rows(prediction, {
          classes, task, filtered, showArea,
          sem: prediction.score_semantics ?? model?.score_semantics ?? { key: 'conf', name: '', range: [0, 1], higher: '' },
          t,
        }).map((row, i) => (
          <div key={i} className="result-row">
            <span className="class-dot" style={{ background: row.color }} />
            <span className="result-row-text">{row.text}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
