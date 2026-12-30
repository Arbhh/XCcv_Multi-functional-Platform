import { showBridgeError } from '../../bridge/errorHints'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { App as AntdApp, Button, Modal, Table } from 'antd'
import { FolderOpenOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import { compareApi, systemApi, trainingApi } from '../../bridge/api'
import { p } from '../../lib/punct'
import { useBridgeReadyEffect } from '../../bridge/react'
import type { RunInfo, TrainingHistory } from '../../bridge/contracts'
import { taskLabelText } from '../../bridge/modelLabels'
import TrainingChart, { type CurveSeries } from './TrainingChart'
import SeriesPicker, { catalogLabel } from './SeriesPicker'
import EChart, { ratioHeight } from './EChart'
import { relativeTime } from './relativeTime'
import type { TrainingT } from '../../i18n'
import { CompareView } from '../grid/CompareView'
import { useTrainingStore } from './useTrainingStore'

const STATUS_COLOR: Record<string, string> = {
  completed: '#2e8b57', running: '#11809c', interrupted: '#e8853d',
  failed: '#e45756', unknown: '#64748b',
}

/** 秒 → 「X分Y秒」（Qt format_duration 同口径；列表时长展示用；文案走 i18n） */
function fmtDuration(sec: number, t: TrainingT): string {
  if (!Number.isFinite(sec) || sec < 0) return '—'
  const m = Math.floor(sec / 60)
  const s = Math.round(sec % 60)
  return m > 0 ? t('run.durMinSec', { m, s }) : t('run.durSec', { s })
}

/** 曲线元素目录（对齐 Qt 优先级全集：损失两线 + 评估指标八键；下拉框
 * 选项与图例同源走 i18n，颜色按目录序稳定——增删元素颜色不跳变）。 */
const LOSS_CATALOG: { key: string; labelKey: string }[] = [
  { key: 'train_loss', labelKey: 'series.trainLoss' },
  { key: 'val_loss', labelKey: 'series.valLoss' },
]

const METRIC_CATALOG: { key: string; labelKey: string }[] = [
  { key: 'val_top1', labelKey: 'series.top1' },
  { key: 'auroc', labelKey: 'series.auroc' },
  { key: 'exact_match', labelKey: 'series.exactMatch' },
  { key: 'map_loose', labelKey: 'series.map' },
  { key: 'mar_loose', labelKey: 'series.mar' },
  { key: 'map50', labelKey: 'series.map50' },
  { key: 'map50_95', labelKey: 'series.map50_95' },
  { key: 'precision', labelKey: 'series.precision' },
  { key: 'recall', labelKey: 'series.recall' },
]

const CURVE_COLORS = ['#4c8bf5', '#f58518', '#2e8b57', '#b279a2', '#8e6fc0', '#c9a227', '#11809c', '#e45756']

/** 缺省显示口径（Qt _metric_series 优先级：按可用键取第一组）。 */
const METRIC_PRIORITY_KEYS: string[][] = [
  ['val_top1'],
  ['auroc'],
  ['exact_match'],
  ['map_loose', 'mar_loose'],
  ['map50', 'recall'],
]

/** 从逐轮数据构建曲线（keys 有序；颜色按所选顺序排列——首线蓝、次线橙，
 * 与既往口径一致）。 */
function buildSeries(
  history: Record<string, number>[], keys: string[],
  catalog: { key: string; labelKey: string }[],
  labelOf: (labelKey: string) => string,
): CurveSeries[] {
  return keys
    .filter((k) => history.some((h) => typeof h[k] === 'number'))
    .map((k, si) => ({
      key: k, label: labelOf(catalogLabel(catalog, k)),
      color: CURVE_COLORS[si % CURVE_COLORS.length],
      values: history.map((h) => Number(h[k] ?? Number.NaN)),
    }))
}

/** 训练可视化页（对齐 Qt TrainPage/HistoryView：左侧训练记录——训练进行中
 * 本次记录置顶常驻（Qt _reload_history 的 live 条目）；右侧详情随所选记录
 * 切换，运行中仍可回看过往记录（Qt _show_run 的 live/历史分支）；进度条/
 * 时长只作用于所选记录）。 */
export default function TrainView() {
  const { t } = useTranslation('training')
  const { message } = AntdApp.useApp()
  const detail = useTrainingStore((s) => s.detail)
  const params = useTrainingStore((s) => s.params)
  const models = useTrainingStore((s) => s.models)
  const running = useTrainingStore((s) => s.running)
  const stopping = useTrainingStore((s) => s.stopping)
  const runDir = useTrainingStore((s) => s.runDir)
  const startAt = useTrainingStore((s) => s.startAt)
  const selectedProject = useTrainingStore((s) => s.selected ?? '')
  const epochs = useTrainingStore((s) => s.epochs)
  const lastStatus = useTrainingStore((s) => s.lastStatus)
  const batchLine = useTrainingStore((s) => s.batchLine)
  const stopTraining = useTrainingStore((s) => s.stopTraining)
  const restore = useTrainingStore((s) => s.restore)
  const openProject = useTrainingStore((s) => s.openProject)
  const [selRun, setSelRun] = useState<string>('')
  const [hist, setHist] = useState<TrainingHistory | null>(null)
  const [histDir, setHistDir] = useState<string>('')
  const [busy, setBusy] = useState(false)
  const [confirmDel, setConfirmDel] = useState(false)
  const [compareSel, setCompareSel] = useState<string[]>([])
  const [compareOpen, setCompareOpen] = useState(false)
  const [nowTs, setNowTs] = useState(Date.now())

  useBridgeReadyEffect(() => {
    void restore()
  })

  const runs = detail?.runs ?? []
  const live = running && Boolean(runDir)
  // 所选记录：点选优先；训练开始/恢复时选中本次训练（Qt _begin_training）
  const selectedDir = selRun || (live ? runDir : '')
  const isLiveSelected = Boolean(live && selectedDir === runDir)

  // 训练开始/恢复 → 列表选中置顶的本次训练条目
  useEffect(() => {
    if (running && runDir) setSelRun(runDir)
  }, [running, runDir])

  const histSeq = useRef(0)
  const openRun = useCallback(async (dir: string) => {
    setSelRun(dir)
    setHist(null)
    setHistDir('')
    if (live && dir === useTrainingStore.getState().runDir) return   // 实时记录走 store 数据
    const ticket = ++histSeq.current
    try {
      const h = await trainingApi.history(dir)
      if (ticket !== histSeq.current) return   // 已切换其他记录：丢弃迟到结果
      setHist(h)
      setHistDir(dir)
    } catch {
      // 进行中记录尚无 metrics.json：以实时状态渲染
    }
  }, [live])

  // 默认选中最新一条（对齐 Qt currentItemChanged 初选）
  useEffect(() => {
    if (!selectedDir && runs.length > 0) void openRun(runs[0].run_dir)
  }, [runs, selectedDir, openRun])

  /** 对比所选（Ctrl/⌘+点击勾选 2~3 条；对齐 Qt ExtendedSelection）。 */
  const toggleCompare = (dir: string, additive: boolean) => {
    setCompareSel((prev) => {
      if (!additive) return prev.includes(dir) ? [] : [dir]
      if (prev.includes(dir)) return prev.filter((d) => d !== dir)
      return [...prev, dir].slice(-3)
    })
  }

  const openCompare = async () => {
    if (compareSel.length < 2) return
    try {
      const r = await compareApi.openWindow(
        useTrainingStore.getState().selected ?? '', compareSel)
      if (r.opened) return
    } catch {
      // 浏览器态无宿主窗：走页内对比视图
    }
    setCompareOpen(true)
  }

  // 训练结束保持选中本次 run_dir（对齐 Qt _on_train_finished：重扫后选中不变）
  const wasRunning = useRef(false)
  useEffect(() => {
    if (wasRunning.current && !running && runDir) void openRun(runDir)
    wasRunning.current = running
  }, [running, runDir, openRun])

  const reloadRuns = useCallback(async () => {
    const name = useTrainingStore.getState().selected
    if (name) await openProject(name)
  }, [openProject])

  // 免训练范式判定：实时记录按当前参数所选模型；历史记录按该记录
  // config.model_name 回查（同项目同任务，模型表可命中）
  const trainModeOf = (name: unknown): string =>
    models.find((m) => m.name === String(name ?? ''))?.train_mode ?? 'epoch'
  const liveModel = useTrainingStore((s) => String(s.params.model_name ?? ''))
  const isFreeLive = trainModeOf(liveModel) === 'free'

  /** 所选记录的逐轮数据：实时记录 = 事件流累积；其余 = metrics.json 历史。 */
  const historyRows: Record<string, number>[] = isLiveSelected
    ? epochs.map((e) => ({ epoch: e.epoch, ...e.logs }))
    : (histDir === selectedDir ? hist?.history ?? [] : [])
  const isFreeSelected = isLiveSelected ? isFreeLive : trainModeOf(hist?.config?.model_name) === 'free'
  // 免训练范式的逐轮数据是单条阶段化记录（auroc），损失列是占位 0——不画损失
  const lossIsPlaceholder = isFreeSelected || !historyRows.some(
    (h) => Number(h.train_loss ?? 0) !== 0 || Number(h.val_loss ?? 0) !== 0)

  // 图表元素下拉框：可用集=该记录逐轮数据真实存在的键；
  // 缺省显示=Qt 优先级口径（损失全显；指标取首个可用优先组）。
  const availableLoss = useMemo(
    () => LOSS_CATALOG.filter((s) => historyRows.some((h) => typeof h[s.key] === 'number')).map((s) => s.key),
    [historyRows])
  const availableMetric = useMemo(
    () => METRIC_CATALOG.filter((s) => historyRows.some((h) => typeof h[s.key] === 'number')).map((s) => s.key),
    [historyRows])
  const metricDefault = useMemo(() => {
    for (const keys of METRIC_PRIORITY_KEYS) {
      const hit = keys.filter((k) => availableMetric.includes(k))
      if (hit.length) return hit
    }
    return availableMetric
  }, [availableMetric])
  const [lossSel, setLossSel] = useState<string[]>(LOSS_CATALOG.map((s) => s.key))
  const [metricSel, setMetricSel] = useState<string[] | null>(null)   // null=跟随缺省
  const lossSeries = useMemo(
    () => buildSeries(historyRows, lossSel, LOSS_CATALOG, (k) => t(k)),
    [historyRows, lossSel, t])
  const metricSeries = useMemo(
    () => buildSeries(historyRows, metricSel ?? metricDefault, METRIC_CATALOG, (k) => t(k)),
    [historyRows, metricSel, metricDefault, t])
  const xs = useMemo(
    () => historyRows.map((_, i) => i + 1), [historyRows])

  const planned = Number(params.epochs ?? 0)
  const doneEpochs = historyRows.length
  const selectedRec = runs.find((r) => r.run_dir === selectedDir)
  // 进度只描述所选记录：实时记录含轮内批次比例（Qt _update_overall_progress）；
  // 历史记录按完成轮次推算（Qt _update_progress）。
  // 免训练范式（free）单次建库：实时按阶段推进（阶段 1~3，引擎
  // on_train_progress 以 epoch=阶段 上报），历史记录建库即终态=100%。
  let frac: number
  if (isLiveSelected && isFreeLive) {
    const b = batchLine
    frac = b ? Math.min(1, ((Math.max(1, b.epoch) - 1) + (b.total ? b.batch / b.total : 1)) / 3) : 0
  } else if (isLiveSelected) {
    // 对齐 Qt history_view._update_overall_progress：权重下载/阶段消息
    // 的 status.frac 只用于阶段提示文本，不写进度条；进度只由轮次/批次决定。
    const b = batchLine
    const byEpoch = planned > 0 ? doneEpochs / planned : 0
    const byBatch = b && planned > 0
      ? ((Math.max(1, b.epoch) - 1) + (b.total ? b.batch / b.total : 1)) / planned
      : 0
    frac = Math.min(1, Math.max(byEpoch, byBatch))
  } else if (selectedRec) {
    frac = isFreeSelected
      ? (selectedRec.status === 'running' ? 0 : 1)
      : Math.min(1, (selectedRec.epochs_done || 0) / (selectedRec.epochs_planned || planned || 1))
  } else {
    frac = 0
  }
  const percent = Math.round(frac * 100)
  // 进度语义文案：free=阶段化（对齐 Qt「阶段 1 / 3 特征抽取与建库」）
  const stageNameKeys = ['run.stage1', 'run.stage2', 'run.stage3'] as const
  const progressText = isFreeSelected
    ? (isLiveSelected && batchLine
      ? t('run.stageN', {
        stage: Math.min(3, Math.max(1, batchLine.epoch)), name: t(stageNameKeys[Math.min(2, Math.max(0, batchLine.epoch - 1))]),
        batch: batchLine.batch, total: batchLine.total,
      })
      : t('run.stageDone'))
    : t('run.epochN', { done: doneEpochs, planned: planned || '—' })

  // 实时记录的时长每秒刷新（Qt _live_timer 只作用于所选实时记录）
  useEffect(() => {
    if (!isLiveSelected) return
    const timer = setInterval(() => setNowTs(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [isLiveSelected])

  const liveStartTs = isLiveSelected ? startAt : Number.NaN
  const startText = startAt ? new Date(startAt).toLocaleString() : '—'
  const liveDuration = Number.isFinite(liveStartTs) ? Math.max(0, (nowTs - liveStartTs) / 1000) : null

  const final = hist?.final ?? {}
  const meta = hist?.meta ?? {}
  const fmt = (v: unknown): string => (typeof v === 'number' ? v.toFixed(3) : String(v ?? '—'))
  // 终值指标按任务族取有值键：免训练范式（AUROC/AP/OK 误报）、分类
  // （Top-1/Top-5，引擎写在 metrics 顶层、桥已合并入 final）、OCR
  // （精确匹配率/CER/字符准确率）此前一律漏展（面板空白）
  const metricLine = !isLiveSelected && selectedDir ? [
    ...(isFreeSelected
      ? [['AUROC', final.auroc], ['AP', final.ap], [t('final.okFp'), final.ok_fp_rate]] as [string, unknown][] : []),
    ...(!isFreeSelected && final.final_val_top1 !== undefined
      ? [[t('final.top1'), final.final_val_top1], [t('final.bestTop1'), final.best_val_top1],
         [t('final.top5'), final.final_val_top5]] as [string, unknown][] : []),
    ...(final.exact_match !== undefined
      ? [[t('final.exact'), final.exact_match], [t('final.cer'), final.cer],
         [t('final.charAcc'), final.char_acc]] as [string, unknown][] : []),
    ['mAP', final.map_loose ?? final.map50], ['mAP@50', final.map50], ['mAP@50-95', final.map50_95],
    ['mAR', final.mar_loose], [t('series.precision'), final.precision], [t('series.recall'), final.recall],
  ].filter(([, v]) => typeof v === 'number')
    .map(([k, v]) => `${k}: ${fmt(v)}`).join('  |  ') : ''
  const metaLine = !isLiveSelected && Object.keys(meta).length
    ? [
        typeof meta.memory_patches === 'number' ? `${t('meta.memoryPatches')}: ${meta.memory_patches}` : '',
        typeof meta.memory_nodes === 'number' ? `${t('meta.memoryNodes')}: ${meta.memory_nodes}` : '',
        typeof meta.support_images === 'number' ? `${t('meta.supportImages')}: ${meta.support_images}` : '',
        typeof meta.train_ok_images === 'number' ? `${t('meta.trainOk')}: ${meta.train_ok_images}` : '',
        typeof meta.val_ng_images === 'number' ? `${t('meta.valNg')}: ${meta.val_ng_images}` : '',
        typeof meta.val_ok_images === 'number' ? `${t('meta.valOk')}: ${meta.val_ok_images}` : '',
        typeof meta.charset_size === 'number' ? `${t('meta.charset')}: ${meta.charset_size}` : '',
        meta.ok_source === 'all_images_fallback' ? t('meta.okFallback') : '',
      ].filter(Boolean).join('  |  ') : ''

  const statusHead = isLiveSelected
    ? (isFreeLive
      ? t('train.running')
      : doneEpochs > 0 ? t('run.liveEpoch', { epoch: epochs[epochs.length - 1]?.epoch ?? doneEpochs }) : t('train.running'))
    : selectedRec ? `${t('run.history')}${p('colon')}${selectedRec.status_text}` : t('run.history')

  const deleteRun = () => {
    // 受控 Modal（forceRender）：避免 modal.confirm 静态 portal 首帧闪现
    if (!selectedDir) return
    setConfirmDel(true)
  }

  const doDeleteRun = async () => {
    setBusy(true)
    try {
      await trainingApi.deleteRun(selectedDir)
      setSelRun(''); setHist(null); setHistDir('')
      setConfirmDel(false)
      await reloadRuns()
      void message.success(t('delRun.done'))
    } catch (e) {
      showBridgeError(e)
    } finally {
      setBusy(false)
    }
  }

  // 混淆矩阵 option（ECharts heatmap；行=真实、列=预测，含背景行列）
  const cm = hist?.confusion_matrix
  const cmClasses = hist?.classes ?? []
  const cmOption = useMemo(() => {
    if (!cm || cm.length === 0) return null
    const labels = [...cmClasses, ...(cm.length === cmClasses.length + 1 ? [t('cm.bg')] : [])]
    const data: [number, number, number][] = []
    let vMax = 1
    cm.forEach((row, i) => row.forEach((v, j) => {
      data.push([j, i, v]); if (v > vMax) vMax = v
    }))
    return {
      tooltip: { position: 'top' },
      grid: { left: 90, right: 60, top: 12, bottom: 70, containLabel: true },
      xAxis: { type: 'category', data: labels, name: t('cm.pred'), nameLocation: 'middle', nameGap: 34,
        axisLabel: { rotate: 45, fontSize: 11, color: '#25406b' } },
      yAxis: { type: 'category', data: labels, name: t('cm.real'), axisLabel: { fontSize: 11, color: '#25406b' } },
      visualMap: { min: 0, max: vMax, calculable: true, orient: 'vertical', right: 4, top: 'center', inRange: { color: ['#f0f6ff', '#0b3a7a'] } },
      series: [{ type: 'heatmap', data,
        label: { show: true, fontSize: 11, color: '#1a2a44' } }],
    }
  }, [cm, cmClasses, t])

  // 逐类表（对齐 Qt per_class_table 9 列；TP/FP/FN 由混淆矩阵对角推算）
  const perClassRows = useMemo(() => {
    if (!cm || cm.length === 0) return []
    const hasBg = cm.length === cmClasses.length + 1
    return cmClasses.map((cls, i) => {
      const tp = cm[i]?.[i] ?? 0
      const rowSum = cm[i]?.reduce((a, b) => a + b, 0) ?? 0
      const colSum = cm.map((r) => r[i] ?? 0).reduce((a, b) => a + b, 0)
      const bgRow = hasBg ? (cm[cm.length - 1]?.[i] ?? 0) : 0
      const pred = Math.max(0, rowSum - bgRow)
      const real = Math.max(0, colSum - bgRow)
      const fn = Math.max(0, real - tp)
      const fp = Math.max(0, pred - tp)
      const precision = tp + fp > 0 ? tp / (tp + fp) : null
      const recall = tp + fn > 0 ? tp / (tp + fn) : null
      const finalObj = hist?.final as Record<string, unknown> | undefined
      const perCls = finalObj?.per_class_ap50 as Record<string, unknown> | undefined
      const ap50 = perCls?.[cls] ?? finalObj?.[`ap50_${cls}`]
      return { cls, gt: real, det: pred, tp, fp, fn, precision, recall, ap50: typeof ap50 === 'number' ? ap50.toFixed(3) : '—' }
    })
  }, [cm, cmClasses, hist])

  // 列表条目：运行中本次训练置顶（Qt _reload_history 的 live 合成条目）
  const listItems: RunInfo[] = live
    ? [{
        name: t('train.running'), run_dir: runDir, status: 'running',
        status_text: t('train.statusRunning'),
        start_time: startAt ? startText : '', end_time: '', duration_sec: null,
        epochs_done: epochs.length, epochs_planned: planned,
        progress: percent, model_name: String(params.model_name ?? ''), has_best: false,
      },
       ...runs.filter((r) => r.run_dir !== runDir)]
    : runs

  const hoverTitle = useCallback(
    (epoch: number) => t('run.hoverEpoch', { epoch }),
    [t])

  return (
    <div className="train-page" data-testid="training-train">
      <aside className="run-panel">
        <div className="run-panel-title">{t('run.title')}</div>
        <Button size="small" block disabled={compareSel.length < 2}
          data-testid="compare-selected"
          onClick={() => void openCompare()}>
          {t('run.compare')}{compareSel.length ? p('paren', { text: String(compareSel.length) }) : ''}
        </Button>
        <div className="run-list" data-testid="run-list">
          {listItems.map((r: RunInfo) => {
            const color = STATUS_COLOR[r.status] ?? STATUS_COLOR.unknown
            const active = r.run_dir === selectedDir
            const inCompare = compareSel.includes(r.run_dir)
            return (
              <div key={r.run_dir} className={`run-item${active ? ' active' : ''}${inCompare ? ' compare-sel' : ''}`}
                style={{ color }}
                data-name={r.name}
                onClick={(e) => {
                  if (r.status !== 'running' && (e.ctrlKey || e.metaKey)) toggleCompare(r.run_dir, true)
                  else void openRun(r.run_dir)
                }}>
                <span className="run-dot" style={{ background: color }} />
                <div>
                  <div>{r.start_time || r.name}</div>
                  <div>{r.status_text} · {relativeTime(r.start_time, t)}  {r.model_name}</div>
                </div>
              </div>
            )
          })}
          {listItems.length === 0 && <div className="panel-hint">{t('run.empty')}</div>}
        </div>
      </aside>

      <div className="train-detail">
        <div className="train-detail-head">
          <b data-testid="train-status">{statusHead}</b>
          <span style={{ flex: 1 }} />
          {/* 免训练范式无轮次/无停止点：停止键置灰（Qt 同口径） */}
          <Button danger disabled={!running || stopping || (isLiveSelected && isFreeLive)}
            onClick={() => void stopTraining()} data-testid="training-stop">
            {stopping ? t('act.stopping') : t('act.stop')}
          </Button>
          <Button icon={<FolderOpenOutlined />} disabled={!selectedDir}
            onClick={() => void systemApi.openPath(selectedDir).catch(() => undefined)}>
            {t('run.openDir')}
          </Button>
        </div>

        <fieldset className="qt-group">
          <legend>{t('g.progress')}</legend>
          <div className="progress-meta">
            <span>{t('run.start')}: <b>{isLiveSelected ? startText : selectedRec?.start_time || '—'}</b></span>
            <span>{t('run.end')}: <b>{isLiveSelected ? '—' : selectedRec?.end_time || '—'}</b></span>
            <span>{t('run.duration')}: <b>{isLiveSelected
              ? (liveDuration !== null ? fmtDuration(liveDuration, t) : '—')
              : selectedRec?.duration_sec ? fmtDuration(selectedRec.duration_sec, t) : '—'}</b></span>
            {isLiveSelected && batchLine && (
              <span>{t('run.batchPos', { epoch: batchLine.epoch, batch: batchLine.batch, total: batchLine.total })}</span>
            )}
          </div>
          <div className="train-progress" data-testid="train-progress">
            <div className="progress-track"><div className="progress-chunk" style={{ width: `${percent}%` }} /></div>
            <span className="progress-text">{percent}%  {progressText}</span>
          </div>
          {isLiveSelected && lastStatus.text && (
            <div className="panel-hint" data-testid="training-phase-status">
              {lastStatus.text}{lastStatus.frac !== null && lastStatus.frac >= 0
                ? ` ${Math.round(Math.max(0, Math.min(1, lastStatus.frac)) * 100)}%` : ''}
            </div>
          )}
          {/* 停止反馈（Qt train_page.py：正在停止，当前轮结束后保存最优权重），
              结束后由完成/失败/已停止文案接管 */}
          {isLiveSelected && stopping && (
            <div className="panel-hint" data-testid="stopping-hint">{t('train.stopping')}</div>
          )}
        </fieldset>

        <fieldset className="qt-group" data-testid="train-curves">
          <legend>{t('g.curves')}</legend>
          <div className="panel-hint">
            {isFreeSelected ? t('run.metricHintFree') : t('run.metricHint')}
          </div>
          {/* 免训练范式无损失曲线（占位 0 不画）——提示文案接管（Qt 同口径） */}
          {availableLoss.length > 0 && !lossIsPlaceholder && (
            <SeriesPicker testId="loss-series-picker" label={t('run.filterMetrics')}
              catalog={LOSS_CATALOG} available={availableLoss}
              value={lossSel} onChange={setLossSel} />
          )}
          {lossSeries.length > 0 && !lossIsPlaceholder
            ? <TrainingChart key={`loss-${isLiveSelected ? 'live' : selectedDir}`}
                xs={xs} series={lossSeries} title={t('run.lossTitle')}
                xLabel={t('run.epochAxis')} tipTitle={hoverTitle} testId="loss-plot" />
            : <div className="panel-hint">
                {isFreeSelected ? t('run.noLossFree') : t('run.noLoss')}
              </div>}
          {availableMetric.length > 0 && (
            <SeriesPicker testId="metric-series-picker" label={t('run.filterMetrics')}
              catalog={METRIC_CATALOG} available={availableMetric}
              value={metricSel ?? metricDefault} onChange={setMetricSel} />
          )}
          {metricSeries.length > 0
            ? <TrainingChart key={`metric-${isLiveSelected ? 'live' : selectedDir}`}
                xs={xs} series={metricSeries} title={t('run.metricTitle')}
                xLabel={isFreeSelected ? t('run.stageAxis') : t('run.epochAxis')} yRange={[0, 1]}
                tipTitle={hoverTitle} testId="metric-plot" />
            : <div className="panel-hint">{t('run.noMetric')}</div>}
        </fieldset>

        {cmOption && (
          <fieldset className="qt-group" data-testid="confusion">
            <legend>{t('g.cm')}</legend>
            <EChart option={cmOption} height={ratioHeight} testId="cm-plot" />
            {perClassRows.length > 0 && (
              <Table size="small" rowKey="cls" pagination={false} dataSource={perClassRows}
                columns={[
                  { title: t('cm.colClass'), dataIndex: 'cls' },
                  { title: t('cm.colGt'), dataIndex: 'gt' },
                  { title: t('cm.colDet'), dataIndex: 'det' },
                  { title: 'TP', dataIndex: 'tp' }, { title: 'FP', dataIndex: 'fp' }, { title: 'FN', dataIndex: 'fn' },
                  { title: t('cm.colPrecision'), dataIndex: 'precision', render: (v: number | null) => v?.toFixed(3) ?? '—' },
                  { title: t('cm.colRecall'), dataIndex: 'recall', render: (v: number | null) => v?.toFixed(3) ?? '—' },
                  { title: 'AP@50', dataIndex: 'ap50' },
                ]} />
            )}
          </fieldset>
        )}

        <fieldset className="qt-group">
          <legend>{t('g.echo')}</legend>
          <EchoTable config={isLiveSelected ? { ...params, output_dir: runDir } : hist?.config ?? params}
            projectName={detail?.project.name ?? ''}
            free={isFreeSelected}
            taskLabel={taskLabelText(detail?.project.task, detail?.project.task_label)} />
          {metricLine && <div className="final-metrics" data-testid="final-metrics">{metricLine}</div>}
          {metaLine && <div className="panel-hint" data-testid="run-meta">{metaLine}</div>}
          {!isLiveSelected && hist?.loss_diagnosis && (
            <div className="panel-hint" data-testid="loss-diagnosis">{hist.loss_diagnosis}</div>
          )}
        </fieldset>

        <div className="train-actions end">
          <Button danger disabled={!selectedDir || isLiveSelected || busy} onClick={deleteRun} data-testid="delete-run">
            {t('delRun.btn')}
          </Button>
        </div>
      </div>

      <Modal
        open={confirmDel}
        title={t('delRun.title')}
        okText={t('delRun.ok')}
        okButtonProps={{ danger: true, loading: busy }}
        cancelText={t('delRun.cancel')}
        onCancel={() => setConfirmDel(false)}
        onOk={() => void doDeleteRun()}
        forceRender
      >
        {t('delRun.confirm')}
      </Modal>

      <Modal open={compareOpen} forceRender footer={null} width={1200}
        title={t('run.compare')} onCancel={() => setCompareOpen(false)}>
        <CompareView project={selectedProject} runDirs={compareSel} />
      </Modal>
    </div>
  )
}

/** 本次训练参数回显（对齐 Qt echo_form 键序与口径，含项目名称/任务类型/评估口径）。
 * 免训练范式（free）不回显轮次类参数（引擎不消费，回显即歧义）；
 * model_params 中的家族/范式参数（k_shot/aug_count 等）随在显式回显。 */
function EchoTable({ config, projectName, taskLabel, free }: {
  config: Record<string, unknown>; projectName: string; taskLabel?: string; free: boolean
}) {
  const { t } = useTranslation('training')
  const onOff = (v: unknown): string => (v ? t('echo.on') : t('echo.off'))
  const g = (k: string): string => {
    const v = config[k]
    if (typeof v === 'number') return String(v)
    if (typeof v === 'boolean') return onOff(v)
    if (v && typeof v === 'object') return JSON.stringify(v)
    return String(v ?? '—')
  }
  const tr = Number(config.train_ratio ?? 0)
  const vr = Number(config.val_ratio ?? 0)
  const scope = tr + vr > 1.001 ? t('echo.scopeOverlap')
    : vr <= 0 ? t('echo.scopeReuse') : t('echo.scopeIndependent')
  const list: [string, string][] = []
  const add = (k: string, v: string) => { list.push([k, v]) }
  add(t('echo.projectName'), projectName)
  add(t('echo.taskType'), taskLabel ?? '—')
  add(t('echo.model'), g('model_name'))
  if (!free) {
    add(t('echo.industrial'), onOff(config.industrial_opt))
    add(t('echo.freeze'), onOff(config.freeze_backbone))
    add(t('echo.rpn'), onOff(config.rpn_reduced))
    add(t('echo.maskLight'), onOff(config.mask_head_light))
    add(t('echo.slimHead'), onOff(config.slim_head))
    add(t('echo.anchor'), onOff(config.anchor_small))
    add(t('echo.p2'), onOff(config.p2_head))
    add(t('echo.amp'), onOff(config.use_amp))
    add(t('echo.tf32'), onOff(config.tf32))
    add(t('echo.epochWeights'), config.save_epoch_weights ? t('echo.epochOn') : t('echo.off'))
    add(t('echo.patience'), `${g('patience')} ${t('unit.epoch')}`)
  }
  if (config.k_shot !== undefined || config.aug_count !== undefined) {
    add(t('echo.kShot'), g('k_shot'))
    add(t('echo.augCount'), g('aug_count'))
  }
  if (config.tiling !== undefined && config.tiling) {
    add(t('echo.tiling'), t('echo.on'))
    add(t('echo.tileSize'), g('tile_size'))
    add(t('echo.trainInput'), g('train_input'))
  }
  add(t('echo.datasetDir'), g('dataset_dir'))
  add(t('echo.modelDir'), g('model_dir'))
  add(t('echo.outputDir'), String(config.output_dir ?? '—'))
  add(t('echo.trainRatio'), `${Math.round(tr * 100)}%`)
  add(t('echo.valRatio'), `${Math.round(vr * 100)}%`)
  add(t('echo.evalScope'), scope)
  add(t('echo.splitMode'), config.group_split ? t('echo.group') : t('echo.random'))
  if (!free) {
    add(t('echo.multiply'), `${g('multiply_factor')} ${t('unit.pass')}`)
    add(t('echo.negatives'), onOff(config.use_negatives))
  }
  add(t('echo.colorMode'), config.color_mode === 'gray' ? t('echo.gray') : t('echo.color'))
  add(t('echo.deterministic'), onOff(config.deterministic))
  add(t('echo.augment'), augmentText(config, t))
  if (!free) {
    add(t('echo.batch'), g('batch_size'))
    add(t('echo.epochs'), g('epochs'))
    add(t('echo.lr'), g('learning_rate'))
    add(t('echo.wd'), g('weight_decay'))
    add(t('echo.evalInterval'), `${t('echo.every')} ${g('eval_interval')} ${t('unit.epoch')}`)
  }
  add(t('echo.device'), g('device'))
  return (
    <div className="echo-table" data-testid="echo-table">
      {list.map(([k, v]) => (
        <div key={k} className="echo-row"><span className="k">{k}</span><span className="v">{v}</span></div>
      ))}
    </div>
  )
}

/** 增强策略回显（Qt echo_form 口径：算子名列表，未启用时占位；文案走 i18n） */
function augmentText(config: Record<string, unknown>, t: TrainingT): string {
  const ops = config.augment_ops as Record<string, unknown> | undefined
  if (!ops || typeof ops !== 'object' || Object.keys(ops).length === 0) return t('aug.off')
  return Object.keys(ops).join(p('listSep'))
}
