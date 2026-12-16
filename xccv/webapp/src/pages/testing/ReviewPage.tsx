import { showBridgeError } from '../../bridge/errorHints'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Alert, App as AntdApp, Button, Input, InputNumber, Modal, Progress, Select, Tooltip } from 'antd'
import { useTranslation } from 'react-i18next'
import { useBridgeEvent, useBridgeReadyEffect } from '../../bridge/react'
import { systemApi, type DimThresholds } from '../../bridge/api'
import { VERDICTS, type GroupEntry, type VerdictStatus } from '../../bridge/contracts'
import type { TestingT } from '../../i18n'
import { REVIEW_COLORS } from '../../lib/format'
import { p } from '../../lib/punct'
import SegTabs from '../../app/SegTabs'
import ThresholdPanel from './ThresholdPanel'
import ResultViewModal from './ResultViewModal'
import ThumbGrid, { type ThumbItem } from './ThumbGrid'
import VerdictPanel, { type VerdictRow } from './VerdictPanel'
import ComparePanel from './ComparePanel'
import { enabledThresholds, useReviewStore, type Scope } from './useReviewStore'

const REGROUP_DEBOUNCE_MS = 150

/**
 * 项目复盘页：选项目与训练记录 → 对数据集批量推理一次 → 按维度阈值
 * 分组（正确/漏检/过检；未评估按 OK/NG）。拖阈值只重算不重推理。
 */
export default function ReviewPage() {
  const { t } = useTranslation('testing')
  const { message } = AntdApp.useApp()
  const projects = useReviewStore((s) => s.projects)
  const project = useReviewStore((s) => s.project)
  const detail = useReviewStore((s) => s.detail)
  const run = useReviewStore((s) => s.run)
  const dataset = useReviewStore((s) => s.dataset)
  const conf = useReviewStore((s) => s.conf)
  const iou = useReviewStore((s) => s.iou)
  const running = useReviewStore((s) => s.running)
  const progress = useReviewStore((s) => s.progress)
  const summary = useReviewStore((s) => s.summary)
  const dimState = useReviewStore((s) => s.dimState)
  const currentDim = useReviewStore((s) => s.currentDim)
  const scope = useReviewStore((s) => s.scope)
  const groups = useReviewStore((s) => s.groups)
  const notice = useReviewStore((s) => s.message)
  // 复判快照订阅（评审缺陷②）：复判面板「已标记」列与缩略徽章同源实时——
  // 此前 useMemo 内 getState 读取，右键标记后表格列不刷新
  const verdicts = useReviewStore((s) => s.verdicts)
  const [hint, setHint] = useState('')
  const [viewer, setViewer] = useState<{ path: string; thresholds: DimThresholds } | null>(null)
  const [verdictOpen, setVerdictOpen] = useState(false)
  const [compareOpen, setCompareOpen] = useState(false)
  // 主动学习闭环：漏检/过检组整组回流（台账防重复；成功后打开待标注目录
  // 作为标注修正入口）
  const [reflowAsk, setReflowAsk] = useState<{ status: string; label: string; paths: string[] } | null>(null)

  // 桥就绪后初始化（握手期挂载时首轮 loadProjects/restore 全失败——
  // 桥自愈重连后必须重跑，否则项目/记录空、按钮永灰、"桥未连接"残留；
  // 重初始化同时清掉断线期残留的错误提示）
  useBridgeReadyEffect(() => {
    useReviewStore.getState().setMessage(null)
    void useReviewStore.getState().loadProjects()
    void useReviewStore.getState().restore()
  })

  // 复盘完成/状态恢复后拉取复判快照（徽章与面板数据源）
  useEffect(() => {
    if (summary) void useReviewStore.getState().loadVerdicts()
  }, [summary])

  useBridgeEvent('review.verdicts_changed', (snap) => {
    useReviewStore.getState().applyVerdictSnapshot({
      review_path: snap.review_path, by_path: snap.by_path, stats: snap.stats,
    })
  })

  useBridgeEvent('review.progress', (d) => useReviewStore.getState().setProgress(d.done, d.total, d.name))
  useBridgeEvent('review.done', (d) => {
    // 先回正按钮再恢复数据：done 事件与子进程退出之间存在秒级窗口，
    // restore 经 state() 查询的 running 可能仍是 True（后端已同步摘除作业，
    // 此处兜底防按钮卡在加载态）
    useReviewStore.getState().setRunning(false)
    void useReviewStore.getState().restore()
    const extra = d.gt_skipped_shapes ? ` ${t('review.skipped', { n: d.gt_skipped_shapes })}` : ''
    setHint(`${t('review.doneLine', { images: d.images, detections: d.detections })}${p('semiSep')}${t('review.adjustHint')}${p('period')}${extra}`)
    void message.success(t('review.done'))
  })
  useBridgeEvent('review.failed', (d) => {
    useReviewStore.getState().setRunning(false)
    useReviewStore.getState().setMessage({ kind: 'error', text: t('review.failed', { message: d.message }) })
  })
  useBridgeEvent('review.cancelled', () => {
    useReviewStore.getState().setRunning(false)
    useReviewStore.getState().setMessage({ kind: 'info', text: t('review.cancelled') })
  })

  // 阈值或范围变化 → 防抖后重新分组并刷新指标；维度/范围/数据变化 → 重取曲线
  const thresholdsKey = JSON.stringify(dimState)
  const hasSummary = !!summary
  useEffect(() => {
    if (!hasSummary) return
    const timer = window.setTimeout(() => {
      void useReviewStore.getState().refreshGroups()
      void useReviewStore.getState().refreshMetrics()
    }, REGROUP_DEBOUNCE_MS)
    return () => window.clearTimeout(timer)
  }, [hasSummary, thresholdsKey, scope, summary])
  useEffect(() => {
    if (!hasSummary) return
    void useReviewStore.getState().refreshSweep()
  }, [hasSummary, thresholdsKey, currentDim, scope, summary])

  // 开跑前回退取所选项目的任务类型（此前恒落 detection，导致异常/分类/OCR
  // 项目在开始复盘前误显检测 conf/IOU 表单项）
  const mode = summary?.task ?? detail?.project.task ?? 'detection'
  const isCls = mode === 'classification'
  const isAnom = mode === 'anomaly'
  const isOcr = mode === 'ocr'

  const start = async () => {
    const st = useReviewStore.getState()
    if (st.running) {
      void message.info(t('review.runningNow'))
      return
    }
    if (!st.detail || !st.run) {
      setHint(t('review.noRunWithHint'))
      return
    }
    const rec = st.detail.runs.find((r) => r.run_dir === st.run)
    if (!rec?.has_best) {
      setHint(t('review.noBest'))
      return
    }
    if (!st.dataset) return
    setHint(t('review.reviewing', { name: st.run.replace(/[\\/]+$/, '').split(/[\\/]/).pop() ?? st.run }))
    await st.start({
      weights: `${st.run.replace(/[\\/]+$/, '')}/best.pt`,
      dataset_dir: st.dataset.trim(),
      project_dir: st.detail.project.model_dir,
    })
  }

  const browseDataset = async () => {
    try {
      const r = await systemApi.pickDir(useReviewStore.getState().dataset || undefined)
      if (r.path) useReviewStore.getState().setDataset(r.path)
    } catch (err) {
      showBridgeError(err)
    }
  }

  const counts = groups?.counts
  const statsLine = !summary
    ? t('review.statsIdle')
    : !counts
      ? '…'
      : scope === 'unjudged'
        ? `OK ${counts.ok} · NG ${counts.ng}${p('paren', { text: t('review.statsNoGt') })}`
        : `${t('review.statsCorrect')} ${counts.correct} · ${t('review.statsMissed')} ${counts.missed} · ` +
          `${isCls ? t('review.groupWrong') : t('review.groupOver')} ${counts.over}` +
          (counts.unjudged ? ` · ${t('review.statsUnjudged')} ${counts.unjudged}${p('paren', { text: t('review.statsNoGt') })}` : '')

  // 稳定回调（useCallback）：弹窗开关等整页重渲染不得让 ThumbGrid 的 memo
  // 回调换身份会让浅比较整组失效
  const openViewer = useCallback((path: string) => {
    setViewer({ path, thresholds: enabledThresholds(useReviewStore.getState().dimState) })
  }, [])

  // 分组缩略数据（useMemo）：数组身份稳定是 ThumbGrid memo 生效的前提
  const buckets = groups?.buckets ?? EMPTY_BUCKETS
  const itemsFor = useMemo(() => ({
    correct: toItems(buckets.correct ?? [], mode, t),
    missed: toItems(buckets.missed ?? [], mode, t),
    over: toItems(buckets.over ?? [], mode, t),
    ok: toItems(buckets.ok ?? [], mode, t),
    ng: toItems(buckets.ng ?? [], mode, t),
  }), [buckets, mode, t])

  // 缩略右键/快捷动作：复判标记、单图回流、打开所在位置、系统看图、打开单图结果
  const onContextAction = useCallback(
    (action: 'mark' | 'reflow' | 'reveal' | 'sysview' | 'open', path: string, status?: VerdictStatus) => {
    if (action === 'open') {
      openViewer(path)
      return
    }
    if (action === 'sysview') {
      void systemApi.openPath(path)
        .then((r) => { if (!r.opened) void message.error(t('resultView.openFailed', { error: r.error ?? '' })) })
        .catch((err: unknown) => showBridgeError(err))
      return
    }
    if (action === 'reveal') {
      void systemApi.revealPath(path).catch((err: unknown) => showBridgeError(err))
      return
    }
    const st = useReviewStore.getState()
    if (action === 'mark' && status) {
      void st.markVerdict(path, status).then(() => message.success(t('verdict.marked', { status })))
        .catch((err: Error) => showBridgeError(err))
      return
    }
    if (action === 'reflow') {
      void st.reflow([path]).then((r) => message.success(t('verdict.reflowDone', { copied: r.copied, dst: r.dst_dir })))
        .catch((err: Error) => showBridgeError(err))
    }
    },
    [openViewer, t, message],
  )

  // 整组回流（漏检/过检组头部动作）：确认后走 review.reflow（sha1 台账
  // 防重复 + 批次记录）；有实际回流时自动打开「待标注」目录供修正标注
  const askGroupReflow = useCallback((status: string, label: string, items: ThumbItem[]) => {
    const paths = items.map((i) => i.path)
    if (paths.length) setReflowAsk({ status, label, paths })
  }, [])
  const doGroupReflow = async () => {
    const ask = reflowAsk
    if (!ask) return
    setReflowAsk(null)
    try {
      const r = await useReviewStore.getState().reflow(ask.paths, ask.status)
      if (r.copied > 0) void systemApi.openPath(r.dst_dir).catch(() => undefined)
      void message.success(t('verdict.reflowBatchDone', {
        copied: r.copied, skipped: r.skipped?.length ?? 0, batch: r.batch || '—',
      }))
    } catch (err) {
      showBridgeError(err)
    }
  }
  const missedExtra = useMemo(() => (
    <Button size="small" data-testid="reflow-missed"
      onClick={() => askGroupReflow(VERDICTS.missed, t('review.groupMissed'), itemsFor.missed)}>
      {t('review.reflowGroupBtn')}
    </Button>
  ), [askGroupReflow, itemsFor.missed, t])
  const overExtra = useMemo(() => (
    <Button size="small" data-testid="reflow-over"
      onClick={() => askGroupReflow(VERDICTS.over, t('review.groupOver'), itemsFor.over)}>
      {t('review.reflowGroupBtn')}
    </Button>
  ), [askGroupReflow, itemsFor.over, t])

  // 复判面板行：当前分组全量（建议状态=GT 匹配口径，与桌面端同）；
  // marked 走订阅的 verdicts：右键标记后表格列与缩略徽章同帧刷新
  const verdictRows: VerdictRow[] = useMemo(() => {
    const all = [...buckets.correct ?? [], ...buckets.missed ?? [], ...buckets.over ?? [], ...buckets.ok ?? [], ...buckets.ng ?? []]
    return all.map((e) => ({
      path: e.path,
      file: e.file,
      detections: Math.max(0, (e.gt ?? 0) - (e.missed ?? 0)) + (e.fp ?? 0),
      gt: e.gt,
      missed: e.missed,
      fp: e.fp,
      suggested: verdictOf(e),
      marked: verdicts?.by_path[e.path]?.status ?? null,
    }))
  }, [buckets, verdicts])

  return (
    <div className="review-page">
      <aside className="review-left">
        <div className="panel" data-testid="review-form">
          <div className="panel-title">{t('review.title')}</div>
          <div className="form-grid">
            <label>{t('review.project')}</label>
            <Select
              aria-label={t('review.project')}
              value={project || undefined}
              options={projects.map((p) => ({ value: p.name, label: p.name }))}
              onChange={(v) => void useReviewStore.getState().selectProject(v)}
              popupMatchSelectWidth={false}
            />
            <label>{t('review.run')}</label>
            <Select
              aria-label={t('review.run')}
              value={run || undefined}
              placeholder={t('review.noRun')}
              options={(detail?.runs ?? []).map((r) => ({
                value: r.run_dir,
                label: `${r.name}${p('paren', { text: r.status_text })}`,
              }))}
              onChange={(v) => useReviewStore.getState().setRun(v)}
              popupMatchSelectWidth={false}
            />
            <label>{t('review.dataset')}</label>
            <Input
              aria-label={t('review.dataset')}
              value={dataset}
              readOnly
              suffix={<Button size="small" type="link" onClick={() => void browseDataset()}>{t('review.browse')}</Button>}
            />
            <Tooltip title={isAnom ? t('review.confTipAnom') : isCls ? t('review.confTipCls') : t('review.confTip')}>
              <label>{isAnom ? t('review.thrConf') : t('review.conf')}</label>
            </Tooltip>
            <InputNumber
              aria-label={t('review.conf')}
              min={0.01}
              max={1}
              step={0.05}
              value={conf}
              onChange={(v) => typeof v === 'number' && useReviewStore.getState().setParams({ conf: v })}
            />
            {!isAnom && !isCls && !isOcr && (
              <>
                <label>{t('review.iou')}</label>
                <InputNumber
                  aria-label={t('review.iou')}
                  min={0.05}
                  max={0.9}
                  step={0.05}
                  value={iou}
                  onChange={(v) => typeof v === 'number' && useReviewStore.getState().setParams({ iou: v })}
                />
              </>
            )}
          </div>
          <Button
            type="primary"
            block
            loading={running}
            disabled={!run || !detail?.runs.some((r) => r.run_dir === run && r.has_best)}
            onClick={() => void start()}
            data-testid="review-start"
          >
            {t('review.start')}
          </Button>
          <div className="panel-hint" data-testid="review-hint">{hint || t('review.browseTip')}</div>
        </div>
        <ThresholdPanel />
        <div className="review-actions">
          <Button block disabled={!summary}
            onClick={() => { console.warn('[ui-debug] verdict panel btn'); setVerdictOpen(true) }}>
            {t('review.openVerdict')}
          </Button>
          <Button block disabled={!summary}
            onClick={() => { console.warn('[ui-debug] compare panel btn'); setCompareOpen(true) }}>
            {t('review.openCompare')}
          </Button>
        </div>
      </aside>
      <section className="review-right">
        <div className="review-scope">
          <SegTabs
            value={scope}
            onChange={(v) => useReviewStore.getState().setScope(v as Scope)}
            options={[
              { label: t('review.scopeEvaluated'), value: 'evaluated' },
              { label: t('review.scopeUnjudged'), value: 'unjudged' },
            ]}
          />
          {summary && (
            <span className="panel-hint" data-testid="review-summary">
              {summary.weights_name} · {t('input.count', { n: summary.images })} · {t('review.detections', { n: summary.detections })}
            </span>
          )}
        </div>
        {running && (
          <div className="review-progress" data-testid="review-progress">
            <Progress percent={progress.total ? Math.round((progress.done / progress.total) * 100) : 0} size="small" status="active" showInfo={false} />
            <span>{t('review.progress', { done: progress.done, total: progress.total })} {progress.name}</span>
            <Button size="small" onClick={() => void useReviewStore.getState().cancel()}>{t('batch.cancel')}</Button>
          </div>
        )}
        {notice && (
          <Alert
            className="testing-notice"
            type={notice.kind === 'error' ? 'error' : notice.kind === 'success' ? 'success' : notice.kind === 'warn' ? 'warning' : 'info'}
            showIcon
            closable
            onClose={() => useReviewStore.getState().setMessage(null)}
            message={notice.text}
          />
        )}
        {summary && !summary.gt_available && (
          <Alert className="testing-notice" type="warning" showIcon message={t('threshold.noGt')} />
        )}
        <div className="review-groups">
          {scope === 'unjudged' ? (
            <>
              <ThumbGrid testId="group-ok" title={t('review.groupOk')} count={counts?.ok ?? 0} color={REVIEW_COLORS.ok}
                items={itemsFor.ok} onOpen={openViewer} onContextAction={onContextAction} />
              <Tooltip title={t('review.ngTip')}>
                <div>
                  <ThumbGrid testId="group-ng" title={t('review.groupNg')} count={counts?.ng ?? 0} color={REVIEW_COLORS.ng}
                    items={itemsFor.ng} onOpen={openViewer} onContextAction={onContextAction} />
                </div>
              </Tooltip>
            </>
          ) : (
            <>
              <ThumbGrid testId="group-correct" title={t('review.groupCorrect')} count={counts?.correct ?? 0} color={REVIEW_COLORS.correct}
                items={itemsFor.correct} onOpen={openViewer} onContextAction={onContextAction} />
              {!isCls && (
                <ThumbGrid testId="group-missed" title={t('review.groupMissed')} count={counts?.missed ?? 0} color={REVIEW_COLORS.missed}
                  items={itemsFor.missed} onOpen={openViewer} onContextAction={onContextAction} extra={missedExtra} />
              )}
              <ThumbGrid testId="group-over" title={isCls ? t('review.groupWrong') : t('review.groupOver')} count={counts?.over ?? 0} color={REVIEW_COLORS.over}
                items={itemsFor.over} onOpen={openViewer} onContextAction={onContextAction} extra={overExtra} />
            </>
          )}
        </div>
        <div className="review-stats" data-testid="review-stats">
          {statsLine}
          {summary && ` ${t('review.ctxHint')}`}
        </div>
      </section>
      <VerdictPanel
        open={verdictOpen}
        rows={verdictRows}
        onClose={() => setVerdictOpen(false)}
        onChanged={() => {
          void useReviewStore.getState().refreshGroups()
          void useReviewStore.getState().refreshMetrics()
        }}
      />
      <ComparePanel open={compareOpen} onClose={() => setCompareOpen(false)} />
      {/* 整组回流确认（受控 Modal） */}
      <Modal open={reflowAsk !== null} title={t('review.reflowConfirmTitle')}
        okText={t('common:action.ok')} cancelText={t('common:action.cancel')}
        onOk={() => void doGroupReflow()} onCancel={() => setReflowAsk(null)}>
        {reflowAsk && t('review.reflowConfirmText', { n: reflowAsk.paths.length, group: reflowAsk.label })}
      </Modal>
      <ResultViewModal
        path={viewer?.path ?? null}
        thresholds={viewer?.thresholds ?? {}}
        mode={mode}
        onClose={() => setViewer(null)}
      />
    </div>
  )
}

function toItems(entries: GroupEntry[], mode: string, t: TestingT): ThumbItem[] {
  return entries.map((e) => {
    const badges: string[] = []
    if (e.missed) badges.push(t('review.badgeMiss', { n: e.missed }))
    if (e.fp) badges.push(mode === 'classification' ? t('review.badgeWrong', { n: e.fp }) : t('review.badgeOver', { n: e.fp }))
    if (e.is_ok && e.fp_ok) badges.push(t('review.badgeOkFp', { n: e.fp_ok }))
    const tips = [e.path]
    if (badges.length) tips.push(badges.join(' '))
    if (e.is_ok) tips.push(t('review.tipOk'))
    if (e.unjudged) tips.push(t('review.tipUnjudged'))
    return { path: e.path, file: e.file, badges, tips }
  })
}

/** 空分组占位（模块级常量：identity 稳定，groups 未就绪时不破坏下游 memo） */
const EMPTY_BUCKETS: Record<string, GroupEntry[]> = {}

/** GT 匹配口径的建议复判状态（纯函数，与桌面端同源语义；值=契约值，
 * 展示文案经 verdict.label.* 映射） */
function verdictOf(e: GroupEntry): VerdictStatus {
  if (e.gt === null || e.gt === undefined) return VERDICTS.unjudged
  if ((e.missed ?? 0) > 0) return VERDICTS.missed
  if ((e.fp ?? 0) > 0) return VERDICTS.over
  return VERDICTS.ok
}
