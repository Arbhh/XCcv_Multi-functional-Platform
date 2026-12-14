import { showBridgeError } from '../../bridge/errorHints'
import { useRef, useState } from 'react'
import { Alert, App as AntdApp, Button, Modal, Progress, Space, Table, Tag, Tooltip } from 'antd'
import { useTranslation } from 'react-i18next'
import { systemApi } from '../../bridge/api'
import { COMPARE_VERDICTS, type CompareRecord } from '../../bridge/contracts'
import { useBridgeEvent } from '../../bridge/react'
import { useReviewStore } from './useReviewStore'

const VERDICT_COLOR: Record<string, string> = {
  [COMPARE_VERDICTS.agree]: 'default',
  [COMPARE_VERDICTS.aBetter]: 'green',
  [COMPARE_VERDICTS.bBetter]: 'orange',
  [COMPARE_VERDICTS.unjudged]: 'blue',
}

function compareVerdictText(v: string, t: (k: string) => string): string {
  if (v === COMPARE_VERDICTS.agree) return t('compare.agree')
  if (v === COMPARE_VERDICTS.aBetter) return `A ${t('compare.better')}`
  if (v === COMPARE_VERDICTS.bBetter) return `B ${t('compare.better')}`
  if (v === COMPARE_VERDICTS.unjudged) return t('compare.unjudged')
  return v
}

interface Props {
  open: boolean
  onClose: () => void
}

/** 模型 A/B 比对（对齐桌面端「模型 A/B 比对…」）：B 权重对同一数据集
 * 复推一次，与 A（当前复盘）逐图优势分——有 GT 比命中−误检，OK 图比误检；
 * 结论随批量落盘「检出结果/比对.json」，同参数重开免重推。 */
export default function ComparePanel({ open, onClose }: Props) {
  const { t } = useTranslation('testing')
  const { message } = AntdApp.useApp()
  const detail = useReviewStore((s) => s.detail)
  const summary = useReviewStore((s) => s.summary)
  const comparing = useReviewStore((s) => s.comparing)
  const progress = useReviewStore((s) => s.compareProgress)
  const compare = useReviewStore((s) => s.compare)
  const startCompare = useReviewStore((s) => s.startCompare)
  const [weightsB, setWeightsB] = useState('')
  const busyRef = useRef(false)

  useBridgeEvent('review.compare_progress', (d) =>
    useReviewStore.getState().setCompareProgress(d.done, d.total, d.name))
  useBridgeEvent('review.compare_done', (d) => {
    useReviewStore.getState().setCompareDone({
      summary: d.summary, records: d.records ?? [],
      model_a: d.model_a, model_b: d.model_b, path: d.path,
    })
    void message.success(t('compare.done'))
  })
  useBridgeEvent('review.compare_failed', (d) => {
    useReviewStore.getState().setCompareFailed(d.message)
    void message.error(d.message)
  })

  const browse = async () => {
    try {
      const r = await systemApi.pickFile('weights', weightsB || undefined)
      if (r.path) setWeightsB(r.path)
    } catch (err) {
      showBridgeError(err)
    }
  }

  const run = async () => {
    if (busyRef.current) return
    if (!weightsB) {
      void message.info(t('compare.pickB'))
      return
    }
    busyRef.current = true
    try {
      const reply = await startCompare(weightsB)
      if (reply === 'cached') {
        // 缓存命中：store 已存完整比对（表格由 compare 状态渲染）
      }
    } catch {
      // 失败提示已由 store/message 承担
    } finally {
      busyRef.current = false
    }
  }

  const counts = compare?.summary.counts

  return (
    <Modal
      open={open}
      /* forceRender：portal 与样式表随页面启动就位（83 打开期样式未就绪会闪现一帧） */
      forceRender
      title={t('compare.title')}
      onCancel={onClose}
      width={980}
      footer={
        <Space>
          {compare && (
            <Button onClick={() => void systemApi.revealPath(compare.path).catch(() => undefined)}>
              {t('compare.openLocation')}
            </Button>
          )}
          <Button onClick={onClose}>{t('common:action.close', { ns: 'common' })}</Button>
        </Space>
      }
    >
      <Space wrap className="compare-controls">
        <Button onClick={() => void browse()}>{t('compare.pickB')}</Button>
        <span className="compare-b-path" title={weightsB}>{weightsB ? weightsB.replace(/\\/g, '/').split('/').pop() : t('compare.noB')}</span>
        <Button type="primary" loading={comparing} disabled={!summary} onClick={() => void run()}>
          {t('compare.start')}
        </Button>
        <span className="panel-hint">
          {t('compare.aHint', { a: summary?.weights_name ?? '—', images: summary?.images ?? 0 })}
        </span>
      </Space>
      {comparing && (
        <div className="review-progress" data-testid="compare-progress">
          <Progress percent={progress.total ? Math.round((progress.done / progress.total) * 100) : 0} size="small" status="active" showInfo={false} />
          <span>{t('review.progress', { done: progress.done, total: progress.total })} {progress.name}</span>
        </div>
      )}
      {compare && counts && (
        <>
          <div className="compare-summary">
            <Tag bordered={false} color="green">A {t('compare.better')} {counts.A优 ?? 0}</Tag>
            <Tag bordered={false}>{t('compare.agree')} {counts.一致 ?? 0}</Tag>
            <Tag bordered={false} color="orange">B {t('compare.better')} {counts.B优 ?? 0}</Tag>
            <Tag bordered={false} color="blue">{t('compare.unjudged')} {counts.未评估 ?? 0}</Tag>
            <span className="panel-hint">{t('compare.models', { a: compare.model_a, b: compare.model_b })}</span>
          </div>
          <Table
            size="small"
            rowKey="path"
            dataSource={compare.records}
            pagination={{ pageSize: 12, showSizeChanger: false }}
            scroll={{ y: 380 }}
            columns={[
              { title: t('verdict.file'), dataIndex: 'file', ellipsis: true },
              { title: t('verdict.suggested'), dataIndex: 'verdict', width: 90,
                render: (v: string) => <Tag bordered={false} color={VERDICT_COLOR[v]}>{compareVerdictText(v, t)}</Tag> },
              { title: 'GT', dataIndex: 'gt', width: 60, align: 'right' },
              { title: t('compare.aHit'), width: 130, align: 'right',
                render: (_: unknown, r: CompareRecord) => `${r.a.hit} / ${r.a.fp}` },
              { title: t('compare.bHit'), width: 130, align: 'right',
                render: (_: unknown, r: CompareRecord) => `${r.b.hit} / ${r.b.fp}` },
            ]}
          />
          <Alert className="testing-notice" type="info" showIcon message={t('compare.savedTo', { path: compare.path })} />
        </>
      )}
      {!compare && !comparing && (
        <Tooltip title={t('compare.ruleTip')}>
          <Alert className="testing-notice" type="info" showIcon message={t('compare.rule')} />
        </Tooltip>
      )}
      {!detail && <Alert className="testing-notice" type="warning" showIcon message={t('compare.noProject')} />}
    </Modal>
  )
}
