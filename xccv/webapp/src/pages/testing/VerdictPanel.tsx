import { showBridgeError } from '../../bridge/errorHints'
import { useEffect, useMemo, useState } from 'react'
import { Alert, App as AntdApp, Button, Modal, Space, Table, Tag } from 'antd'
import { useTranslation } from 'react-i18next'
import { systemApi } from '../../bridge/api'
import { VERDICTS, type VerdictStatus, type VerdictStatsEntry } from '../../bridge/contracts'
import { REVIEW_COLORS } from '../../lib/format'
import { p } from '../../lib/punct'
import { MARK_STATUSES, VERDICT_ORDER, verdictLabel } from './verdictLabels'
import { useReviewStore } from './useReviewStore'

export interface VerdictRow {
  path: string
  file: string
  detections: number
  gt: number | null
  missed: number | null
  fp: number | null
  suggested: VerdictStatus
  marked: VerdictStatus | null
}

interface Props {
  open: boolean
  rows: VerdictRow[]
  onClose: () => void
  /** 标记/回流变化后刷新分组（徽章即时反映） */
  onChanged: () => void
}

/** 批量结果复判与回流（对齐桌面端「复判与回流…」对话框）：四状态人工标记
 * 覆盖 GT 建议值，问题图一键回流到数据集「待标注」形成再训练闭环。 */
export default function VerdictPanel({ open, rows, onClose, onChanged }: Props) {
  const { t } = useTranslation('testing')
  const { message } = AntdApp.useApp()
  const verdicts = useReviewStore((s) => s.verdicts)
  const markVerdict = useReviewStore((s) => s.markVerdict)
  const reflow = useReviewStore((s) => s.reflow)
  const [selected, setSelected] = useState<React.Key[]>([])
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    if (open) void useReviewStore.getState().loadVerdicts()
  }, [open])

  const stats = useMemo(() => (
    VERDICT_ORDER.map((s) => ({
      key: s,
      entry: (verdicts?.stats ?? {})[s] as VerdictStatsEntry | undefined,
    }))
  ), [verdicts])

  const mark = async (status: VerdictStatus) => {
    if (!selected.length) {
      void message.info(t('verdict.pickFirst'))
      return
    }
    setBusy(true)
    try {
      for (const p of selected) await markVerdict(String(p), status)
      onChanged()
    } catch (err) {
      showBridgeError(err)
    } finally {
      setBusy(false)
    }
  }

  const doReflow = async () => {
    if (!selected.length) {
      void message.info(t('verdict.pickFirst'))
      return
    }
    setBusy(true)
    try {
      const r = await reflow(selected.map(String))
      const errTail = r.errors.length ? p('paren', { text: `${r.errors.length} ${t('verdict.failedUnit')}` }) : ''
      void message.success(t('verdict.reflowDone', { copied: r.copied, dst: r.dst_dir }) + errTail)
      onChanged()
    } catch (err) {
      showBridgeError(err)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Modal
      open={open}
      /* forceRender：portal 与样式表随页面启动就位——83 上打开时刻才注入的
         样式表解析滞后于首帧，弹窗会以自然态闪现一帧再淡入 */
      forceRender
      title={t('verdict.title')}
      onCancel={onClose}
      width={960}
      footer={
        <Space wrap>
          <Button danger onClick={() => void systemApi.revealPath(verdicts?.review_path ?? '').catch(() => undefined)}>
            {t('verdict.openLocation')}
          </Button>
          <Button onClick={onClose}>{t('common:action.close', { ns: 'common' })}</Button>
        </Space>
      }
    >
      <div className="verdict-stats">
        {stats.map(({ key, entry }) => (
          <Tag key={key} bordered={false} color={key === VERDICTS.ok ? 'green' : key === VERDICTS.missed ? 'red' : key === VERDICTS.over ? 'orange' : key === VERDICTS.unsure ? 'gold' : 'default'}>
            {verdictLabel(key, t)} {entry?.count ?? 0}{p('paren', { text: `${Math.round((entry?.rate ?? 0) * 1000) / 10}%` })}
          </Tag>
        ))}
      </div>
      <Space wrap className="verdict-actions">
        {MARK_STATUSES.map((s) => (
          <Button key={s} size="small" disabled={busy} onClick={() => void mark(s)}>
            {t(`verdict.mark.${s}`)}
          </Button>
        ))}
        <Button size="small" disabled={busy} onClick={() => void mark(VERDICTS.unjudged)}>{t('verdict.clear')}</Button>
        <Button size="small" type="primary" disabled={busy} onClick={() => void doReflow()}>
          {t('verdict.reflow')}
        </Button>
      </Space>
      <Table
        size="small"
        rowKey="path"
        dataSource={rows}
        rowSelection={{ selectedRowKeys: selected, onChange: (keys) => setSelected(keys) }}
        pagination={{ pageSize: 12, showSizeChanger: false }}
        scroll={{ y: 380 }}
        columns={[
          {
            title: t('verdict.file'), dataIndex: 'file', ellipsis: true,
            render: (v: string, r) => (
              <Button type="link" size="small" className="verdict-file-btn"
                onClick={() => void systemApi.revealPath(r.path).catch(() => undefined)} title={r.path}>
                {v}
              </Button>
            ),
          },
          { title: t('verdict.detections'), dataIndex: 'detections', width: 70, align: 'right' },
          { title: 'GT', dataIndex: 'gt', width: 60, align: 'right', render: (v: number | null) => v ?? '—' },
          { title: t('review.groupMissed'), dataIndex: 'missed', width: 70, align: 'right', render: (v: number | null) => v ?? '—' },
          { title: t('review.groupOver'), dataIndex: 'fp', width: 70, align: 'right', render: (v: number | null) => v ?? '—' },
          {
            title: t('verdict.suggested'), dataIndex: 'suggested', width: 80,
            render: (v: VerdictStatus) => (
              <span style={{ color: v === VERDICTS.missed ? REVIEW_COLORS.missed : v === VERDICTS.over ? REVIEW_COLORS.over : undefined }}>{verdictLabel(v, t)}</span>
            ),
          },
          {
            title: t('verdict.status'), dataIndex: 'marked', width: 90,
            render: (v: VerdictStatus | null, r) => (v ? verdictLabel(v, t) : (
              <span style={{ color: '#888' }}>{verdictLabel(r.suggested, t)}</span>
            )),
          },
        ]}
      />
      {!verdicts && <Alert type="info" showIcon message={t('verdict.loadingHint')} />}
    </Modal>
  )
}
