import { showBridgeError } from '../../bridge/errorHints'
import { useEffect, useRef, useState } from 'react'
import { App as AntdApp, Button, Modal, Space } from 'antd'
import { useTranslation } from 'react-i18next'
import { imageApi, reviewApi, systemApi, type DimThresholds } from '../../bridge/api'
import { VERDICTS, type ResultEntry, type VerdictStatus } from '../../bridge/contracts'
import { MARK_STATUSES } from './verdictLabels'
import { useReviewStore } from './useReviewStore'

const MAX_WIDTH = 1100
const GREEN = '#2E9E5B'
const RED = '#D64545'
const FONT = '14px "Microsoft YaHei", "Segoe UI", system-ui, sans-serif'

interface Loaded {
  path: string
  entry: ResultEntry
  passed: boolean[]
  image: HTMLImageElement
}

interface Props {
  /** 打开的图片路径；null 关闭 */
  path: string | null
  /** 打开时刻启用的维度阈值 */
  thresholds: DimThresholds
  /** 任务口径：detection / anomaly / classification */
  mode: string
  onClose: () => void
}

/** 单图结果窗：按复盘保存的结果叠加渲染（绿=过阈，红=被阈值过滤），不重新推理 */
export default function ResultViewModal({ path, thresholds, mode, onClose }: Props) {
  const { t } = useTranslation('testing')
  const { message } = AntdApp.useApp()
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const data = loaded?.path === path ? loaded : null
  // 当前图的复判状态（store 订阅，评审缺陷③）：面板开着时标记变化实时
  // 反映按钮高亮——此前 footer 内 getState 读取，非响应式
  const markedStatus = useReviewStore((s) => (path ? s.verdicts?.by_path[path]?.status : undefined))

  useEffect(() => {
    if (!path) return
    let cancelled = false
    Promise.all([reviewApi.result(path, thresholds), imageApi.load(path, 0)])
      .then(([res, payload]) => {
        const im = new Image()
        im.onload = () => {
          if (!cancelled) setLoaded({ path, entry: res.entry, passed: res.passed, image: im })
        }
        im.onerror = () => message.error(t('resultView.readFailed'))
        im.src = payload.data_url
      })
      .catch((e: unknown) => showBridgeError(e))
    return () => {
      cancelled = true
    }
    // 打开时刻的阈值固定；路径变化才重新取结果

  }, [path])

  // forceRender 常驻 DOM（83 样式表就绪性根修）：关闭时清空 canvas 位图，
  // 避免上一张图的位图在隐藏态常驻内存
  useEffect(() => {
    if (!path && canvasRef.current) {
      canvasRef.current.width = 0
      canvasRef.current.height = 0
    }
  }, [path])

  const entry = data?.entry
  const passedCount = data ? data.passed.filter(Boolean).length : 0
  const total = entry?.detections.length ?? 0

  const mark = async (p: string, status: VerdictStatus) => {
    try {
      const snap = await reviewApi.verdict(p, status)
      useReviewStore.getState().applyVerdictSnapshot({
        review_path: snap.review_path, by_path: snap.by_path, stats: snap.stats,
      })
      void message.success(t('verdict.marked', { status }))
    } catch (err) {
      showBridgeError(err)
    }
  }

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !data) return
    const im = data.image
    const scale = Math.min(1, MAX_WIDTH / Math.max(1, im.naturalWidth))
    const w = Math.max(1, Math.round(im.naturalWidth * scale))
    const h = Math.max(1, Math.round(im.naturalHeight * scale))
    const dpr = window.devicePixelRatio || 1
    canvas.width = Math.round(w * dpr)
    canvas.height = Math.round(h * dpr)
    canvas.style.width = `${w}px`
    canvas.style.height = `${h}px`
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.drawImage(im, 0, 0, w, h)
    const fontPx = Math.max(14, Math.round(h / 40))
    if (mode === 'anomaly' || mode === 'classification') {
      // 横幅：异常=图像分数（语义键随 score_semantics）、分类=Top-1；
      // 异常的检出框/掩码环照常绘制（此前横幅后 early-return，框与环全部丢失）
      const semKey = entry?.score_semantics?.key ?? 'z'
      const text = mode === 'anomaly'
        ? (entry?.image_score !== undefined
          ? `${t('resultView.imageScore')} ${semKey} = ${entry.image_score}`
          : t('result.noImageScore'))
        : `${t('resultView.predicted')}: ${(entry?.classifications?.[0]?.label ?? '—')}  ${(entry?.classifications?.[0]?.score ?? 0).toFixed(2)}`
      ctx.font = FONT
      const tw = ctx.measureText(text).width
      ctx.fillStyle = 'rgba(30,34,40,0.8)'
      ctx.fillRect(10, 10, tw + 24, 30)
      ctx.fillStyle = '#ffffff'
      ctx.fillText(text, 22, 30)
    }
    // 检出框 + 掩码环（分割/异常共用；OCR 文本随标签位展示）
    entry?.detections.forEach((d, i) => {
      const ok = data.passed[i]
      const color = ok ? GREEN : RED
      const [x1, y1, x2, y2] = d.bbox.map((v) => Math.max(0, Math.round(v * scale)))
      // 掩码环（奇偶填充，画在框下层语义一致）
      if (d.rings?.length) {
        ctx.beginPath()
        for (const ring of d.rings) {
          ctx.moveTo(Math.round(ring[0] * scale), Math.round(ring[1] * scale))
          for (let k = 2; k < ring.length; k += 2) {
            ctx.lineTo(Math.round(ring[k] * scale), Math.round(ring[k + 1] * scale))
          }
          ctx.closePath()
        }
        ctx.globalAlpha = 0.35
        ctx.fillStyle = color
        ctx.fill('evenodd')
        ctx.globalAlpha = 1
      }
      ctx.lineWidth = Math.max(2, Math.round(w / 500) + 1)
      ctx.strokeStyle = color
      ctx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1))
      const tag = mode === 'ocr' && d.text
        ? `${d.text} ${d.score.toFixed(2)}`
        : `${d.label} ${d.score.toFixed(2)}`
      ctx.font = `${fontPx}px "Microsoft YaHei", "Segoe UI", system-ui, sans-serif`
      const tw = ctx.measureText(tag).width
      const ty = Math.max(0, y1 - Math.round(h * 0.03) - fontPx)
      ctx.fillStyle = 'rgba(30,34,40,0.75)'
      ctx.fillRect(x1 - 2, ty - 2, tw + 8, fontPx + 8)
      ctx.fillStyle = '#ffffff'
      ctx.fillText(tag, x1 + 2, ty + fontPx + 1)
    })
  }, [data, mode, t])

  return (
    <Modal
      open={!!path}
      /* forceRender：portal 与样式表随页面启动就位（83 打开期样式未就绪会闪现一帧）；
         与 destroyOnHidden 组合时内容关闭后常驻隐藏——关闭时由上方 effect 清空 canvas */
      forceRender
      title={entry
        ? (mode === 'anomaly' || mode === 'classification'
          ? t('resultView.titleNoCount', { file: entry.file })
          : t('resultView.title', { file: entry.file, passed: passedCount, total }))
        : ''}
      onCancel={onClose}
      width={MAX_WIDTH + 80}
      destroyOnHidden
      footer={
        <Space wrap>
          {MARK_STATUSES.map((s) => {
            const active = markedStatus === s
            return (
              <Button key={s} size="small" type={active ? 'primary' : 'default'} disabled={!path}
                onClick={() => path && void mark(path, s)}>
                {t(`verdict.mark.${s}`)}
              </Button>
            )
          })}
          <Button size="small" disabled={!path}
            onClick={() => path && void mark(path, VERDICTS.unjudged)}>
            {t('verdict.clear')}
          </Button>
          <Button onClick={() => path && void systemApi.revealPath(path).catch(() => undefined)}>
            {t('verdict.reveal')}
          </Button>
          <Button onClick={() => path && void systemApi.openPath(path)
            .then((r) => { if (!r.opened) void message.error(t('resultView.openFailed', { error: r.error ?? '' })) })
            .catch((e: unknown) => showBridgeError(e))}>
            {t('resultView.openViewer')}
          </Button>
          <Button onClick={onClose}>{t('common:action.close', { ns: 'common' })}</Button>
        </Space>
      }
    >
      <div className="result-view">
        <canvas ref={canvasRef} className="result-view-canvas" data-testid="result-view-canvas" />
        <div className="panel-hint">{t('resultView.legend')}</div>
      </div>
    </Modal>
  )
}
