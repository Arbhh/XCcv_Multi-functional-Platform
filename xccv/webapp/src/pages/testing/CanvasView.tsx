import { useEffect, useMemo, useRef, useState } from 'react'
import { Button } from 'antd'
import { useTranslation } from 'react-i18next'
import { imageApi } from '../../bridge/api'
import type { Detection } from '../../bridge/contracts'
import { classColor } from '../../lib/format'
import { useElementSize } from '../../lib/useElementSize'
import { useTestingStore } from './useTestingStore'

export const CANVAS_EVENT = 'xccv:canvas-command'
export const canvasCommand = { FIT: 'fit', ONE_TO_ONE: 'one-to-one' } as const

interface View {
  scale: number
  x: number
  y: number
}

type LoadError =
  | { key: 'result.unreadable'; args: { name: string } }
  | { message: string }

const MIN_SCALE = 0.02
const MAX_SCALE = 32
const LABEL_FONT = '13px "Microsoft YaHei", "Segoe UI", system-ui, sans-serif'

function fitView(iw: number, ih: number, w: number, h: number): View {
  const scale = Math.min(w / Math.max(iw, 1), h / Math.max(ih, 1)) || 1
  return { scale, x: (w - iw * scale) / 2, y: (h - ih * scale) / 2 }
}

const clampScale = (v: number): number => Math.max(MIN_SCALE, Math.min(MAX_SCALE, v))
const fileOf = (path: string): string => path.replace(/\\/g, '/').split('/').pop() ?? path

/**
 * 中间画布：滚轮缩放（鼠标为中心）+ 左键拖拽平移 + 检出叠加。
 * 视图为 null 时跟随窗口自适应；用户缩放/平移后固定，切图回到自适应。
 */
export default function CanvasView() {
  const { t } = useTranslation('testing')
  const model = useTestingStore((s) => s.model)
  const current = useTestingStore((s) => s.current)
  const prediction = useTestingStore((s) => s.prediction)
  const predictError = useTestingStore((s) => s.predictError)
  const showLabels = useTestingStore((s) => s.showLabels)
  const showMasks = useTestingStore((s) => s.showMasks)
  const classFilter = useTestingStore((s) => s.classFilter)

  const wrap = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const size = useElementSize(wrap)
  // 已加载图/错误/视图都绑定图片路径：换图即自然失效，不需要在副作用里同步清空
  const [loaded, setLoaded] = useState<{ path: string; img: HTMLImageElement } | null>(null)
  const [err, setErr] = useState<{ path: string; error: LoadError } | null>(null)
  const [viewBox, setViewBox] = useState<{ path: string; view: View | null } | null>(null)
  const [drag, setDrag] = useState<{ px: number; py: number; start: View } | null>(null)

  const img = loaded?.path === current ? loaded.img : null
  const loadError = err?.path === current ? err.error : null
  const view = viewBox?.path === current ? viewBox.view : null
  const applyView = (next: View | null) => setViewBox({ path: current ?? '', view: next })
  useEffect(() => {
    if (!current) return
    let cancelled = false
    imageApi.load(current, 0)
      .then((payload) => {
        const im = new Image()
        im.onload = () => {
          if (!cancelled) setLoaded({ path: current, img: im })
        }
        im.onerror = () => {
          if (!cancelled) setErr({ path: current, error: { key: 'result.unreadable', args: { name: fileOf(payload.path) } } })
        }
        im.src = payload.data_url
      })
      .catch((e: unknown) => {
        if (!cancelled) setErr({ path: current, error: { message: String((e as Error).message ?? e) } })
      })
    return () => {
      cancelled = true
    }
  }, [current])

  const effective = view ?? (img ? fitView(img.naturalWidth, img.naturalHeight, size.width, size.height) : null)
  const effRef = useRef<View | null>(null)
  effRef.current = effective
  const applyViewRef = useRef(applyView)
  applyViewRef.current = applyView

  // React onWheel 走被动监听无法 preventDefault（缩放时容器跟着滚动）——
  // 与标注画布同口径改原生 passive:false 监听
  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      const v = effRef.current
      if (!v) return
      e.preventDefault()
      const rect = el.getBoundingClientRect()
      const mx = e.clientX - rect.left
      const my = e.clientY - rect.top
      const scale = clampScale(v.scale * (e.deltaY < 0 ? 1.25 : 0.8))
      const applied = scale / v.scale
      applyViewRef.current({ scale, x: mx - (mx - v.x) * applied, y: my - (my - v.y) * applied })
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [])

  useEffect(() => {
    const onCommand = (e: Event) => {
      const detail = (e as CustomEvent<string>).detail
      if (detail === canvasCommand.FIT) {
        setViewBox({ path: current ?? '', view: null })
      } else if (detail === canvasCommand.ONE_TO_ONE && img) {
        setViewBox({
          path: current ?? '', view: { scale: 1, x: (size.width - img.naturalWidth) / 2, y: (size.height - img.naturalHeight) / 2 },
        })
      }
    }
    window.addEventListener(CANVAS_EVENT, onCommand)
    return () => window.removeEventListener(CANVAS_EVENT, onCommand)
  }, [img, current, size.width, size.height])

  const task = model?.task ?? ''
  const dets = useMemo<Detection[]>(() => (prediction
    ? (classFilter !== null && task !== 'classification'
      ? prediction.detections.filter((d) => d.label_id === classFilter)
      : prediction.detections)
    : []), [prediction, classFilter, task])
  const masksOn = showMasks && (task === 'segmentation' || task === 'anomaly')
  // 无框任务的画布横幅：异常=图像分数（OK/NG 语义随分数语义键）、分类=Top-1
  const banner = useMemo(() => {
    if (!prediction) return ''
    if (task === 'anomaly') {
      const s = prediction.image_score
      if (s === undefined) return ''
      const sem = prediction.score_semantics ?? model?.score_semantics
      return t('result.imageScore', { name: sem?.name ?? '', key: sem?.key ?? 'score', score: s.toFixed(2) })
    }
    if (task === 'classification') {
      const top = prediction.classifications?.[0]
      return top ? `${top.label}  ${top.score.toFixed(2)}` : ''
    }
    return ''
  }, [prediction, task, model, t])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const W = size.width
    const H = size.height
    const dpr = window.devicePixelRatio || 1
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr)
      canvas.height = Math.round(H * dpr)
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.fillStyle = '#17181a'
    ctx.fillRect(0, 0, W, H)
    if (!img) {
      const hint = loadError
        ? ('key' in loadError ? t(loadError.key, loadError.args) : loadError.message)
        : (model ? '' : t('result.emptyHint'))
      if (hint) {
        ctx.fillStyle = '#aaaaaa'
        ctx.font = LABEL_FONT
        ctx.textAlign = 'center'
        ctx.fillText(hint, W / 2, H / 2)
        ctx.textAlign = 'start'
      }
      return
    }
    const v = view ?? (img ? fitView(img.naturalWidth, img.naturalHeight, W, H) : null)
    if (!img || !v) return
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = v.scale < 1 ? 'high' : 'low'
    ctx.drawImage(img, v.x, v.y, img.naturalWidth * v.scale, img.naturalHeight * v.scale)
    for (const d of dets) drawDetection(ctx, d, v, { labels: showLabels, masks: masksOn, ocr: task === 'ocr' })
    // 无框任务横幅（异常图像分 / 分类 Top-1），画在图区左上角
    if (banner) {
      ctx.font = LABEL_FONT
      const w = ctx.measureText(banner).width + 16
      ctx.fillStyle = 'rgba(30,34,40,0.8)'
      ctx.fillRect(v.x + 8, v.y + 8, w, 24)
      ctx.fillStyle = '#ffffff'
      ctx.fillText(banner, v.x + 16, v.y + 25)
    }
  }, [view, img, size.width, size.height, dets, masksOn, showLabels, loadError, model, t, banner])

  return (
    <div className="canvas-wrap">
      <div
        ref={wrap}
        className="canvas-stage"
        data-testid="canvas-stage"
        onPointerDown={(e) => {
          if (e.button !== 0 || !effective) return
          setDrag({ px: e.clientX, py: e.clientY, start: effective })
          e.currentTarget.setPointerCapture(e.pointerId)
        }}
        onPointerMove={(e) => {
          if (!drag) return
          applyView({ scale: drag.start.scale, x: drag.start.x + (e.clientX - drag.px), y: drag.start.y + (e.clientY - drag.py) })
        }}
        onPointerUp={(e) => {
          setDrag(null)
          if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId)
        }}
        onPointerCancel={() => setDrag(null)}
      >
        <canvas ref={canvasRef} className="canvas" data-testid="canvas" />
        {predictError && (
          <div className="canvas-error" data-testid="canvas-error">
            {t('result.predictFailed', { message: predictError })}
          </div>
        )}
      </div>
      <div className="canvas-tools">
        {/* 壳内核 Chromium 83 不支持 flex gap，antd Space 的内联 gap 无效——用 margin */}
        <Button size="small" onClick={() => applyView(null)}>{t('result.fit')}</Button>
        <Button
          size="small"
          className="canvas-tool-btn"
          onClick={() => window.dispatchEvent(new CustomEvent(CANVAS_EVENT, { detail: canvasCommand.ONE_TO_ONE }))}
        >
          {t('result.oneToOne')}
        </Button>
      </div>
    </div>
  )
}

function drawDetection(
  ctx: CanvasRenderingContext2D, d: Detection, v: View,
  opts: { labels: boolean; masks: boolean; ocr?: boolean },
): void {
  const color = classColor(d.label_id)
  const toX = (x: number) => v.x + x * v.scale
  const toY = (y: number) => v.y + y * v.scale
  ctx.lineWidth = 2
  ctx.strokeStyle = color
  if (opts.masks && d.rings?.length) {
    ctx.beginPath()
    for (const ring of d.rings) {
      ctx.moveTo(toX(ring[0]), toY(ring[1]))
      for (let i = 2; i < ring.length; i += 2) ctx.lineTo(toX(ring[i]), toY(ring[i + 1]))
      ctx.closePath()
    }
    ctx.globalAlpha = 0.4
    ctx.fillStyle = color
    ctx.fill('evenodd')
    ctx.globalAlpha = 1
    ctx.stroke()
  }
  const [x1, y1, x2, y2] = d.bbox
  const sx = toX(x1)
  const sy = toY(y1)
  ctx.strokeRect(sx, sy, (x2 - x1) * v.scale, (y2 - y1) * v.scale)
  if (opts.labels) {
    // OCR 检出行优先展示识别文本（label 是占位类名，此前一直上屏误导）
    const text = opts.ocr && d.text
      ? `${d.text}  ${d.score.toFixed(2)}`
      : `${d.label}  ${d.score.toFixed(2)}`
    ctx.font = LABEL_FONT
    const w = ctx.measureText(text).width + 10
    const ty = Math.max(0, sy - 20)
    ctx.fillStyle = color
    ctx.fillRect(sx - 1, ty, w, 19)
    ctx.fillStyle = '#ffffff'
    ctx.fillText(text, sx + 4, ty + 14)
    ctx.strokeStyle = color
  }
}
