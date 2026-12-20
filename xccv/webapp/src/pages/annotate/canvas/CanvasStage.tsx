/**
 * 标注画布装配：渲染器生命周期、图像载入、视口请求（适应窗口/适应宽度/1:1/键盘缩放）、
 * 显示滤镜（灰度/亮度/对比度仅显示层）。指针交互与绘制状态机在 useDrawingEvents；
 * 视口状态走 ref + rAF（对齐参考渲染管线，指针移动不经 React 状态）。
 */
import { useCallback, useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { useElementSize } from '../../../lib/useElementSize'
import { throttleTrailing } from '../lib/throttle'
import { useAnnotateStore } from '../store'
import { AnnotRenderer } from './layers'
import { useDrawingEvents } from './useDrawingEvents'
import {
  centerViewport, fitViewport, widthViewport, zoomAt,
  ZOOM_STEP_IN, ZOOM_STEP_OUT, type Viewport,
} from './viewport'

export default function CanvasStage() {
  const { t } = useTranslation('annotate')
  const image = useAnnotateStore((s) => s.image)
  const viewOpts = useAnnotateStore((s) => s.viewOpts)
  const fitRequest = useAnnotateStore((s) => s.fitRequest)
  const actualRequest = useAnnotateStore((s) => s.actualRequest)
  const widthRequest = useAnnotateStore((s) => s.widthRequest)
  const zoomInRequest = useAnnotateStore((s) => s.zoomInRequest)
  const zoomOutRequest = useAnnotateStore((s) => s.zoomOutRequest)
  const setZoomInfo = useAnnotateStore((s) => s.setZoomInfo)

  const wrapRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const rendererRef = useRef<AnnotRenderer | null>(null)
  const viewRef = useRef<Viewport>({ scale: 1, x: 0, y: 0 })
  const sizeRef = useRef({ w: 0, h: 0 })
  const size = useElementSize(wrapRef)
  const throttledZoomRef = useRef<() => void>(() => undefined)

  const pushZoom = useCallback((force = false) => {
    if (force) {
      setZoomInfo(Math.round(viewRef.current.scale * 100))
      return
    }
    // 首沿+尾沿节流：窗口内尾事件必补发，避免状态栏缩放卡旧值
    throttledZoomRef.current()
  }, [setZoomInfo])

  useEffect(() => {
    throttledZoomRef.current = throttleTrailing(() => {
      setZoomInfo(Math.round(viewRef.current.scale * 100))
    }, 150)
    return () => {
      throttledZoomRef.current = () => undefined
    }
  }, [setZoomInfo])

  const setView = useCallback((v: Viewport, interact = false) => {
    viewRef.current = v
    rendererRef.current?.setView(v)
    if (interact) rendererRef.current?.markInteraction()
    pushZoom()
  }, [pushZoom])

  // 渲染器生命周期
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const renderer = new AnnotRenderer(canvas)
    rendererRef.current = renderer
    return () => {
      renderer.destroy()
      rendererRef.current = null
    }
  }, [])

  // 画布尺寸跟随容器
  useEffect(() => {
    sizeRef.current = { w: size.width, h: size.height }
    if (size.width > 0 && size.height > 0) {
      rendererRef.current?.setSize(size.width, size.height)
      rendererRef.current?.scheduleRender()
    }
  }, [size.width, size.height])

  // 图像载入：建缓存并按缩放模式复位视口
  const url = image?.data_url ?? ''
  useEffect(() => {
    if (!url) {
      rendererRef.current?.setImage(null)
      return
    }
    let cancelled = false
    const im = new Image()
    im.onload = () => {
      if (cancelled) return
      const renderer = rendererRef.current
      if (!renderer) return
      const apply = (src: HTMLImageElement | ImageBitmap) => {
        const isBitmap = typeof ImageBitmap !== 'undefined' && src instanceof ImageBitmap
        if (cancelled) {
          if (isBitmap) (src as ImageBitmap).close()
          return
        }
        const current = rendererRef.current
        if (!current) {
          if (isBitmap) (src as ImageBitmap).close()
          return
        }
        current.setImage(src)
        const { w, h } = sizeRef.current
        const iw = im.naturalWidth
        const ih = im.naturalHeight
        const s = useAnnotateStore.getState()
        if (s.viewOpts.zoomMode === 'keepPrev') {
          setView(viewRef.current)
        } else if (s.viewOpts.zoomMode === 'actual') {
          setView(centerViewport(iw, ih, w, h, 1))
        } else {
          setView(fitViewport(iw, ih, w, h))
        }
        pushZoom(true)
      }
      if (typeof createImageBitmap === 'function') {
        createImageBitmap(im).then(apply).catch(() => apply(im))
      } else {
        apply(im)
      }
    }
    im.src = url
    return () => {
      cancelled = true
      im.onload = null
    }
  }, [url])

  // 视口请求：适应窗口 / 1:1 / 适应宽度 / 键盘缩放（以画布中心为锚）
  useEffect(() => {
    const img = useAnnotateStore.getState().image
    if (!img || img.width <= 0) return
    const { w, h } = sizeRef.current
    setView(fitViewport(img.width, img.height, w, h))
  }, [fitRequest])

  useEffect(() => {
    const img = useAnnotateStore.getState().image
    if (!img || img.width <= 0) return
    const { w, h } = sizeRef.current
    setView(centerViewport(img.width, img.height, w, h, 1))
  }, [actualRequest])

  useEffect(() => {
    const img = useAnnotateStore.getState().image
    if (!img || img.width <= 0) return
    const { w, h } = sizeRef.current
    setView(widthViewport(img.width, img.height, w, h))
  }, [widthRequest])

  useEffect(() => {
    const { w, h } = sizeRef.current
    setView(zoomAt(viewRef.current, w / 2, h / 2, ZOOM_STEP_IN), true)
  }, [zoomInRequest])

  useEffect(() => {
    const { w, h } = sizeRef.current
    setView(zoomAt(viewRef.current, w / 2, h / 2, ZOOM_STEP_OUT), true)
  }, [zoomOutRequest])

  const events = useDrawingEvents({
    wrapRef, rendererRef, viewRef, setView, onZoomPush: () => pushZoom(),
  })

  const tool = useAnnotateStore((s) => s.tool)
  const cursorClass = tool === 'select' ? 'annot-cursor-default' : 'annot-cursor-cross'

  const filter = [
    viewOpts.grayscale ? 'grayscale(1)' : '',
    viewOpts.brightness !== 1 ? `brightness(${Math.round(viewOpts.brightness * 100)}%)` : '',
    viewOpts.contrast !== 1 ? `contrast(${Math.round(viewOpts.contrast * 100)}%)` : '',
  ].filter(Boolean).join(' ')

  return (
    <div className="annot-canvas">
      <div
        ref={wrapRef}
        className={`annot-canvas-stage ${cursorClass}`}
        data-testid="annot-canvas-stage"
        onPointerDown={events.onPointerDown}
        onPointerMove={events.onPointerMove}
        onPointerUp={events.onPointerUp}
        onPointerCancel={events.onPointerCancel}
        onPointerLeave={events.onPointerLeave}
        onDoubleClick={events.onDoubleClick}
        onContextMenu={events.onContextMenu}
      >
        <canvas
          ref={canvasRef}
          className="annot-canvas-el"
          data-testid="annot-canvas"
          style={{ filter: filter || 'none' }}
        />
      </div>
      {!image && (
        <div className="annot-canvas-empty" data-testid="annot-canvas-empty">
          <div className="annot-canvas-empty-title">{t('canvas.emptyTitle')}</div>
        </div>
      )}
    </div>
  )
}
