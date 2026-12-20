/**
 * 视口层：图像像素坐标 ↔ 屏幕坐标的单向换算与缩放/平移数学。
 * 视口状态存 ref（rAF 合并），不经 React 状态驱动（对齐参考渲染管线）。
 */

export interface Viewport {
  scale: number
  x: number
  y: number
}

export const MIN_SCALE = 0.02
export const MAX_SCALE = 32
export const ZOOM_STEP_IN = 1.1
export const ZOOM_STEP_OUT = 0.9

export function fitViewport(iw: number, ih: number, cw: number, ch: number, pad = 16): Viewport {
  const availW = Math.max(40, cw - pad * 2)
  const availH = Math.max(40, ch - pad * 2)
  const scale = Math.min(availW / Math.max(iw, 1), availH / Math.max(ih, 1)) || 1
  return {
    scale,
    x: (cw - iw * scale) / 2,
    y: (ch - ih * scale) / 2,
  }
}

export function widthViewport(iw: number, ih: number, cw: number, ch: number, pad = 16): Viewport {
  const availW = Math.max(40, cw - pad * 2)
  const scale = availW / Math.max(iw, 1)
  return {
    scale,
    x: (cw - iw * scale) / 2,
    y: (ch - ih * scale) / 2,
  }
}

export function centerViewport(iw: number, ih: number, cw: number, ch: number, scale = 1): Viewport {
  return {
    scale,
    x: (cw - iw * scale) / 2,
    y: (ch - ih * scale) / 2,
  }
}

export function clampScale(v: number): number {
  return Math.max(MIN_SCALE, Math.min(MAX_SCALE, v))
}

/** 以屏幕点 (sx, sy) 为锚缩放（锚点保持不动，对齐原版 wheelEvent） */
export function zoomAt(v: Viewport, sx: number, sy: number, factor: number): Viewport {
  const scale = clampScale(v.scale * factor)
  const applied = scale / v.scale
  return {
    scale,
    x: sx - (sx - v.x) * applied,
    y: sy - (sy - v.y) * applied,
  }
}

export function panBy(v: Viewport, dx: number, dy: number): Viewport {
  return { scale: v.scale, x: v.x + dx, y: v.y + dy }
}

export function screenToImage(v: Viewport, sx: number, sy: number): { x: number; y: number } {
  return { x: (sx - v.x) / v.scale, y: (sy - v.y) / v.scale }
}

export function imageToScreen(v: Viewport, ix: number, iy: number): { sx: number; sy: number } {
  return { sx: v.x + ix * v.scale, sy: v.y + iy * v.scale }
}

/** 图像边界夹取（对齐原版 outOfPixmap / intersectionPoint 语义：画到图内） */
export function clampToImage(x: number, y: number, iw: number, ih: number): [number, number] {
  return [
    Math.max(0, Math.min(iw, x)),
    Math.max(0, Math.min(ih, y)),
  ]
}
