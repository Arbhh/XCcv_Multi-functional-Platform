/**
 * 绘制草稿状态机（对齐原版两段式交互）：
 * 矩形/圆/直线 = 点击起点 → 预览跟随 → 再次点击提交；多边形逐点，双击/点回首点闭合。
 * 草稿仅存 ref，不入 React 状态。
 */

import { boundsOf } from './hitTest'
import { clampToImage } from './viewport'
import type { AnnotShape } from '../../../bridge/contracts'

export type Draft =
  | { kind: 'rect'; label: string; start: [number, number]; end: [number, number] }
  | { kind: 'circle'; label: string; center: [number, number]; radiusPt: [number, number] }
  | { kind: 'line'; label: string; start: [number, number]; end: [number, number] }
  | { kind: 'polygon'; label: string; points: number[][]; cursor: [number, number] | null; closed?: boolean }

export type PolygonDraft = Extract<Draft, { kind: 'polygon' }>

/** 提交最小屏幕尺寸（px）：低于该值视为误点丢弃 */
export const MIN_COMMIT_PX = 4

/** 多边形首点吸附/闭合容差（屏幕像素）：悬停命中与点击闭合共用 */
export const POLYGON_CLOSE_PX = 10

export function startRectDraft(label: string, pt: [number, number]): Draft {
  return { kind: 'rect', label, start: pt, end: pt }
}

export function startCircleDraft(label: string, pt: [number, number]): Draft {
  return { kind: 'circle', label, center: pt, radiusPt: pt }
}

export function startLineDraft(label: string, pt: [number, number]): Draft {
  return { kind: 'line', label, start: pt, end: pt }
}

export function startPolygonDraft(label: string, pt: [number, number]): Draft {
  return { kind: 'polygon', label, points: [pt], cursor: pt }
}

export function updateDraftEnd(draft: Draft, pt: [number, number], iw: number, ih: number): Draft {
  const clamped = clampToImage(pt[0], pt[1], iw, ih)
  const p: [number, number] = [Math.round(clamped[0] * 100) / 100, Math.round(clamped[1] * 100) / 100]
  if (draft.kind === 'polygon') return { ...draft, cursor: p }
  if (draft.kind === 'circle') return { ...draft, radiusPt: p }
  return { ...draft, end: p }
}

export function addPolygonPoint(draft: PolygonDraft, pt: [number, number], iw: number, ih: number): Draft {
  const clamped = clampToImage(pt[0], pt[1], iw, ih)
  const p: [number, number] = [Math.round(clamped[0] * 100) / 100, Math.round(clamped[1] * 100) / 100]
  return { ...draft, points: [...draft.points, p], cursor: p }
}

/** 撤销最后一个多边形点（右键语义）；无点可撤返回 null 表示取消草稿 */
export function undoLastPolygonPoint(draft: PolygonDraft): Draft | null {
  if (draft.points.length <= 1) return null
  const points = draft.points.slice(0, -1)
  const last = points[points.length - 1]
  return { ...draft, points, cursor: [last[0], last[1]] }
}

export function draftScreenSize(draft: Draft, scale: number): number {
  if (draft.kind === 'polygon') return Infinity
  if (draft.kind === 'circle') {
    const r = Math.hypot(draft.radiusPt[0] - draft.center[0], draft.radiusPt[1] - draft.center[1])
    return r * 2 * scale
  }
  if (draft.kind === 'line') {
    return Math.hypot(draft.end[0] - draft.start[0], draft.end[1] - draft.start[1]) * scale
  }
  return Math.min(
    Math.abs(draft.end[0] - draft.start[0]) * scale,
    Math.abs(draft.end[1] - draft.start[1]) * scale,
  )
}

/** 草稿 → 正式形状；尺寸过小/点数不足返回 null（对齐原版误点保护） */
export function finalizeDraft(draft: Draft, scale: number): AnnotShape | null {
  const base = {
    label: draft.label,
    group_id: null as number | null,
    flags: {} as Record<string, unknown>,
    description: null as string | null,
  }
  if (draft.kind === 'rect' || draft.kind === 'line') {
    if (draftScreenSize(draft, scale) < MIN_COMMIT_PX) return null
    const pts: number[][] = draft.kind === 'rect'
      ? [
          [Math.min(draft.start[0], draft.end[0]), Math.min(draft.start[1], draft.end[1])],
          [Math.max(draft.start[0], draft.end[0]), Math.max(draft.start[1], draft.end[1])],
        ]
      : [[draft.start[0], draft.start[1]], [draft.end[0], draft.end[1]]]
    return {
      ...base,
      shape_type: draft.kind === 'rect' ? 'rectangle' : 'line',
      points: pts,
    }
  }
  if (draft.kind === 'circle') {
    if (draftScreenSize(draft, scale) < MIN_COMMIT_PX) return null
    return {
      ...base,
      shape_type: 'circle',
      points: [[draft.center[0], draft.center[1]], [draft.radiusPt[0], draft.radiusPt[1]]],
    }
  }
  // polygon：去重相邻重复点后须 ≥3 点
  const eps = 1e-6
  const pts: number[][] = []
  for (const p of draft.points) {
    const last = pts[pts.length - 1]
    if (last && Math.abs(last[0] - p[0]) < eps && Math.abs(last[1] - p[1]) < eps) continue
    pts.push([p[0], p[1]])
  }
  if (pts.length < 3) return null
  return { ...base, shape_type: 'polygon', points: pts }
}

/** 形状顶点数（供列表/统计展示） */
export function shapeVertexCount(shape: AnnotShape): number {
  return (shape.points ?? []).length
}

export { boundsOf }
