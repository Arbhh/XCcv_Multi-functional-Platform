/**
 * 行内标签选择器宿主状态：模块级单例 + Promise 化。
 * 形状绘制完成且无默认类别、双击标注列表行、Ctrl+E 编辑标签时在光标处打开。
 */
import { useSyncExternalStore } from 'react'

export interface LabelDialogResult {
  label: string
}

export interface LabelDialogState {
  open: boolean
  x: number
  y: number
  seed: string
  mode: 'create' | 'edit'
}

export interface OpenLabelDialogOpts {
  x: number
  y: number
  seed?: string
  mode?: 'create' | 'edit'
}

type Resolver = (result: LabelDialogResult | null) => void

let state: LabelDialogState = { open: false, x: 0, y: 0, seed: '', mode: 'create' }
let resolver: Resolver | null = null
const listeners = new Set<() => void>()

function emit(): void {
  for (const fn of listeners) fn()
}

export function openLabelDialog(opts: OpenLabelDialogOpts):
Promise<LabelDialogResult | null> {
  if (state.open && resolver) resolver(null)
  state = {
    open: true,
    x: opts.x,
    y: opts.y,
    seed: opts.seed ?? '',
    mode: opts.mode ?? 'create',
  }
  emit()
  return new Promise<LabelDialogResult | null>((resolve) => {
    resolver = resolve
  })
}

export function resolveLabelDialog(result: LabelDialogResult | null): void {
  if (!state.open) return
  state = { ...state, open: false }
  const done = resolver
  resolver = null
  emit()
  if (done) done(result)
}

export function isLabelDialogOpen(): boolean {
  return state.open
}

export function useLabelDialogState(): LabelDialogState {
  return useSyncExternalStore(
    subscribeLabelDialog, getLabelDialogState, getLabelDialogState,
  )
}

export function subscribeLabelDialog(fn: () => void): () => void {
  listeners.add(fn)
  return () => listeners.delete(fn)
}

export function getLabelDialogState(): LabelDialogState {
  return state
}
