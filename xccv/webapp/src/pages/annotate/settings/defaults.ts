/**
 * Annotation settings defaults: bindable keyboard actions (binding table read by
 * useKeyboard) and SAM / single-annotation AI parameter defaults.
 * Kept free of React/store imports so preferences can import it without cycles.
 */

export type BindingGroup = 'tool' | 'file' | 'edit' | 'view' | 'ai'

export interface KeyActionDef {
  id: string
  group: BindingGroup
  labelKey: string
  defaultKey: string
}

export const BINDING_GROUPS: { id: BindingGroup; labelKey: string }[] = [
  { id: 'tool', labelKey: 'settings.group.tool' },
  { id: 'file', labelKey: 'settings.group.file' },
  { id: 'edit', labelKey: 'settings.group.edit' },
  { id: 'view', labelKey: 'settings.group.view' },
  { id: 'ai', labelKey: 'settings.group.ai' },
]

/** Bindable actions: defaultKey may hold comma-separated aliases. */
export const KEY_ACTION_DEFS: KeyActionDef[] = [
  { id: 'tool.select', group: 'tool', labelKey: 'bindings.tool.select', defaultKey: 'ctrl+j' },
  { id: 'tool.rect', group: 'tool', labelKey: 'bindings.tool.rect', defaultKey: 'w' },
  { id: 'tool.polygon', group: 'tool', labelKey: 'bindings.tool.polygon', defaultKey: 'q' },
  { id: 'tool.circle', group: 'tool', labelKey: 'bindings.tool.circle', defaultKey: 'e' },
  { id: 'tool.line', group: 'tool', labelKey: 'bindings.tool.line', defaultKey: 'i' },
  { id: 'tool.point', group: 'tool', labelKey: 'bindings.tool.point', defaultKey: '' },
  { id: 'tool.brush', group: 'tool', labelKey: 'bindings.tool.brush', defaultKey: 'b' },
  { id: 'tool.ai', group: 'tool', labelKey: 'bindings.tool.ai', defaultKey: 's' },
  { id: 'file.prev', group: 'file', labelKey: 'bindings.file.prev', defaultKey: 'a' },
  { id: 'file.next', group: 'file', labelKey: 'bindings.file.next', defaultKey: 'd' },
  { id: 'file.copyPrev', group: 'file', labelKey: 'bindings.file.copyPrev', defaultKey: 'ctrl+shift+a' },
  { id: 'file.copyNext', group: 'file', labelKey: 'bindings.file.copyNext', defaultKey: 'ctrl+shift+d' },
  { id: 'file.pickRoot', group: 'file', labelKey: 'bindings.file.pickRoot', defaultKey: 'ctrl+u' },
  { id: 'edit.undo', group: 'edit', labelKey: 'bindings.edit.undo', defaultKey: 'ctrl+z' },
  { id: 'edit.redo', group: 'edit', labelKey: 'bindings.edit.redo', defaultKey: 'ctrl+y,ctrl+shift+z' },
  { id: 'edit.save', group: 'edit', labelKey: 'bindings.edit.save', defaultKey: 'ctrl+s' },
  { id: 'edit.delete', group: 'edit', labelKey: 'bindings.edit.delete', defaultKey: 'delete' },
  { id: 'edit.copy', group: 'edit', labelKey: 'bindings.edit.copy', defaultKey: 'ctrl+c' },
  { id: 'edit.paste', group: 'edit', labelKey: 'bindings.edit.paste', defaultKey: 'ctrl+v' },
  { id: 'edit.duplicate', group: 'edit', labelKey: 'bindings.edit.duplicate', defaultKey: 'ctrl+d' },
  { id: 'edit.label', group: 'edit', labelKey: 'bindings.edit.label', defaultKey: 'ctrl+e' },
  { id: 'canvas.removePoint', group: 'edit', labelKey: 'bindings.canvas.removePoint', defaultKey: 'backspace,ctrl+h' },
  { id: 'canvas.insertEdgePoint', group: 'edit', labelKey: 'bindings.canvas.insertEdgePoint', defaultKey: 'ctrl+shift+p' },
  { id: 'view.fit', group: 'view', labelKey: 'bindings.view.fit', defaultKey: 'ctrl+f' },
  { id: 'view.fitWidth', group: 'view', labelKey: 'bindings.view.fitWidth', defaultKey: 'ctrl+shift+f' },
  { id: 'view.actual', group: 'view', labelKey: 'bindings.view.actual', defaultKey: 'ctrl+0' },
  { id: 'view.zoomIn', group: 'view', labelKey: 'bindings.view.zoomIn', defaultKey: 'ctrl+=' },
  { id: 'view.zoomOut', group: 'view', labelKey: 'bindings.view.zoomOut', defaultKey: 'ctrl+-' },
  { id: 'view.toggleVisibility', group: 'view', labelKey: 'bindings.view.toggleVisibility', defaultKey: 't,v' },
  { id: 'view.toggleZoomMode', group: 'view', labelKey: 'bindings.view.toggleZoomMode', defaultKey: 'ctrl+p' },
  { id: 'ai.single', group: 'ai', labelKey: 'bindings.ai.single', defaultKey: 'l' },
  { id: 'ai.finish', group: 'ai', labelKey: 'bindings.ai.finish', defaultKey: 'enter' },
]

export const DEFAULT_BINDINGS: Record<string, string> = KEY_ACTION_DEFS.reduce(
  (acc, def) => { acc[def.id] = def.defaultKey; return acc },
  {} as Record<string, string>,
)

const SPECIAL_KEYS: Record<string, string> = {
  ' ': 'space',
  escape: 'escape',
  delete: 'delete',
  backspace: 'backspace',
  enter: 'enter',
  tab: 'tab',
  arrowup: 'arrowup',
  arrowdown: 'arrowdown',
  arrowleft: 'arrowleft',
  arrowright: 'arrowright',
}

function normalizeKeyName(raw: string): string {
  const low = raw.toLowerCase()
  if (low.length === 1) return low
  return SPECIAL_KEYS[low] ?? low
}

/** Keyboard event -> canonical combo (ctrl/shift/alt + key); '' for modifier-only keys. */
export function parseKeyEvent(e: KeyboardEvent): string {
  const k = e.key
  if (!k || k === 'Control' || k === 'Shift' || k === 'Alt' || k === 'Meta'
    || k === 'Dead' || k === 'Process' || k === 'Unidentified') return ''
  const isPlus = k === '+'
  const key = isPlus ? '=' : normalizeKeyName(k)
  const parts: string[] = []
  if (e.ctrlKey || e.metaKey) parts.push('ctrl')
  if (e.shiftKey && !isPlus) parts.push('shift')
  if (e.altKey) parts.push('alt')
  parts.push(key)
  return parts.join('+')
}

function comboList(value: string): string[] {
  return value.split(',').map((s) => s.trim()).filter(Boolean)
}

/** Whether the event matches one of the comma-separated combos in the binding value. */
export function comboMatches(e: KeyboardEvent, value: string): boolean {
  if (!value) return false
  const evt = parseKeyEvent(e)
  if (!evt) return false
  return comboList(value).includes(evt)
}

export function formatCombo(value: string): string {
  if (!value) return ''
  return comboList(value).map((combo) => combo.split('+').map((part) => (
    part.length === 1 ? part.toUpperCase() : part.charAt(0).toUpperCase() + part.slice(1)
  )).join('+')).join(' / ')
}

/** Returns the other action id already using this combo, or null. */
export function findBindingConflict(
  bindings: Record<string, string>, actionId: string, combo: string,
): string | null {
  for (const [id, value] of Object.entries(bindings)) {
    if (id === actionId) continue
    if (comboList(value).includes(combo)) return id
  }
  return null
}

export interface AnnotAiSettings {
  model: string
  device: 'auto' | 'cpu' | 'cuda'
  half: boolean
  pick: 'auto' | 'anchor' | 'score'
  mask_threshold: number | null
  max_points: number
  tolerance: number
  largest_only: boolean
  hover: boolean
  hover_ms: number
  smart_weights: string
  /** Batch pre-annotation weights (remembered from the batch dialog) */
  batch_weights: string
  /** AI review (missed-label check) weights, migrated into the settings center */
  review_weights: string
  /** AI review inference confidence threshold */
  review_conf: number
}

/**
 * AI parameters shared by SAM assist, single-image smart annotation, batch
 * pre-annotation and the missed-label review.
 * Positive/negative prompt points follow the plain SAM convention (no anchor
 * weight ratio).
 */
export const DEFAULT_AI_SETTINGS: AnnotAiSettings = {
  model: '',
  device: 'auto',
  half: true,
  pick: 'auto',
  mask_threshold: 0.0,
  max_points: 100,
  tolerance: 0.004,
  largest_only: true,
  hover: true,
  hover_ms: 120,
  smart_weights: '',
  batch_weights: '',
  review_weights: '',
  review_conf: 0.25,
}
