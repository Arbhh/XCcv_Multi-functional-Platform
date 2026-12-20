/**
 * 行内标签选择器：紧跟光标浮层（非模态、不遮挡画布），顶部搜索框 + 标签候选列表，
 * 输入不存在的名称时可直接新建；Esc 或点击外部取消，方向键/Enter 选择。
 */
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { labelColor } from '../lib/color'
import { resolveLabelDialog, useLabelDialogState } from './labelDialogHost'
import { useAnnotateStore } from '../store'

const PICKER_WIDTH = 260
const PICKER_MAX_HEIGHT = 320

export default function LabelPicker() {
  const { t } = useTranslation('annotate')
  const dialog = useLabelDialogState()
  const classes = useAnnotateStore((s) => s.classes)
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)
  const boxRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const composingRef = useRef(false)

  useEffect(() => {
    if (!dialog.open) return undefined
    setQuery(dialog.seed)
    setActive(0)
    const timer = window.setTimeout(() => {
      inputRef.current?.focus()
      inputRef.current?.select()
    }, 0)
    return () => window.clearTimeout(timer)
  }, [dialog.open, dialog.seed])

  const q = query.trim()
  const filtered = useMemo(() => {
    if (!q) return classes
    const low = q.toLowerCase()
    return classes.filter((c) => c.toLowerCase().includes(low))
  }, [classes, q])
  const canCreate = q.length > 0 && !classes.some((c) => c.toLowerCase() === q.toLowerCase())
  const items = useMemo(() => {
    const out = filtered.slice()
    if (canCreate) out.unshift(q)
    return out
  }, [filtered, canCreate, q])

  useEffect(() => {
    if (active >= items.length) setActive(Math.max(0, items.length - 1))
  }, [items.length, active])

  const choose = (label: string) => {
    const clean = label.trim()
    if (!clean) return
    resolveLabelDialog({ label: clean })
  }

  const applyQuery = (next: string) => {
    setQuery(next)
    const trimmed = next.trim()
    if (!trimmed) {
      setActive(0)
      return
    }
    const low = trimmed.toLowerCase()
    const matches = classes.filter((c) => c.toLowerCase().includes(low))
    const exactPos = matches.findIndex((c) => c.toLowerCase() === low)
    setActive(exactPos >= 0 ? exactPos : 0)
  }

  useEffect(() => {
    if (!dialog.open) return undefined
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.isComposing || e.keyCode === 229 || composingRef.current) return
      if (e.key === 'Escape') {
        e.preventDefault()
        e.stopPropagation()
        resolveLabelDialog(null)
      }
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [dialog.open])

  useEffect(() => {
    if (!dialog.open) return undefined
    const onDown = (e: PointerEvent) => {
      const box = boxRef.current
      if (box && e.target instanceof Node && box.contains(e.target)) return
      e.preventDefault()
      e.stopPropagation()
      resolveLabelDialog(null)
    }
    const onCtx = (e: MouseEvent) => {
      const box = boxRef.current
      if (box && e.target instanceof Node && box.contains(e.target)) return
      e.preventDefault()
      e.stopPropagation()
      resolveLabelDialog(null)
    }
    document.addEventListener('pointerdown', onDown, true)
    document.addEventListener('contextmenu', onCtx, true)
    return () => {
      document.removeEventListener('pointerdown', onDown, true)
      document.removeEventListener('contextmenu', onCtx, true)
    }
  }, [dialog.open])

  if (!dialog.open) return null
  const vw = window.innerWidth
  const vh = window.innerHeight
  const left = Math.max(8, Math.min(dialog.x + 14, vw - PICKER_WIDTH - 8))
  const top = Math.max(8, Math.min(dialog.y + 14, vh - PICKER_MAX_HEIGHT - 8))

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (composingRef.current || e.nativeEvent.isComposing) return
    if (e.key === 'Escape') {
      e.preventDefault()
      e.stopPropagation()
      resolveLabelDialog(null)
      return
    }
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      if (items.length) setActive((a) => (a + 1) % items.length)
      return
    }
    if (e.key === 'ArrowUp') {
      e.preventDefault()
      if (items.length) setActive((a) => (a - 1 + items.length) % items.length)
      return
    }
    if (e.key === 'Enter') {
      e.preventDefault()
      e.stopPropagation()
      const pick = items[active] ?? items[0]
      if (pick) choose(pick)
    }
  }

  return (
    <div
      ref={boxRef}
      className="annot-picker"
      role="dialog"
      aria-label={t('picker.title')}
      data-testid="annot-label-picker"
      style={{ left, top }}
    >
      <input
        ref={inputRef}
        className="annot-picker-input"
        value={query}
        placeholder={t('picker.searchPlaceholder')}
        autoComplete="off"
        spellCheck={false}
        onChange={(e) => applyQuery(e.target.value)}
        onCompositionStart={() => { composingRef.current = true }}
        onCompositionEnd={() => { composingRef.current = false }}
        onKeyDown={onKeyDown}
        data-testid="annot-label-picker-input"
      />
      <div className="annot-picker-list" data-testid="annot-label-picker-list">
        {items.map((c, idx) => {
          const isCreate = canCreate && idx === 0
          return (
            <button
              key={`${isCreate ? 'new' : 'item'}:${c}`}
              type="button"
              className={`annot-picker-item${idx === active ? ' active' : ''}`}
              data-testid={isCreate ? 'annot-label-picker-create' : 'annot-label-picker-item'}
              data-label={c}
              onMouseEnter={() => setActive(idx)}
              onClick={() => choose(c)}
            >
              {!isCreate && (
                <span className="annot-label-sw" style={{ background: labelColor(c, classes) }} />
              )}
              <span className="annot-picker-name">
                {isCreate ? t('picker.create', { name: c }) : c}
              </span>
            </button>
          )
        })}
        {items.length === 0 && (
          <div className="annot-muted">{t('picker.empty')}</div>
        )}
      </div>
    </div>
  )
}
