/**
 * Keyboard shortcuts driven by the user-configurable binding table
 * (`settings/defaults.ts` + preferences): actions are matched against the
 * current bindings instead of hard-coded key checks. Contextual keys that are
 * not bindable keep their existing semantics (Escape cancel/exit, bracket keys
 * adjust brush width while the brush tool is active).
 *
 * Canvas-only operations are forwarded to the drawing event layer via the
 * `xccv-annot-cmd` event; LabelPicker / guard / settings modal block shortcuts.
 */
import { useEffect } from 'react'
import { useTranslation } from 'react-i18next'
import { annotateApi, systemApi } from '../../../bridge/api'
import { getAnnotPrefs, setAnnotPrefs } from '../../../app/preferences'
import { useAnnotateStore } from '../store'
import { isLabelDialogOpen, openLabelDialog } from '../dialog/labelDialogHost'
import { KEY_ACTION_DEFS, comboMatches } from '../settings/defaults'
import { aiAssist } from '../ai/aiAssist'

export const ANNOT_CANVAS_CMD = 'xccv-annot-cmd'

export function dispatchCanvasCommand(type: string): boolean {
  const ev = new CustomEvent(ANNOT_CANVAS_CMD, { detail: { type }, cancelable: true })
  window.dispatchEvent(ev)
  return ev.defaultPrevented
}

function isEditable(el: EventTarget | null): boolean {
  const node = el as HTMLElement | null
  const tag = node?.tagName?.toLowerCase() ?? ''
  if (tag === 'input' || tag === 'textarea' || tag === 'select' || node?.isContentEditable) return true
  return false
}

function errText(err: unknown): string {
  return String((err as Error)?.message ?? err)
}

export function useKeyboard(): void {
  const { t } = useTranslation('annotate')
  useEffect(() => {
    const editLabelAction = () => {
      const s = useAnnotateStore.getState()
      const sel = s.selected.filter((i) => i >= 0 && i < s.shapes.length)
      if (sel.length !== 1) return
      void openLabelDialog({
        x: Math.round(window.innerWidth / 2 - 130),
        y: Math.round(window.innerHeight / 2 - 120),
        mode: 'edit',
      }).then((res) => {
        if (!res?.label) return
        const st = useAnnotateStore.getState()
        const idx = sel[0]
        if (idx >= st.shapes.length) return
        if (res.label === st.shapes[idx].label) return
        st.replaceShape(idx, { ...st.shapes[idx], label: res.label })
        if (!st.classes.includes(res.label)) void st.addClassQuiet(res.label)
      })
    }

    const runSmartSingle = async () => {
      const s = useAnnotateStore.getState()
      if (!s.currentPath || !s.root) {
        s.showNotice(t('notice.smartNoImage'), 'error')
        return
      }
      let weights = getAnnotPrefs().ai.smart_weights
      if (!weights) {
        try {
          const picked = await systemApi.pickFile('weights')
          if (!picked.path) return
          weights = picked.path
          const ai = getAnnotPrefs().ai
          setAnnotPrefs({ ai: { ...ai, smart_weights: weights } })
        } catch (err) {
          useAnnotateStore.getState().showNotice(t('notice.smartFailed', { err: errText(err) }), 'error')
          return
        }
      }
      useAnnotateStore.getState().showNotice(t('notice.smartRunning'), 'info')
      try {
        const res = await annotateApi.smartSingle({ path: s.currentPath, weights })
        const st = useAnnotateStore.getState()
        if (st.currentPath !== s.currentPath) return
        if (!res.shapes.length) {
          st.showNotice(t('notice.smartNone'), 'info')
          return
        }
        const labels = Array.from(new Set(res.shapes.map((sh) => sh.label).filter(Boolean)))
        for (const label of labels) {
          if (!st.classes.includes(label)) void st.addClassQuiet(label)
        }
        st.addShapes(res.shapes)
        useAnnotateStore.getState().showNotice(t('notice.smartDone', { count: res.count }), 'info')
      } catch (err) {
        useAnnotateStore.getState().showNotice(t('notice.smartFailed', { err: errText(err) }), 'error')
      }
    }

    const runAction = (id: string, e: KeyboardEvent): boolean => {
      const s = useAnnotateStore.getState()
      switch (id) {
        case 'tool.select': s.setTool('select'); return true
        case 'tool.rect': s.setTool('rect'); return true
        case 'tool.polygon': s.setTool('polygon'); return true
        case 'tool.circle': s.setTool('circle'); return true
        case 'tool.line': s.setTool('line'); return true
        case 'tool.point': s.setTool('point'); return true
        case 'tool.brush': s.setTool('brush'); return true
        case 'tool.ai': s.setTool('ai'); return true
        case 'file.prev': void s.openPrev(false); return true
        case 'file.next': void s.openNext(false); return true
        case 'file.copyPrev': void s.openPrev(true); return true
        case 'file.copyNext': void s.openNext(true); return true
        case 'file.pickRoot': void s.pickRoot(); return true
        case 'edit.undo':
          if (e.shiftKey) s.redo()
          else s.undo()
          return true
        case 'edit.redo': s.redo(); return true
        case 'edit.save':
          void s.saveCurrent().then((res) => {
            if (!res.ok && res.error) {
              useAnnotateStore.getState().showNotice(
                t('card.fileops.saveFailed', { err: res.error }), 'error',
              )
            }
          })
          return true
        case 'edit.delete':
          if (s.selected.length) s.deleteShapes(s.selected)
          return true
        case 'edit.copy': s.copySelection(); return true
        case 'edit.paste': s.paste(); return true
        case 'edit.duplicate': s.duplicateSelection(); return true
        case 'edit.label': editLabelAction(); return true
        case 'canvas.removePoint':
          if (dispatchCanvasCommand('remove-point')) return true
          if (s.selected.length) s.deleteShapes(s.selected)
          return true
        case 'canvas.insertEdgePoint': dispatchCanvasCommand('insert-edge-point'); return true
        case 'view.fit': s.requestFit(); return true
        case 'view.fitWidth': s.requestWidth(); return true
        case 'view.actual': s.requestActual(); return true
        case 'view.zoomIn': s.requestZoomIn(); return true
        case 'view.zoomOut': s.requestZoomOut(); return true
        case 'view.toggleVisibility': s.toggleAllVisibility(); return true
        case 'view.toggleZoomMode':
          s.setViewOpts({ zoomMode: s.viewOpts.zoomMode === 'keepPrev' ? 'fit' : 'keepPrev' })
          return true
        case 'ai.single': void runSmartSingle(); return true
        case 'ai.finish':
          if (s.tool !== 'ai') return false
          aiAssist.finalize(true)
          return true
        default: return false
      }
    }

    const onKey = (e: KeyboardEvent) => {
      if (isEditable(e.target)) return
      if (isLabelDialogOpen()) return
      const s = useAnnotateStore.getState()
      if (s.guard || s.settingsOpen || s.batchDialogOpen || s.reviewSuspects) return

      const bindings = getAnnotPrefs().keybindings
      for (const def of KEY_ACTION_DEFS) {
        if (!comboMatches(e, bindings[def.id] ?? '')) continue
        if (runAction(def.id, e)) {
          e.preventDefault()
          e.stopPropagation()
          return
        }
      }

      if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === '[' || e.key === ']')) {
        if (s.tool === 'brush') {
          e.preventDefault()
          s.setBrushWidth(s.brushWidth + (e.key === ']' ? 4 : -4))
        }
        return
      }
      if (e.key === 'Escape') {
        if (dispatchCanvasCommand('escape')) {
          e.preventDefault()
          return
        }
        if (s.tool !== 'select') {
          s.setTool('select')
          e.preventDefault()
          return
        }
        s.clearSelection()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [t])
}
