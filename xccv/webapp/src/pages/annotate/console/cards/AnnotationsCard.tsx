import { useTranslation } from 'react-i18next'
import { labelColor } from '../../lib/color'
import { openLabelDialog } from '../../dialog/labelDialogHost'
import { useAnnotateStore } from '../../store'
import type { AnnotCardDef } from '../registry'

const TYPE_KEYS: Record<string, string> = {
  rectangle: 'card.annotations.typeRect',
  polygon: 'card.annotations.typePolygon',
  circle: 'card.annotations.typeCircle',
  line: 'card.annotations.typeLine',
  linestrip: 'card.annotations.typeLinestrip',
  point: 'card.annotations.typePoint',
  mask: 'card.annotations.typeMask',
}

function AnnotationsCard() {
  const { t } = useTranslation('annotate')
  const classes = useAnnotateStore((s) => s.classes)
  const shapes = useAnnotateStore((s) => s.shapes)
  const selected = useAnnotateStore((s) => s.selected)
  const hidden = useAnnotateStore((s) => s.hidden)
  const classFilter = useAnnotateStore((s) => s.classFilter)
  const selectOnly = useAnnotateStore((s) => s.selectOnly)
  const toggleSelect = useAnnotateStore((s) => s.toggleSelect)
  const deleteShapes = useAnnotateStore((s) => s.deleteShapes)
  const toggleHidden = useAnnotateStore((s) => s.toggleHidden)
  const reorderShape = useAnnotateStore((s) => s.reorderShape)
  const replaceShape = useAnnotateStore((s) => s.replaceShape)
  const visible = shapes
    .map((s, idx) => ({ s, idx }))
    .filter(({ s }) => !classFilter || s.label === classFilter)

  const editLabel = async (idx: number, x: number, y: number) => {
    const res = await openLabelDialog({ x, y, mode: 'edit' })
    if (!res?.label) return
    const st = useAnnotateStore.getState()
    if (idx >= st.shapes.length) return
    if (res.label === st.shapes[idx].label) return
    replaceShape(idx, { ...st.shapes[idx], label: res.label })
    if (!st.classes.includes(res.label)) void st.addClassQuiet(res.label)
  }

  if (visible.length === 0) {
    return <div className="annot-card-content"><div className="annot-muted">{t('card.annotations.empty')}</div></div>
  }
  return (
    <div className="annot-card-content">
      <div className="annot-obj-list">
        {visible.map(({ s, idx }) => {
          const isHidden = hidden.includes(idx)
          const isSelected = selected.includes(idx)
          return (
            <div
              key={idx}
              className={`annot-obj-row${isSelected ? ' active' : ''}`}
              data-testid="annot-obj-row"
              data-index={idx}
            >
              <button
                type="button"
                className={`annot-obj-vis${isHidden ? ' off' : ''}`}
                title={isHidden ? t('card.annotations.show') : t('card.annotations.hide')}
                aria-label={isHidden ? t('card.annotations.show') : t('card.annotations.hide')}
                aria-pressed={!isHidden}
                data-testid="annot-obj-vis"
                data-hidden={isHidden ? '1' : '0'}
                onClick={() => toggleHidden(idx)}
              >
                {isHidden ? '✕' : '◉'}
              </button>
              <button
                type="button"
                className="annot-obj-main"
                data-testid="annot-obj-item"
                data-index={idx}
                onClick={(e) => {
                  if (e.ctrlKey || e.metaKey) toggleSelect(idx)
                  else selectOnly(idx)
                }}
                onDoubleClick={(e) => void editLabel(idx, e.clientX, e.clientY)}
              >
                <span className="annot-label-sw" style={{ background: labelColor(s.label, classes) }} />
                <span className="annot-obj-label">{s.label}</span>
                <span className="annot-obj-type">{t(TYPE_KEYS[s.shape_type] ?? 'card.annotations.typeOther')}</span>
              </button>
              <span className="annot-obj-order">
                <button
                  type="button"
                  className="annot-obj-order-btn"
                  title={t('card.annotations.moveUp')}
                  aria-label={t('card.annotations.moveUp')}
                  data-testid="annot-obj-up"
                  disabled={idx === 0}
                  onClick={() => reorderShape(idx, idx - 1)}
                >
                  ▲
                </button>
                <button
                  type="button"
                  className="annot-obj-order-btn"
                  title={t('card.annotations.moveDown')}
                  aria-label={t('card.annotations.moveDown')}
                  data-testid="annot-obj-down"
                  disabled={idx >= shapes.length - 1}
                  onClick={() => reorderShape(idx, idx + 1)}
                >
                  ▼
                </button>
              </span>
              <button
                type="button"
                className="annot-obj-del"
                title={t('card.annotations.delete')}
                aria-label={t('card.annotations.delete')}
                data-testid="annot-obj-del"
                onClick={() => deleteShapes([idx])}
              >
                ×
              </button>
            </div>
          )
        })}
      </div>
    </div>
  )
}

export const annotationsCard: AnnotCardDef = {
  id: 'annotations',
  titleKey: 'card.annotations.title',
  component: AnnotationsCard,
  defaultVisible: true,
  order: 50,
}
