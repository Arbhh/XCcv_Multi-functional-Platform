import { useTranslation } from 'react-i18next'
import { labelColor } from '../../lib/color'
import { useAnnotateStore } from '../../store'
import type { AnnotCardDef } from '../registry'

function ClassFilterCard() {
  const { t } = useTranslation('annotate')
  const classes = useAnnotateStore((s) => s.classes)
  const classFilter = useAnnotateStore((s) => s.classFilter)
  const setClassFilter = useAnnotateStore((s) => s.setClassFilter)
  return (
    <div className="annot-card-content">
      <div className="annot-label-list">
        <button
          type="button"
          className={`annot-label-row${classFilter === null ? ' active' : ''}`}
          data-testid="annot-classfilter-all"
          onClick={() => setClassFilter(null)}
        >
          <span className="annot-label-name">{t('card.classfilter.all')}</span>
        </button>
        {classes.map((c) => (
          <button
            key={c}
            type="button"
            className={`annot-label-row${classFilter === c ? ' active' : ''}`}
            data-testid="annot-classfilter-item"
            onClick={() => setClassFilter(c)}
          >
            <span className="annot-label-sw" style={{ background: labelColor(c, classes) }} />
            <span className="annot-label-name">{c}</span>
          </button>
        ))}
      </div>
    </div>
  )
}

export const classFilterCard: AnnotCardDef = {
  id: 'classfilter',
  titleKey: 'card.classfilter.title',
  component: ClassFilterCard,
  order: 60,
}
