import { useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import { labelColor } from '../../lib/color'
import { useAnnotateStore } from '../../store'
import type { AnnotCardDef } from '../registry'

function StatsCard() {
  const { t } = useTranslation('annotate')
  const files = useAnnotateStore((s) => s.files)
  const classes = useAnnotateStore((s) => s.classes)
  const shapes = useAnnotateStore((s) => s.shapes)
  const labeled = useMemo(() => files.filter((f) => f.labeled).length, [files])
  const byClass = useMemo(() => {
    const out: Record<string, number> = {}
    for (const s of shapes) out[s.label] = (out[s.label] ?? 0) + 1
    return out
  }, [shapes])
  const entries = Object.entries(byClass)
  return (
    <div className="annot-card-content">
      <div className="annot-stats">
        <div className="annot-stats-row">
          <span>{t('card.stats.images')}</span><span data-testid="annot-stats-images">{files.length}</span>
        </div>
        <div className="annot-stats-row">
          <span>{t('card.stats.labeled')}</span><span data-testid="annot-stats-labeled">{labeled}</span>
        </div>
        <div className="annot-stats-row">
          <span>{t('card.stats.shapes')}</span><span data-testid="annot-stats-shapes">{shapes.length}</span>
        </div>
        <div className="annot-stats-row">
          <span>{t('card.stats.classCount')}</span><span>{classes.length}</span>
        </div>
      </div>
      <div className="annot-stats-sub">{t('card.stats.byClass')}</div>
      {entries.length === 0 ? (
        <div className="annot-muted">{t('card.stats.none')}</div>
      ) : (
        entries.map(([label, n]) => (
          <div className="annot-stats-row annot-stats-by" key={label}>
            <span className="annot-stats-class">
              <span className="annot-label-sw" style={{ background: labelColor(label, classes) }} />
              {label}
            </span>
            <span>{n}</span>
          </div>
        ))
      )}
    </div>
  )
}

export const statsCard: AnnotCardDef = {
  id: 'stats',
  titleKey: 'card.stats.title',
  component: StatsCard,
  defaultVisible: true,
  order: 40,
}
