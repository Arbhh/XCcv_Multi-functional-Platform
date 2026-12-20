import { Checkbox, Slider } from 'antd'
import { useTranslation } from 'react-i18next'
import { useAnnotateStore } from '../../store'
import type { AnnotCardDef } from '../registry'

function DisplayCard() {
  const { t } = useTranslation('annotate')
  const viewOpts = useAnnotateStore((s) => s.viewOpts)
  const setViewOpts = useAnnotateStore((s) => s.setViewOpts)
  return (
    <div className="annot-card-content">
      <div className="annot-check-row">
        <Checkbox
          checked={viewOpts.showLabels}
          onChange={(e) => setViewOpts({ showLabels: e.target.checked })}
        >
          {t('card.display.labels')}
        </Checkbox>
      </div>
      <div className="annot-check-row">
        <Checkbox
          checked={viewOpts.showFill}
          onChange={(e) => setViewOpts({ showFill: e.target.checked })}
        >
          {t('card.display.fill')}
        </Checkbox>
      </div>
      <div className="annot-check-row">
        <Checkbox
          checked={viewOpts.grayscale}
          onChange={(e) => setViewOpts({ grayscale: e.target.checked })}
        >
          {t('card.display.grayscale')}
        </Checkbox>
      </div>
      <div className="annot-form-row">
        <span className="annot-form-label">{t('card.display.brightness')}</span>
        <Slider
          className="annot-slider"
          min={50}
          max={150}
          value={Math.round(viewOpts.brightness * 100)}
          onChange={(v) => setViewOpts({ brightness: v / 100 })}
          data-testid="annot-display-brightness"
        />
      </div>
      <div className="annot-form-row">
        <span className="annot-form-label">{t('card.display.contrast')}</span>
        <Slider
          className="annot-slider"
          min={50}
          max={150}
          value={Math.round(viewOpts.contrast * 100)}
          onChange={(v) => setViewOpts({ contrast: v / 100 })}
          data-testid="annot-display-contrast"
        />
      </div>
      <div className="annot-form-row">
        <span className="annot-form-label">{t('card.display.zoomMode')}</span>
        <select
          className="annot-select"
          value={viewOpts.zoomMode}
          onChange={(e) => setViewOpts({ zoomMode: e.target.value as 'fit' | 'actual' | 'keepPrev' })}
          data-testid="annot-display-zoom-mode"
        >
          <option value="fit">{t('card.display.zoomFit')}</option>
          <option value="actual">{t('card.display.zoomActual')}</option>
          <option value="keepPrev">{t('card.display.zoomKeepPrev')}</option>
        </select>
      </div>
    </div>
  )
}

export const displayCard: AnnotCardDef = {
  id: 'display',
  titleKey: 'card.display.title',
  component: DisplayCard,
  defaultVisible: true,
  order: 10,
}
