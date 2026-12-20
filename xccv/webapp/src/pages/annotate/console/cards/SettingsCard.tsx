import { Checkbox } from 'antd'
import { useTranslation } from 'react-i18next'
import { useAnnotateStore } from '../../store'
import type { AnnotCardDef } from '../registry'

function SettingsCard() {
  const { t } = useTranslation('annotate')
  const classes = useAnnotateStore((s) => s.classes)
  const activeLabel = useAnnotateStore((s) => s.activeLabel)
  const setActiveLabel = useAnnotateStore((s) => s.setActiveLabel)
  const autoSave = useAnnotateStore((s) => s.autoSave)
  const setAutoSave = useAnnotateStore((s) => s.setAutoSave)
  return (
    <div className="annot-card-content">
      <div className="annot-form-row">
        <span className="annot-form-label">{t('card.settings.defaultLabel')}</span>
        <select
          className="annot-select"
          value={activeLabel ?? ''}
          onChange={(e) => setActiveLabel(e.target.value === '' ? null : e.target.value)}
          data-testid="annot-settings-default-label"
        >
          <option value="">{t('card.settings.noLabel')}</option>
          {classes.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
      </div>
      <div className="annot-check-row">
        <Checkbox
          checked={autoSave}
          onChange={(e) => setAutoSave(e.target.checked)}
          data-testid="annot-settings-autosave"
        >
          {t('card.settings.autoSave')}
        </Checkbox>
      </div>
    </div>
  )
}

export const settingsCard: AnnotCardDef = {
  id: 'settings',
  titleKey: 'card.settings.title',
  component: SettingsCard,
  order: 70,
}
