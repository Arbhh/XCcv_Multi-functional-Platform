import { Select } from 'antd'
import { useTranslation } from 'react-i18next'
import { classColor } from '../../lib/format'
import { useTestingStore } from './useTestingStore'

/** 右列：目标筛选（选定类别后画布与列表只显示该目标） */
export default function FilterPanel() {
  const { t } = useTranslation('testing')
  const model = useTestingStore((s) => s.model)
  const classFilter = useTestingStore((s) => s.classFilter)
  const setDisplay = useTestingStore((s) => s.setDisplay)
  const isCls = model?.task === 'classification'
  // 单类任务（异常检测/OCR）类别筛选无意义——与分类一并禁用
  const filterOff = isCls || model?.task === 'anomaly' || model?.task === 'ocr'

  return (
    <div className="panel" data-testid="filter-panel">
      <div className="panel-title">{t('filter.title')}</div>
      <Select
        aria-label={t('filter.title')}
        className="full"
        disabled={!model || filterOff}
        value={classFilter ?? undefined}
        options={[
          { value: -1, label: t('filter.all') },
          ...(model?.classes ?? []).map((name, id) => ({
            value: id,
            label: (
              <span>
                <span className="class-dot" style={{ background: classColor(id) }} />
                {name}
              </span>
            ),
          })),
        ]}
        onChange={(v) => setDisplay({ classFilter: v < 0 ? null : Number(v) })}
        popupMatchSelectWidth={false}
      />
      <div className="panel-hint">{t('filter.hint')}</div>
    </div>
  )
}
