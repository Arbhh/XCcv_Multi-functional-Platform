import { Button, Checkbox, Popover } from 'antd'
import { CaretDownOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import './training.css'

export interface SeriesCatalog {
  key: string
  labelKey: string
}

/** 目录键 → i18n 标签键（目录外的键回退裸键）。 */
export function catalogLabel(catalog: SeriesCatalog[], key: string): string {
  return catalog.find((s) => s.key === key)?.labelKey ?? key
}

/** 曲线元素筛选下拉（「筛选指标」形态：紧凑按钮 + 全选/逐项勾选面板；
 * 勾选即改曲线显示，面板不随勾选收起，便于连续增删）。
 * 训练可视化单记录曲线与模型对比窗多记录曲线共用（训练记录页 +
 * 独立对比窗路由，样式随组件自带导入）。 */
export default function SeriesPicker({ label, catalog, available, value, onChange, testId }: {
  label: string
  catalog: SeriesCatalog[]
  available: string[]
  value: string[]
  onChange: (keys: string[]) => void
  testId: string
}) {
  const { t } = useTranslation('training')
  const allChecked = available.length > 0 && value.length >= available.length
  return (
    <div className="chart-picker-row">
      <Popover trigger="click" placement="bottomLeft" content={
        <div className="series-picker-panel">
          <Checkbox checked={allChecked}
            indeterminate={value.length > 0 && value.length < available.length}
            onChange={(e) => onChange(e.target.checked ? [...available] : [])}>
            {t('run.selectAll')}
          </Checkbox>
          <div className="series-picker-list">
            {available.map((k) => (
              <Checkbox key={k} checked={value.includes(k)}
                onChange={(e) => {
                  const next = e.target.checked ? [...value, k] : value.filter((x) => x !== k)
                  onChange(next)
                }}>
                {t(catalogLabel(catalog, k))}
              </Checkbox>
            ))}
          </div>
        </div>
      }>
        <Button size="small" data-testid={testId}>
          {label}
          <CaretDownOutlined />
        </Button>
      </Popover>
    </div>
  )
}
