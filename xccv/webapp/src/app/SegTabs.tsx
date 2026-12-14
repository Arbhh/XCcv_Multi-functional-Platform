/**
 * 分控件：桌面端 QPushButton#seg 可勾选钮同款（选中 = 浅青底 + 深青字）。
 *
 * 不用 antd Segmented——其滑块缩块依赖的逻辑属性/测量在壳内核 Chromium 83
 * 下缺失，悬浮与选中高亮会错位；本控件纯 class 驱动，壳内表现一致。
 */
export interface SegOption<T extends string> {
  value: T
  label: string
}

export default function SegTabs<T extends string>({ value, options, onChange, ariaLabel }: {
  value: T
  options: Array<SegOption<T>>
  onChange: (v: T) => void
  ariaLabel?: string
}) {
  return (
    <span className="seg-group" role="radiogroup" aria-label={ariaLabel}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          className={o.value === value ? 'seg-btn seg-btn-on' : 'seg-btn'}
          onClick={() => o.value !== value && onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </span>
  )
}
