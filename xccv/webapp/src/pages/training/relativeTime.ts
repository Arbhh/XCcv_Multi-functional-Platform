/** 相对时间文案（对齐 Qt ui_widgets.relative_time 口径）：
 * <60s「刚刚」/ <1h「N 分钟前」/ <1d「N 小时前」/ <30d「N 天前」/ 否则 YYYY-MM-DD。
 * value：epoch 秒（项目卡片 updated_at）或 ISO/本地时间字符串（记录 start_time）。 */
import type { TFunction } from 'i18next'

export function relativeTime(value: number | string, t: TFunction): string {
  const ms = typeof value === 'number' ? value * 1000 : Date.parse(value)
  if (!Number.isFinite(ms)) return typeof value === 'string' ? value : ''
  const secs = (Date.now() - ms) / 1000
  if (secs < 60) return t('run.justNow')
  if (secs < 3600) return t('run.minAgo', { n: Math.floor(secs / 60) })
  if (secs < 86400) return t('run.hourAgo', { n: Math.floor(secs / 3600) })
  if (secs < 86400 * 30) return t('run.dayAgo', { n: Math.floor(secs / 86400) })
  const d = new Date(ms)
  const p = (x: number): string => String(x).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`
}
