/** 通用格式化与配色（测试平台各面板共用）。 */

type UnitTranslate = (key: string, args: Record<string, unknown>) => string

/** 推理耗时文案：<1s 用毫秒，其余用秒 */
export function formatCost(seconds: number, t: UnitTranslate): string {
  const ms = seconds * 1000
  return ms < 1000 ? t('unit.ms', { n: Math.round(ms) }) : t('unit.sec', { n: seconds.toFixed(2) })
}

export function formatMs(ms: number, t: UnitTranslate): string {
  return formatCost(ms / 1000, t)
}

export function percent(v: number): string {
  return `${(v * 100).toFixed(1)}%`
}

export function formatDuration(sec: number | null | undefined): string {
  if (sec === null || sec === undefined) return '—'
  const total = Math.round(sec)
  const h = Math.floor(total / 3600)
  const rest = total % 3600
  const m = Math.floor(rest / 60)
  const s = rest % 60
  const pad = (n: number) => String(n).padStart(2, '0')
  return h ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`
}

/** 类别配色（RGB，按类别索引循环） */
const CLASS_PALETTE: [number, number, number][] = [
  [0, 159, 230], [178, 114, 0], [233, 180, 86], [115, 158, 0],
  [66, 228, 240], [0, 94, 213], [167, 121, 204], [0, 0, 0],
  [89, 89, 89], [227, 206, 166],
]

export function classColor(index: number): string {
  const [r, g, b] = CLASS_PALETTE[((index % CLASS_PALETTE.length) + CLASS_PALETTE.length) % CLASS_PALETTE.length]
  return `rgb(${r},${g},${b})`
}

/** 复盘分组配色（与阈值曲线一致） */
export const REVIEW_COLORS = {
  correct: '#2E9E5B',
  over: '#D64545',
  missed: '#B45309',
  ok: '#2E9E5B',
  ng: '#D64545',
  curveMissed: '#25406B',
} as const

export function basename(path: string): string {
  const norm = path.replace(/\\/g, '/')
  return norm.slice(norm.lastIndexOf('/') + 1) || norm
}

export function dirname(path: string): string {
  const norm = path.replace(/\\/g, '/')
  const idx = norm.lastIndexOf('/')
  return idx > 0 ? norm.slice(0, idx) : ''
}
