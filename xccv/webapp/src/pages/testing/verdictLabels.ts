/**
 * 复判判定与 A/B 比对结论的展示文案映射（三-1/2：判定值是后端 JSON
 * 契约值，直接上屏在英文模式必然夹中文——所有展示位经此处取词）。
 */
import type { TFunction } from 'i18next'
import { VERDICTS, type VerdictStatus } from '../../bridge/contracts'

/** 统计条顺序（未判在末位；与复判面板既有口径一致） */
export const VERDICT_ORDER: VerdictStatus[] = [
  VERDICTS.ok, VERDICTS.missed, VERDICTS.over, VERDICTS.unsure, VERDICTS.unjudged,
]

/** 可人工标记的四状态（不含未判） */
export const MARK_STATUSES: VerdictStatus[] = [
  VERDICTS.ok, VERDICTS.missed, VERDICTS.over, VERDICTS.unsure,
]

export function verdictLabel(s: VerdictStatus, t: TFunction): string {
  return t(`verdict.label.${s}`)
}
