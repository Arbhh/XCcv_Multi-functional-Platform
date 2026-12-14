import i18next from 'i18next'

/**
 * 后端数据值 → 展示文案映射层（英文化根修）。
 *
 * 后端下发的 task/task_label 与模型目录说明（catalog.py）为 zh 数据值，
 * 直接上屏在英文态漏中文——与 verdict 标签及 cat 分类映射同族。本模块
 * 统一走 i18n 映射，缺键 defaultValue 回退原值（兼容新增模型/自定义任务）。
 * 显式 training: 命名空间前缀，测试平台/模型工具等域均可复用同一张表。
 */

/** 任务枚举 key（detection/segmentation/...）→ 本地化名称；原值回退。 */
export function taskLabelText(task: string | undefined, fallback?: string): string {
  if (!task) return fallback || ''
  return i18next.t(`training:task.${task}`, { defaultValue: fallback || task })
}

/** 模型 name → 本地化说明；原值（后端 desc）回退。 */
export function modelDescText(name: string | undefined, fallback?: string): string {
  if (!name) return fallback || ''
  return i18next.t(`training:model.${name}.desc`, { defaultValue: fallback || name })
}
