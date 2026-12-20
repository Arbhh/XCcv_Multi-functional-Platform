/**
 * 标注控制台卡片注册表：卡片各自独立成模块，面板与布局偏好只认注册表，
 * 不在别处维护硬编码卡片清单。新增控件只需在 cards/ 下新建模块并在
 * cards/index.ts 登记一条。
 */
import type { ComponentType } from 'react'
import { BUILTIN_ANNOT_CARDS } from './cards'

export interface AnnotCardDef {
  /** 布局偏好持久化标识（稳定不可变） */
  id: string
  /** 卡片标题 i18n 键（annotate 命名空间） */
  titleKey: string
  /** 卡片内容组件，自行订阅所需 store 状态 */
  component: ComponentType
  /** 是否默认显示；缺省只出现在「添加组件」菜单 */
  defaultVisible?: boolean
  /** 添加菜单与默认布局顺序 */
  order: number
}

const registry = new Map<string, AnnotCardDef>()

/** 注册控制台卡片：同 id 覆盖，后续扩展可调用本入口 */
export function registerAnnotCard(def: AnnotCardDef): void {
  registry.set(def.id, def)
}

export function getAnnotCard(id: string): AnnotCardDef | undefined {
  return registry.get(id)
}

export function listAnnotCards(): AnnotCardDef[] {
  return Array.from(registry.values()).sort((a, b) => a.order - b.order)
}

export function defaultAnnotCardIds(): string[] {
  return listAnnotCards().filter((c) => c.defaultVisible === true).map((c) => c.id)
}

export function isAnnotCardId(id: string): boolean {
  return registry.has(id)
}

for (const def of BUILTIN_ANNOT_CARDS) registerAnnotCard(def)
