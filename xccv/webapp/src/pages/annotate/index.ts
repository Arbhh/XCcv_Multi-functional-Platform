import type { DomainMeta } from '../types'

export const meta: DomainMeta = {
  id: 'annotate',
  title: '标注',
  description: 'Web 标注画布与智能辅助（矩形 / 多边形 / SAM / 预标注）',
  phase: '标注批',
  available: false,
  // 主界面=分发枢纽：Web 版迁移前点击拉起既有标注平台独立进程
  launchKey: 'annotation',
}
