import type { DomainMeta } from '../types'

export const meta: DomainMeta = {
  id: 'annotate',
  title: '标注',
  description: 'Web 标注画布与智能辅助（矩形 / 多边形 / SAM / 预标注）',
  phase: '标注批',
  available: true,
  route: 'annotate',
  // 主界面=分发枢纽：标注平台是独立平台窗（页内导航仅浏览器开发态）
  launchKey: 'annotation',
}
