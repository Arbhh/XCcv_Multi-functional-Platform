import type { DomainMeta } from '../types'

export const meta: DomainMeta = {
  id: 'training',
  title: '训练平台',
  description: '项目管理 / 配置训练 / 实时曲线 / 历史视图',
  phase: '训练与工具批',
  available: true,
  route: 'training',
  // 主界面=分发枢纽：训练平台是独立平台窗（页内导航仅浏览器开发态）
  launchKey: 'training',
}
