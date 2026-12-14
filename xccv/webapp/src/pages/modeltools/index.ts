import type { DomainMeta } from '../types'

export const meta: DomainMeta = {
  id: 'modeltools',
  title: '模型工具',
  description: '结构化剪枝 / 加速导出（TensorRT·OpenVINO）/ 一致性 / 数据工具',
  phase: '训练与工具批',
  available: true,
  route: 'tools',
  // 主界面=分发枢纽：模型工具是独立平台窗（页内导航仅浏览器开发态）
  launchKey: 'tools',
}
