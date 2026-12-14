import type { DomainMeta } from '../types'

export const meta: DomainMeta = {
  id: 'testing',
  title: '测试平台',
  description: '标准页推理验证与项目复盘（阈值 / OK-NG / A-B 比对）',
  phase: '测试平台批',
  available: true,
  route: 'testing',
  // 主界面=分发枢纽：测试平台是独立平台窗（页内导航仅浏览器开发态）
  launchKey: 'testing',
}
