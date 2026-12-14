import type { DomainMeta } from '../types'

export const meta: DomainMeta = {
  id: 'defectgen',
  title: '缺陷合成',
  description: '缺陷样本合成工作台（本域已有本地 Web 服务后端）',
  phase: '训练与工具批',
  available: false,
  // 主界面=分发枢纽：独立平台进程（与 Qt 主界面卡片同语义）
  launchKey: 'defectgen',
}
