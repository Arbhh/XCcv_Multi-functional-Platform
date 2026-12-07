/** 功能域元数据：页面注册表与主界面卡片共用的最小契约。 */
export interface DomainMeta {
  /** 域标识（与桌面端平台注册表对齐的稳定 id） */
  id: string
  title: string
  description: string
  /** 所属迁移批次（卡片徽标展示用的人读表述） */
  phase: '测试平台批' | '训练与工具批' | '标注批' | '壳集成批'
  /** 当前是否已开放（随各域 Web 化进度翻转） */
  available: boolean
  /** 开放后进入的页面路由段（未开放为空） */
  route?: string
}
