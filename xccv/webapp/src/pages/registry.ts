import type { DomainMeta } from './types'
import { meta as annotate } from './annotate'
import { meta as dashboard } from './dashboard'
import { meta as defectgen } from './defectgen'
import { meta as deploy } from './deploy'
import { meta as flow } from './flow'
import { meta as modeltools } from './modeltools'
import { meta as settings } from './settings'
import { meta as testing } from './testing'
import { meta as training } from './training'
import { meta as workbench } from './workbench'

/** 功能域注册表：目录顺序即主界面卡片顺序（与 Qt 主界面一致）。 */
export const domains: DomainMeta[] = [
  dashboard,
  annotate,
  training,
  testing,
  deploy,
  workbench,
  modeltools,
  flow,
  defectgen,
  settings,
]
