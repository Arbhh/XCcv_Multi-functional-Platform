/** 内置控制台卡片清单：新增控件在此追加一条定义即可。 */
import type { AnnotCardDef } from '../registry'
import { displayCard } from './DisplayCard'
import { fileOpsCard } from './FileOpsCard'
import { labelsCard } from './LabelsCard'
import { statsCard } from './StatsCard'
import { annotationsCard } from './AnnotationsCard'
import { classFilterCard } from './ClassFilterCard'
import { settingsCard } from './SettingsCard'

export const BUILTIN_ANNOT_CARDS: AnnotCardDef[] = [
  displayCard,
  fileOpsCard,
  labelsCard,
  statsCard,
  annotationsCard,
  classFilterCard,
  settingsCard,
]
