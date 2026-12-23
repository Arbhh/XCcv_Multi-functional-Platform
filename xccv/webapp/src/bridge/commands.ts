/** 桥命令契约：命令名与事件名的单一声明（与 commands.json 快照对账）。 */
import snapshot from './commands.json' with { type: 'json' }

export interface CommandSpec {
  name: string
  required: string[]
  optional: string[]
  gui: boolean
  desc: string
}

/** 桥命令目录快照（由本地应用侧目录生成） */
export const COMMAND_SNAPSHOT = snapshot as CommandSpec[]

/** 前端使用的命令名全集（新增命令须同步两侧并重新生成快照） */
export const COMMAND_NAMES = [
  'annot.archive',
  'annot.classes',
  'annot.list',
  'annot.ok_dir',
  'annot.open',
  'annot.prefs_get',
  'annot.prefs_set',
  'annot.save',
  'annot.smart_single',
  'anno.batch_cancel',
  'anno.batch_start',
  'sam.decode',
  'sam.encode',
  'sam.models',
  'sam.params',
  'image.load',
  'augment.preview',
  'dataset.stats',
  'dataset.health',
  'dataset.grid',
  'compare.data',
  'flow.batch',
  'flow.batch_state',
  'flow.batch_stop',
  'flow.canvas',
  'flow.chain_run',
  'flow.custom_import',
  'flow.custom_list',
  'flow.custom_load',
  'flow.custom_reload',
  'flow.custom_save',
  'flow.custom_template',
  'flow.image_data',
  'flow.list_flows',
  'flow.list_images',
  'flow.new_flow',
  'flow.node_library',
  'flow.op_run',
  'flow.open_canvas',
  'flow.pack',
  'flow.preview',
  'flow.run',
  'flow.unpack',
  'training.dev_options_get',
  'training.dev_options_save',
  'deploy.apis',
  'deploy.config',
  'deploy.consistency',
  'deploy.csharp',
  'deploy.island',
  'deploy.metrics',
  'deploy.model_load',
  'deploy.model_unload',
  'deploy.models',
  'deploy.open_window',
  'deploy.regen_key',
  'deploy.start',
  'deploy.status',
  'home.recent_projects',
  'deploy.stop',
  'project.create',
  'project.delete',
  'project.get',
  'project.list',
  'project.save',
  'recommend.settings',
  'review.apply_conf',
  'review.cancel',
  'review.compare',
  'review.generate_flow',
  'review.groups',
  'review.metrics',
  'review.reflow',
  'review.result',
  'review.start',
  'review.state',
  'review.sweep',
  'review.verdict',
  'review.verdicts',
  'system.bootstrap',
  'system.launch_annotation',
  'system.launch_platform',
  'system.open_path',
  'system.pick_dir',
  'system.pick_file',
  'system.reveal_path',
  'system.set_lang',
  'system.set_prefs',
  'system.set_theme',
  'tools.cancel',
  'tools.dataop',
  'tools.export',
  'tools.open_window',
  'tools.prune',
  'tools.state',
  'testing.batch_cancel',
  'testing.batch_start',
  'testing.list_images',
  'testing.load_model',
  'testing.model_info',
  'testing.predict',
  'testing.unload_model',
  'training.delete_run',
  'training.history',
  'training.models',
  'training.open_compare_window',
  'training.open_project_window',
  'training.preflight',
  'training.start',
  'training.state',
  'training.stop',
] as const

export type CommandName = (typeof COMMAND_NAMES)[number]

/** 本地应用 → 页面的推送事件 */
export const EVENT_NAMES = [
  'system.language',
  'system.theme',
  'system.navigate',
  'engine.status',
  'testing.result',
  'testing.batch_progress',
  'testing.batch_done',
  'testing.batch_failed',
  'review.progress',
  'review.done',
  'review.failed',
  'review.cancelled',
  'review.verdicts_changed',
  'review.compare_progress',
  'review.compare_done',
  'review.compare_failed',
  'training.status',
  'training.batch',
  'training.epoch',
  'training.done',
  'training.failed',
  'training.cancelled',
  'training.projects_changed',
  'deploy.status_changed',
  'tools.progress',
  'tools.done',
  'tools.failed',
  'flow.batch_progress',
  'flow.batch_done',
  'flow.batch_failed',
  'annot.saved',
  'annot.open_dir',
  'sam.ready',
  'sam.backend_changed',
  'sam.progress',
  'anno.progress',
  'anno.done',
  'anno.failed',
  'anno.cancelled',
] as const

export type EventName = (typeof EVENT_NAMES)[number]

/** 前后端契约漂移（空数组 = 一致）；桥初始化与契约测试共用 */
export function contractDrift(): string[] {
  const snap = COMMAND_SNAPSHOT.map((s) => s.name).sort()
  const ours: string[] = [...COMMAND_NAMES].sort()
  const drift: string[] = []
  snap.forEach((n) => {
    if (!ours.includes(n)) drift.push(`目录有而前端未声明：${n}`)
  })
  ours.forEach((n) => {
    if (!snap.includes(n)) drift.push(`前端声明而目录没有：${n}`)
  })
  return drift
}
