/**
 * 由桌面壳承接的 gui 命令：需要原生窗口或系统对话框的命令不进 Python 宿主，
 * 在壳内直接完成并按同一信封回包。其余 gui 命令（系统打开、拉起平台）
 * 由无头桥宿主承接，这里不拦截。
 */
import i18next from 'i18next'
import { invoke } from '@tauri-apps/api/core'
import { open } from '@tauri-apps/plugin-dialog'
import { isShell } from './tauri'
import { closeShellWindow, openShellWindow, subWindowSpecs } from './windows'
import { syncIsland } from './island'

const t = (key: string, opts?: Record<string, unknown>): string =>
  i18next.t(`common:${key}`, { defaultValue: key, ...opts })

type ShellHandler = (args: Record<string, unknown>) => Promise<unknown>

const str = (value: unknown): string => (typeof value === 'string' ? value : '')

/** 部署页三张卡片 → 独立平台壳键（一平台一 exe）。 */
export const DEPLOY_VIEW_KEYS: Record<string, string> = {
  service: 'deploy',
  models: 'model_load',
  csharp: 'csharp_test',
}

/** 文件选择器过滤规则（与原桌面壳一致）；文案在调用时取，避免早于词表初始化 */
function fileFilter(kind: string): { name: string; extensions: string[] } {
  const extensions = kind === 'image' ? ['jpg', 'jpeg', 'png', 'bmp', 'webp', 'tif', 'tiff']
    : kind === 'flow' ? ['json']
      : kind === 'xcvop' ? ['xcvop']
        : ['pt', 'pth', 'engine', 'ovir', 'xvap', 'onnx']
  const nameKey = kind === 'image' ? 'dialog.image' : kind === 'flow' ? 'dialog.flow'
    : kind === 'xcvop' ? 'dialog.xcvop' : 'dialog.weights'
  return { name: t(nameKey), extensions }
}

const picked = async (path: string | string[] | null | undefined): Promise<{ path: string }> =>
  ({ path: (Array.isArray(path) ? path[0] : path) ?? '' })

/** 再起一个壳进程；失败以 {opened: false, error} 回包（不走错误信封） */
export async function launchPlatformExe(key: string, arg?: string): Promise<{ opened: boolean; error?: string }> {
  try {
    await invoke('launch_platform', { key, arg: arg || null })
    return { opened: true }
  } catch (e) {
    return { opened: false, error: e instanceof Error ? e.message : String(e) }
  }
}

const SHELL_COMMANDS: Record<string, ShellHandler> = {
  'system.pick_dir': async (args) => picked(await open({
    directory: true, multiple: false, title: str(args.title) || t('dialog.pickDir'),
    defaultPath: str(args.path) || undefined,
  })),
  'system.pick_file': async (args) => picked(await open({
    multiple: false, directory: false, title: t('dialog.pickFile'),
    defaultPath: str(args.path) || undefined,
    filters: [fileFilter(str(args.kind) || 'weights')],
  })),
  // 部署三模块各由独立平台壳进程承载；主界面不再留同进程子窗。
  'deploy.open_window': async (args) => {
    const key = DEPLOY_VIEW_KEYS[str(args.view)]
    return key ? launchPlatformExe(key) : { opened: false, error: t('dialog.unknownView') }
  },
  'deploy.island': async (args) => {
    const enabled = args.enabled === true
    await syncIsland(enabled)
    return { ok: true, enabled }
  },
  // 流程图编辑器是独立平台进程：单实例守卫会把新流程路径转给已开窗口。
  'flow.open_canvas': async (args) => {
    const flowPath = str(args.flow_path)
    if (!flowPath) return { opened: false, error: t('dialog.unknownView') }
    return launchPlatformExe('flow', flowPath)
  },
  'tools.open_window': async (args) => {
    const tool = str(args.tool)
    if (tool === 'defectgen') {
      // 缺陷合成是独立平台进程：壳内再起一个壳进程
      return launchPlatformExe('defectgen')
    }
    let spec = null
    if (tool === 'prune' || tool === 'accel' || tool === 'toolbox') spec = subWindowSpecs[tool]()
    else if (tool.startsWith('toolbox:')) spec = subWindowSpecs.toolboxTool(tool.slice('toolbox:'.length))
    return spec ? openShellWindow(spec) : { opened: false, error: t('dialog.unknownView') }
  },
  'training.open_project_window': async (args) => {
    const name = str(args.name)
    if (!name) return { opened: false, error: t('dialog.emptyProject') }
    return openShellWindow(subWindowSpecs.project(name))
  },
  'training.open_compare_window': async (args) => {
    const project = str(args.project)
    const runs = Array.isArray(args.run_dirs) ? args.run_dirs.filter((r): r is string => !!r) : []
    if (!project || runs.length < 2) return { opened: false, error: t('dialog.needTwoRuns') }
    return openShellWindow(subWindowSpecs.compare(project, runs))
  },
  // 平台拉起由壳直接再起一个壳进程（单实例守卫会把参数转给已在运行的平台）
  'system.launch_platform': async (args) => {
    const key = str(args.key)
    if (!key) return { opened: false, error: t('dialog.unknownPlatform') }
    return launchPlatformExe(key, str(args.arg))
  },
  'system.launch_annotation': async (args) => launchPlatformExe('annotation', str(args.dataset)),
}

/**
 * 壳承接则返回执行中的 Promise，否则返回 null（命令照常发往桥宿主）。
 * 失败以 {code, message} 拒绝，传输层转成错误信封。
 */
export function handleShellCommand(cmd: string, args: Record<string, unknown>): Promise<unknown> | null {
  if (!isShell()) return null
  const handler = SHELL_COMMANDS[cmd]
  if (!handler) return null
  return handler(args).catch((err: unknown) => {
    const code = typeof err === 'object' && err && 'code' in err ? String(err.code) : 'internal'
    throw { code, message: String(err instanceof Error ? err.message : err) }
  })
}

/** 服务子窗真正退出时一并收掉灵动岛 */
export function closeIsland(): Promise<void> {
  return closeShellWindow('island')
}
