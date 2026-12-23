/**
 * 桌面壳（Tauri）适配层：壳识别与壳 IPC。浏览器开发态一律视为「非壳」，
 * 相关能力静默不生效。
 */
import { invoke, isTauri } from '@tauri-apps/api/core'

export interface ShellInfo {
  /** 本进程承载的平台键（main / training / annotation …） */
  key: string
  app_root: string
  /** 自检模式：页面握手完成后向壳报告并退出 */
  selftest: boolean
  dev: boolean
  /** 浏览器档案目录：同一壳进程的全部窗口必须共用 */
  data_dir: string
}

/** 是否运行在桌面壳内 */
export function isShell(): boolean {
  return isTauri()
}

let cached: Promise<ShellInfo> | null = null

/** 壳信息（进程级缓存） */
export function shellInfo(): Promise<ShellInfo> {
  if (!cached) cached = invoke<ShellInfo>('shell_info')
  return cached
}

/** 自检模式：向壳报告握手结果（非壳内为空操作） */
export async function reportSelftest(ok: boolean, detail = ''): Promise<void> {
  if (!isShell()) return
  try {
    await invoke('selftest_report', { ok, detail })
  } catch {
    // 非壳内或壳已退出：忽略
  }
}

let errorReportingInstalled = false

/** 页面脚本错误与未处理 Promise 拒绝转写壳日志（排障留痕；非壳内为空操作） */
export function installShellErrorReporting(): void {
  if (!isShell() || errorReportingInstalled) return
  errorReportingInstalled = true
  const send = (kind: string, text: string) => {
    void invoke('page_log', { kind, text }).catch(() => undefined)
  }
  window.addEventListener('error', (e) => {
    send('error', `${e.message} @${e.filename}:${e.lineno}`)
  })
  window.addEventListener('unhandledrejection', (e) => {
    const reason = e.reason as { message?: string } | undefined
    send('rejection', String(reason?.message ?? e.reason))
  })
}
