/** 宿主平台识别：Linux 上隐藏/降级仅 Windows 提供的入口（如 C# 测试）。
 *
 * 权威来源是桥自举 system.bootstrap().platform（sys.platform：'win32' /
 * 'linux' / 'darwin'）；浏览器 UA 不再作为判定依据（Playwright 设备 UA
 * 固定含 Linux，会导致 CI 断言失配与误隐藏）。未自举完成前按非 Linux 处理。
 */

let hostPlatform: string | null = null

/** 桥自举后写入宿主平台（applyBootstrap 调用） */
export function setHostPlatform(platform: string): void {
  hostPlatform = platform ? String(platform).toLowerCase() : null
}

/** 是否运行在 Linux 桌面宿主（未自举/浏览器态返回 false） */
export function isLinuxHost(): boolean {
  return hostPlatform === 'linux'
}
