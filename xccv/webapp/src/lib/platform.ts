/** 宿主平台识别：Linux 上隐藏/降级仅 Windows 提供的入口（如 C# 测试）。 */

/** 是否运行在 Linux 桌面（浏览器开发态同样按 UA 判断） */
export function isLinuxHost(): boolean {
  if (typeof navigator === 'undefined') return false
  const ua = navigator.userAgent || ''
  return /Linux/i.test(ua) && !/Android/i.test(ua)
}
