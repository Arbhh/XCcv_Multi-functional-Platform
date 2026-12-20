/**
 * 首沿 + 尾沿节流：窗口内的最后一次调用必被补发（否则尾事件丢失，
 * 状态栏缩放/坐标会停留在旧值——E2E 实证）。
 */

export function throttleTrailing<A extends unknown[]>(
  fn: (...args: A) => void, intervalMs: number,
): (...args: A) => void {
  let last = 0
  let timer: number | null = null
  let pending: A | null = null
  const invoke = (args: A) => {
    last = performance.now()
    timer = null
    pending = null
    fn(...args)
  }
  const throttled = (...args: A) => {
    const now = performance.now()
    if (now - last >= intervalMs) {
      invoke(args)
      return
    }
    pending = args
    if (timer === null) {
      timer = window.setTimeout(() => {
        timer = null
        if (pending) invoke(pending)
      }, intervalMs - (now - last))
    }
  }
  return throttled
}
