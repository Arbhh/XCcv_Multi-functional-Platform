import { useEffect, useRef } from 'react'

/**
 * 页面根元素确定高度钩子：壳内滚动容器（主窗 .home-body / 平台壳
 * .shell-body）只有 flex:1 + min-height:0，没有显式 height，子页
 * height:100% 解析失败回退 auto，会被内容撑长导致整页滚动。
 * 挂载后读父容器可视高（clientHeight）写入页面根的内联 px 高，
 * 并用 ResizeObserver 跟随父容器尺寸变化（窗口缩放同步）——
 * Chromium 83 稳定可用，不依赖百分比高度解析。
 */
export function useShellBodyHeight() {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = ref.current
    const host = el?.parentElement
    if (!el || !host) return
    const apply = () => {
      el.style.height = `${host.clientHeight}px`
    }
    apply()
    const ro = new ResizeObserver(apply)
    ro.observe(host)
    return () => ro.disconnect()
  }, [])
  return ref
}
