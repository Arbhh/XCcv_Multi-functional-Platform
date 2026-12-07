import { useEffect, useState, type RefObject } from 'react'

/** 元素内容尺寸（ResizeObserver 跟随），虚拟列表/画布按容器高度铺满时用。 */
export function useElementSize(ref: RefObject<HTMLElement | null>): { width: number; height: number } {
  const [size, setSize] = useState({ width: 0, height: 0 })
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const measure = () => setSize({ width: el.clientWidth, height: el.clientHeight })
    if (typeof ResizeObserver === 'undefined') {
      // 无 ResizeObserver：跟随窗口尺寸
      window.addEventListener('resize', measure)
      return () => window.removeEventListener('resize', measure)
    }
    const ro = new ResizeObserver(measure)
    ro.observe(el)   // observe 即触发首次回调
    return () => ro.disconnect()
  }, [ref])
  return size
}
