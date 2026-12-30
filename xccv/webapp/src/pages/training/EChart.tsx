import { useEffect, useMemo, useRef, useState } from 'react'
import * as echarts from 'echarts'

interface Props {
  option: Record<string, unknown>
  /** 固定像素高，或随容器宽换算的比例函数（混淆矩阵/数据集图宽高比自适应） */
  height?: number | ((width: number) => number)
  testId?: string
}

/** 图高随容器宽比例（0.32*宽，200~320 钳制）——混淆矩阵/数据集三图共用 */
export function ratioHeight(width: number): number {
  return Math.round(Math.min(320, Math.max(200, width * 0.32)))
}

/** ECharts React 封装（echarts 6；option 变化 setOption 增量更新，容器自适应）。 */
export default function EChart({ option, height = 240, testId }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const chart = useRef<echarts.ECharts | null>(null)
  const optKey = useMemo(() => JSON.stringify(option), [option])
  // 变更检测用 JSON 键（函数不可序列化），但 setOption 必须传原对象——
  // JSON.parse(optKey) 会把 symbolSize/tooltip.formatter 等函数静默剥掉，
  // ECharts 回落默认渲染（尺寸分布圆因此全部同尺寸）
  const optRef = useRef(option)
  useEffect(() => {
    optRef.current = option
  })
  const [h, setH] = useState(() => (typeof height === 'function' ? 240 : height))

  useEffect(() => {
    const el = host.current
    if (!el) return
    const c = echarts.init(el)
    chart.current = c
    const ro = new ResizeObserver(() => {
      // 高度随容器宽比例换算（宽度变化时宽高比保持），再 resize 跟随
      if (typeof height === 'function' && el.clientWidth > 0) {
        setH(height(el.clientWidth))
      }
      if (el.clientWidth > 0) c.resize()
    })
    ro.observe(el)
    return () => {
      ro.disconnect()
      c.dispose()
      chart.current = null
    }
    // height 函数引用稳定（模块级或内联箭头）——内联时 effect 只在挂载建一次，
    // 高度换算经 setH 生效，无需重建实例
  }, [])

  useEffect(() => {
    chart.current?.setOption(optRef.current as Record<string, unknown>, { notMerge: true })
    // 测试钩子：记录本次透传的原 option（E2E 结构锁断言 symbolSize/
    // formatter 等函数未被 JSON 序列化剥掉）
    const hostEl = host.current as (HTMLElement & { __xcOption?: Record<string, unknown> }) | null
    if (hostEl) hostEl.__xcOption = optRef.current as Record<string, unknown>
  }, [optKey])

  return <div ref={host} style={{ height: h }} data-testid={testId} />
}
