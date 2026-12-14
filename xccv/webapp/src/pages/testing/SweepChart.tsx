import { useEffect, useMemo, useRef } from 'react'
import uPlot, { type AlignedData, type Axis } from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { useElementSize } from '../../lib/useElementSize'

export interface SweepSeries {
  key: string
  label: string
  color: string
  values: number[]
}

interface Props {
  xs: number[]
  series: SweepSeries[]
  xMax: number
  yMax: number
  ticks: [number, string][]
  decimals: number
  threshold: number
  dark: boolean
  xLabel: string
  onThresholdChange: (value: number) => void
}

const GRAB_PX = 12
const FONT = '12px "Microsoft YaHei", "Segoe UI", system-ui, sans-serif'

/**
 * 阈值扫描曲线（uPlot）：坐标轴固定不随拖动变化，只有阈值竖线可拖。
 * 图表在结构（维度/轴/主题/宽度）变化时重建，数据更新走 setData。
 */
export default function SweepChart({ xs, series, xMax, yMax, ticks, decimals, threshold, dark, xLabel, onThresholdChange }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const size = useElementSize(host)
  const chart = useRef<uPlot | null>(null)
  const thrRef = useRef(threshold)
  const dragging = useRef(false)
  const boldRef = useRef(-1)
  const thrHoverRef = useRef(false)
  const cursorValRef = useRef<HTMLDivElement>(null)

  // 标尺口径：绘图区恰好终止于最后一个主刻度（桌面端 matplotlib 同款）——
  // sweep.x_max（计划上限）可能大于末刻度（如 650 vs 600），多余的未标注
  // 尾巴会让阈值线"看起来"与刻度尺读数错位；数据与拖拽一并截到末刻度。
  const scaleMax = ticks.length ? ticks[ticks.length - 1][0] : xMax
  const xs2 = useMemo(() => xs.filter((v) => v <= scaleMax + 1e-9), [xs, scaleMax])

  const data: AlignedData = useMemo(
    () => [xs2, ...series.map((s) => s.values.slice(0, xs2.length))],
    [xs2, series],
  )

  const shapeKey = [
    series.map((s) => `${s.key}:${s.label}:${s.color}`).join(','),
    xMax, yMax, ticks.map((t) => t[0]).join(','), decimals, dark, size.width, xLabel,
  ].join('|')

  useEffect(() => {
    const el = host.current
    if (!el || size.width < 80) return
    const axis: Axis = {
      stroke: dark ? '#5a5f66' : '#c7c7c7',
      grid: { stroke: dark ? '#2b2d31' : '#ececec', width: 1 },
      size: 48,
      font: FONT,
    }
    const plot = new uPlot(
      {
        width: size.width,
        height: 252,
        padding: [12, 12, 4, 4],
        cursor: { points: { show: false }, drag: { setScale: false, x: false, y: false } },
        legend: { show: true, live: false },
        scales: { x: { range: [0, scaleMax] }, y: { range: [0, yMax] } },
        axes: [
          // x 轴刻度固定（随维度小数位）；y 轴按数量取整
          { ...axis, splits: ticks.map((tk) => tk[0]), values: ticks.map((tk) => tk[1]), label: xLabel },
          { ...axis, values: (_u, splits) => splits.map((v) => String(Math.round(v))) },
        ],
        series: [
          { label: xLabel },
          ...series.map((s) => ({
            label: s.label, stroke: s.color, width: 2,
            points: { show: true, size: 4, fill: s.color },
          })),
        ],
        hooks: {
          draw: [(u) => {
            // 阈值竖线：主色虚线，贯穿绘图区。uPlot 的 valToPos 返回**绘图区
            // 相对**坐标（画到画布须加 bbox.left）；posToVal 同理按区相对取值。
            // 悬停该线时加粗+亮色（悬停无任何反馈则可拖性不可感知）。
            const ctx = u.ctx
            const thrHover = thrHoverRef.current
            const x = Math.round(u.bbox.left + u.valToPos(thrRef.current, 'x')) + 0.5
            ctx.save()
            ctx.strokeStyle = thrHover ? '#1a5fd0' : '#2f6fed'
            ctx.lineWidth = thrHover ? 3.5 : 2
            ctx.setLineDash(thrHover ? [5, 3] : [6, 4])
            ctx.beginPath()
            ctx.moveTo(x, u.bbox.top)
            ctx.lineTo(x, u.bbox.top + u.bbox.height)
            ctx.stroke()
            ctx.restore()
            // 线位自述（绘图区内分数）：端到端断言"线位=读数"，防位置/值漂移复发
            if (el) {
              el.dataset.lineFrac = (
                u.valToPos(thrRef.current, 'x') / Math.max(1, u.bbox.width)
              ).toFixed(4)
            }
          }],
        },
      },
      data,
      el,
    )
    chart.current = plot
    // 曲线悬停加粗（与桌面端阈值面板一致）：图例行或曲线本体悬停时该线
    // 5px / 其余 1.5px + 点放大，可感知度优先
    const setBold = (si: number) => {
      if (boldRef.current === si) return
      boldRef.current = si
      for (let i = 1; i < plot.series.length; i++) {
        const on = i === si
        plot.series[i].width = on ? 5 : 1.5
        const pts = plot.series[i].points
        if (pts) pts.size = on ? 6 : 4
      }
      plot.redraw(true, false)
    }
    boldRef.current = -1
    const rows = Array.from(el.querySelectorAll<HTMLDivElement>('.u-legend .u-series'))
    const offs: Array<() => void> = rows.map((row, i) => {
      const on = () => setBold(i + 1)
      const off = () => setBold(-1)
      row.addEventListener('mouseenter', on)
      row.addEventListener('mouseleave', off)
      return () => {
        row.removeEventListener('mouseenter', on)
        row.removeEventListener('mouseleave', off)
      }
    })
    // 曲线/阈值线悬停（两处失效根因）：uPlot 在绘图区上盖了
    // .u-over 交互层（cursor 专用），canvas 的 mousemove 在绘图区内永远收不到
    // ——监听必须绑 u.over；坐标提示同样改为 DOM 元素（cursor 移动只刷
    // cursor 层不重绘主图，画在 draw 钩子里不实时）。
    const over = plot.over
    const onMove = (e: MouseEvent) => {
      const chartRect = host.current?.getBoundingClientRect()
      const r = over.getBoundingClientRect()
      const px = e.clientX - r.left                 // over 相对（=plot 区相对）
      const thrPx = plot.valToPos(thrRef.current, 'x')
      const onThr = Math.abs(px - thrPx) <= GRAB_PX
      thrHoverRef.current = onThr
      over.style.cursor = onThr ? 'ew-resize' : 'crosshair'
      // 光标坐标提示（DOM 元素，实时跟随；淡灰不精确口径）——
      // x 与 y 都体现（十字准星应有横竖双向读数；y 为数量取整）
      const tip = cursorValRef.current
      if (tip && chartRect) {
        tip.style.display = 'block'
        tip.style.left = `${Math.round(e.clientX - chartRect.left)}px`
        const xv = plot.posToVal(Math.max(0, Math.min(r.width, px)), 'x')
        const yv = plot.posToVal(Math.max(0, Math.min(r.height, e.clientY - r.top)), 'y')
        tip.textContent = `${xv.toFixed(decimals)} · ${String(Math.round(yv))}`
      }
      if (onThr) {
        setBold(-1)
        plot.redraw(true, false)
        return
      }
      if (px < 0 || px > plot.bbox.width) {
        setBold(-1)
        return
      }
      const idx = plot.posToIdx(px)   // plot 相对坐标（与 posToVal 同空间）
      const py = e.clientY - r.top
      let best = -1
      let bestD = 9
      for (let i = 1; i < plot.series.length; i++) {
        const vals = plot.series[i].values as number[] | undefined
        const v = vals?.[idx]
        if (v === undefined || v === null) continue
        const d = Math.abs(plot.valToPos(v, 'y') + plot.bbox.top - py)
        if (d < bestD) {
          bestD = d
          best = i
        }
      }
      setBold(best)
    }
    // 捕获阶段注册：先于 uPlot 内部 cursor 逻辑，光标样式不被覆盖
    over.addEventListener('mousemove', onMove, true)
    const onLeave = () => {
      thrHoverRef.current = false
      over.style.cursor = 'default'
      if (cursorValRef.current) cursorValRef.current.style.display = 'none'
      setBold(-1)
      plot.redraw(true, false)
    }
    over.addEventListener('mouseleave', onLeave)
    return () => {
      offs.forEach((fn) => fn())
      over.removeEventListener('mousemove', onMove, true)
      over.removeEventListener('mouseleave', onLeave)
      plot.destroy()
      chart.current = null
    }
    // 结构键变化才重建；series 的数值更新走下方 setData

  }, [shapeKey])

  useEffect(() => {
    chart.current?.setData(data)
     
  }, [data, shapeKey])

  useEffect(() => {
    thrRef.current = threshold
    chart.current?.redraw(true, false)
     
  }, [threshold, shapeKey])

  const valueAt = (clientX: number): number | null => {
    const u = chart.current
    if (!u) return null
    // .u-over 定位在绘图区之上（left=plotLftCss），以它为基准换算即为
    // plot 相对坐标——不要再减 bbox.left（双重扣轴宽＝"0.4 几"偏移）
    const rect = u.over.getBoundingClientRect()
    const px = clientX - rect.left
    if (px < -GRAB_PX || px > rect.width + GRAB_PX) return null
    return Number(Math.max(0, Math.min(scaleMax, u.posToVal(px, 'x'))).toFixed(decimals))
  }

  const lineClientX = (): number | null => {
    const u = chart.current
    return u ? u.over.getBoundingClientRect().left + u.valToPos(thrRef.current, 'x') : null
  }

  return (
    <div
      className="sweep-chart"
      data-testid="sweep-chart"
      data-threshold={threshold}
      onPointerDown={(e) => {
        // 按下只锁定拖拽态（不做值跳变）：首个 move 才按光标位置改值，
        // 避免 ±12px 抓取半径内的位置误差直接写进阈值
        const lx = lineClientX()
        if (lx === null || Math.abs(e.clientX - lx) > GRAB_PX) return
        dragging.current = true
        try {
          e.currentTarget.setPointerCapture(e.pointerId)
        } catch {
          // 合成事件/指针已失效时捕获失败——指针保持在元素上仍可拖动
        }
      }}
      onPointerMove={(e) => {
        if (!dragging.current) return
        const v = valueAt(e.clientX)
        if (v !== null) onThresholdChange(v)
      }}
      onPointerUp={(e) => {
        dragging.current = false
        if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId)
      }}
      onPointerCancel={() => {
        dragging.current = false
      }}
    >
      <div ref={host} className="sweep-canvas-host" />
      {/* 光标 x 读数提示（淡灰小字，不精确口径）：DOM 元素实时跟随，
          不走主图重绘（uPlot cursor 移动不触发 draw 钩子） */}
      <div ref={cursorValRef} className="sweep-cursor-val" />
    </div>
  )
}
