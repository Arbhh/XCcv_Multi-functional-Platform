import { useEffect, useRef } from 'react'
import uPlot, { type Options } from 'uplot'
import 'uplot/dist/uPlot.min.css'

export interface CurveSeries {
  key: string
  label: string
  color: string
  values: number[]
}

interface Props {
  /** x 轴（轮次，1 起）；空数组渲染占位 */
  xs: number[]
  series: CurveSeries[]
  /** 图内标题（Qt pi.setTitle 同位：图区顶部居中） */
  title?: string
  /** x 轴名称（Qt setLabel bottom） */
  xLabel?: string
  /** y 轴锁定范围（评估指标 0-1；缺省损失口径 [0, max*1.08]） */
  yRange?: [number, number]
  /** x 轴固定范围（Qt setXRange(0.5, n+0.5) 同口径） */
  xRange?: [number, number]
  /** 悬停标签首行（Qt「第 N 轮」；缺省裸轮次号） */
  tipTitle?: (epoch: number) => string
  testId?: string
}

/** 图高：初始宽高比 2:1（用户口径：1:1 方形过高、3:1 过扁，2 合适）；
 * 超出视口可用高度时收钳（预留页头/图例等约 260px），单张图表
 * （含标题/轴/图例）仍保持初始在一个窗口内完整可见。 */
function chartHeight(width: number): number {
  const fit = Math.max(300, window.innerHeight - 260)
  return Math.round(Math.min(width / 2, fit))
}

const AXIS_FG = '#3a4656'

/** 训练曲线（uPlot，Qt _PagePlot/_PlotHover 交互 1:1）：
 * 图例固定图区左上（Qt place_legend）、悬停竖虚线 + 顶部跟随数值标签
 * （Qt _PlotHover：锚点取文字顶边、所在半区另一侧展开）、空心数据点、
 * 整数轮次轴、容器自适应宽高；禁用缩放（滚轮透传页面滚动）。 */
export default function TrainingChart({ xs, series, title, xLabel, yRange, xRange, tipTitle, testId }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const chart = useRef<uPlot | null>(null)
  const tip = useRef<HTMLDivElement>(null)
  const vline = useRef<HTMLElement | null>(null)
  const seriesKey = series.map((s) => `${s.key}:${s.color}`).join(',')

  useEffect(() => {
    const el = host.current
    if (!el) return
    const width = el.clientWidth || 600
    const opts: Options = {
      width,
      height: chartHeight(width),
      title,
      // 内建图例隐藏：自绘图例固定左上（Qt addLegend offset=None + place_legend）
      legend: { show: false },
      cursor: {
        x: true,
        y: false,          // 仅竖向准星线（Qt InfiniteLine angle=90）
        points: { show: false },
        drag: { setScale: false, uni: 1 },
      },
      scales: {
        // 范围随数据动态取（setData 后重算）：实况轮次增长时轴跟随，
        // 且切换 live/记录实例重建后闭包即新口径；显式 xRange/yRange 锁定
        x: {
          time: false,
          range: (_u: uPlot, _dMin: number, dMax: number): [number, number] =>
            xRange ?? [0.5, Math.max(2.5, dMax + 0.5)],
        },
        y: {
          range: (_u: uPlot, _dMin: number, dMax: number): [number, number] =>
            yRange ?? [0, Number.isFinite(dMax) ? dMax * 1.08 : 1],
        },
      },
      axes: [
        { stroke: AXIS_FG, grid: { stroke: '#dfe6ee', width: 1 }, ticks: { stroke: '#dfe6ee' },
          label: xLabel, labelSize: 12,
          values: (_u, ticks: number[]) => ticks.map((v) => (Number.isInteger(v) ? String(v) : '')) },
        { stroke: AXIS_FG, grid: { stroke: '#dfe6ee', width: 1 }, ticks: { stroke: '#dfe6ee' } },
      ],
      series: [
        {},
        ...series.map((s) => ({
          label: s.label,
          stroke: s.color,
          width: 3,   // Qt：曲线加粗，长时观看更醒目
          points: { show: true, size: 6, stroke: s.color, fill: '#ffffff' },   // 空心点
        })),
      ],
      hooks: {
        setCursor: [(u: uPlot) => {
          const el2 = tip.current
          const idx = u.cursor.idx
          const mouseLeft = u.cursor.left
          const active = idx != null && mouseLeft != null && mouseLeft >= 0
            && u.data[0] != null && idx < u.data[0].length
          if (!active) {
            if (el2) el2.style.display = 'none'
            return
          }
          // 数值/标签从 uPlot 实例当前数据取：挂载期闭包捕获的 series 数组在
          // setData 后不更新，训练中新增轮次的索引取不到值（悬停无值根因）
          const parts: string[] = []
          for (let si = 1; si < u.data.length; si++) {
            const v = (u.data[si] as (number | null)[] | undefined)?.[idx as number]
            const label = String(u.series[si]?.label ?? '')
            if (Number.isFinite(v as number)) parts.push(`${label} = ${(v as number).toFixed(3)}`)
          }
          if (el2) {
            if (!parts.length) {
              el2.style.display = 'none'
            } else {
              const epoch = Number(u.data[0][idx as number] ?? 0)
              const head = tipTitle
                ? tipTitle(epoch)
                : (Number.isInteger(epoch) ? String(epoch) : epoch.toFixed(2))
              el2.textContent = `${head}\n${parts.join('\n')}`
              // 吸附位 = 绘图区相对坐标 + bbox.left（y 轴宽；valToPos(false)
              // 是绘图区坐标，直接当容器 left 用会左偏一个轴宽）
              const snapped = plotXOf(u, idx as number)
              el2.style.display = 'block'
              el2.style.left = `${snapped}px`
              // 锚点在光标所在半区的另一侧（Qt _PlotHover anchor 口径）
              el2.style.transform = snapped > u.bbox.left + u.bbox.width / 2
                ? 'translateX(-100%)' : 'none'
            }
          }
          // 竖虚线吸附最近轮次（Qt _PlotHover 的 setPos(epoch)：uPlot 内建线
          // 跟原始鼠标位，须按最近索引回写 transform）。.u-cursor-x 的原点=
          // 绘图区（.u-over），直接用绘图区相对坐标——挂载期实测偏移在
          // 0 宽容器（页签未显示）下是坏值，一律不掺入
          if (vline.current) {
            const epochX = u.valToPos(Number(u.data[0][idx as number] ?? 0), 'x', false)
            vline.current.style.transform = `translateX(${Math.round(epochX || 0)}px)`
          }
        }],
      },
    }
    const up = new uPlot(opts, buildData(xs, series), el)
    chart.current = up
    vline.current = (el.querySelector('.u-cursor-x') as HTMLElement | null)
    const ro = new ResizeObserver(() => {
      // 观察外层内容宽度确定者（父容器）：容器宽度不被自身 canvas 反向
      // 撑开（反馈回路），缩小视口时图表同步缩小；画布宽度仍取容器实际宽
      const w = el.clientWidth || el.parentElement?.clientWidth || 0
      if (chart.current && w > 0) {
        chart.current.setSize({ width: w, height: chartHeight(w) })
      }
    })
    ro.observe(el.parentElement ?? el)
    return () => {
      ro.disconnect()
      up.destroy()
      chart.current = null
      vline.current = null
    }
    // 结构（系列/主题/轴范围/标题）变化才重建；数据更新走 setData。
    // tipTitle 不入依赖：每次渲染的内联闭包会让图表整建（文案随捕获的
    // 闭包冻结，与图内中文系列标签同一口径）
  }, [seriesKey, title, xLabel, yRange?.[0], yRange?.[1], xRange?.[0], xRange?.[1]])

  useEffect(() => {
    chart.current?.setData(buildData(xs, series))
  }, [xs, seriesKey, series.length])

  const legendEls = series.length > 0 && (
    <div className="chart-legend" data-testid={testId ? `${testId}-legend` : undefined}>
      {series.map((s) => (
        <span key={s.key}><i style={{ background: s.color }} />{s.label}</span>
      ))}
    </div>
  )

  return (
    <div className="train-chart" data-testid={testId ?? 'train-chart'}>
      <div ref={host} />
      {legendEls}
      <div className="chart-tip" ref={tip} style={{ display: 'none' }} />
    </div>
  )
}

function buildData(xs: number[], series: CurveSeries[]): uPlot.AlignedData {
  return [xs, ...series.map((s) => s.values)]
}

/** 轮次在图容器坐标系的 x（绘图区相对坐标 + bbox.left 轴宽偏移）。 */
function plotXOf(u: uPlot, idx: number): number {
  const epoch = Number(u.data[0]?.[idx] ?? 0)
  return (u.valToPos(epoch, 'x', false) || 0) + u.bbox.left
}
