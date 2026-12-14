import { useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import EChart, { ratioHeight } from './EChart'
import type { DatasetStats } from '../../bridge/contracts'

interface Props {
  stats: DatasetStats | null
  /** 任务类型（anomaly/classification 走目录式划分口径） */
  task?: string
  trainRatio: number
  valRatio: number
}

const AXIS = '#25406b'
const SPLIT_COLORS = ['#11809c', '#f58518', '#54a24b', '#b279a2']
/** 面积→直径换算系数：最大圆面积 30+260=290 对应直径 ≈34px */
const DOT_K = 34 / Math.sqrt(290)

function bucketDims(stats: DatasetStats): [number, number, number][] {
  // 桶粒度自适应（Qt charts.py：bucket = max(16, int(max_dim/40))，
  // max_dim = max(最大宽, 最大高)；坐标按桶 round 取整）：
  // 返回 [w, h, 数量]
  const maxDim = Math.max(...stats.widths, ...stats.heights)
  const bucket = Math.max(16, Math.floor(maxDim / 40))
  const map = new Map<string, number>()
  for (let i = 0; i < stats.widths.length; i++) {
    const w = Math.max(bucket, Math.round((stats.widths[i] ?? 0) / bucket) * bucket)
    const h = Math.max(bucket, Math.round((stats.heights[i] ?? 0) / bucket) * bucket)
    const k = `${w}x${h}`
    map.set(k, (map.get(k) ?? 0) + 1)
  }
  return [...map.entries()].map(([k, n]) => {
    const [w, h] = k.split('x').map(Number)
    return [w, h, n]
  })
}

/** 数据集可视化三图（对齐 Qt 信息页 g2：类别分布/尺寸分布/训练验证划分，
 * ECharts 承载——静态统计图按选型用 ECharts，训练曲线保持 uPlot）。 */
export default function DatasetCharts({ stats, task, trainRatio, valRatio }: Props) {
  const { t } = useTranslation('training')

  const classOption = useMemo(() => {
    if (!stats) return null
    const entries = Object.entries(stats.class_counts)
      .sort((a, b) => b[1] - a[1])
    return {
      title: { text: t('stats.classDist'), left: 'center', textStyle: { fontSize: 13, color: AXIS } },
      grid: { left: 90, right: 24, top: 34, bottom: 24, containLabel: false },
      xAxis: { type: 'value', name: t('stats.count'), axisLabel: { color: AXIS, fontSize: 11 } },
      yAxis: { type: 'category', data: entries.map(([k]) => k), axisLabel: { color: AXIS, fontSize: 11 } },
      tooltip: {},
      series: [{ type: 'bar', data: entries.map(([, v]) => v), itemStyle: { color: '#11809c' }, barMaxWidth: 18 }],
    }
  }, [stats, t])

  const dimOption = useMemo(() => {
    if (!stats || stats.widths.length === 0) return null
    const pts = bucketDims(stats)
    const maxN = Math.max(...pts.map((p) => p[2]))
    // 轴上限 = 桶化最大宽/高 ×1.08（Qt charts.py lim_x/lim_y 同口径，
    // 最大图位于右上角）；对角虚线从原点连到轴上限角
    const wLim = Math.max(...pts.map((p) => p[0])) * 1.08
    const hLim = Math.max(...pts.map((p) => p[1])) * 1.08
    return {
      title: { text: t('stats.dimDist'), left: 'center', textStyle: { fontSize: 13, color: AXIS } },
      // 双轴名走 middle（y 旋转、x 横排于轴下）——'end' 定位轴名伸出 grid 缘，
      // 英文长名还会与顶部标题挤撞（同族问题）
      grid: { left: 60, right: 26, top: 34, bottom: 52 },
      xAxis: { type: 'value', name: t('stats.w'), max: wLim, nameLocation: 'middle', nameGap: 28,
        nameTextStyle: { color: AXIS, fontSize: 11 }, axisLabel: { color: AXIS, fontSize: 11 } },
      yAxis: { type: 'value', name: t('stats.h'), max: hLim, nameLocation: 'middle', nameGap: 40,
        nameTextStyle: { color: AXIS, fontSize: 11 }, axisLabel: { color: AXIS, fontSize: 11 } },
      tooltip: { formatter: (p: { data: number[] }) => `${p.data[0]}×${p.data[1]} — ${p.data[2]}` },
      series: [{
        type: 'scatter', data: pts,
        // 圆面积线性映射（Qt charts.py：s = 30 + 260*(cs/cs.max())，matplotlib
        // s 为点面积²）；ECharts symbolSize 为直径 → 面积等比换算
        // d = k·√s，k 取最大圆（s=290）直径 ≈34
        symbolSize: (v: number[]) => DOT_K * Math.sqrt(30 + 260 * (v[2] / maxN)),
        itemStyle: { color: '#4c8bf5', opacity: 0.75 },
        // 对角参考线（Qt charts.py：plot([0,lim],[0,lim], '--')）
        markLine: {
          silent: true,
          symbol: 'none',
          label: { show: false },
          lineStyle: { type: 'dashed', color: '#94a3b8', opacity: 0.6, width: 1 },
          data: [[{ coord: [0, 0] }, { coord: [wLim, hLim] }]],
        },
      }],
    }
  }, [stats, t])

  const splitOption = useMemo(() => {
    // 划分推算与 Qt split_counts 同口径：已标按 train/val 比例、OK 单独计。
    // 异常检测目录式数据（OK 训练/标定 + NG 验证，无标注语义）此前 NG 图
    // 整体缺席环图——按 OK 训练/OK 验证/NG 验证三段独立口径呈现。
    if (!stats) return null
    const tr = Math.min(trainRatio, 1 - valRatio)
    let seg: { name: string; value: number; isVal: boolean }[]
    if (task === 'anomaly') {
      const ok = stats.n_ok
      const ng = Math.max(0, stats.n_images - ok)
      seg = [
        { name: t('stats.okTrain'), value: Math.round(ok * tr), isVal: false },
        { name: t('stats.okVal'), value: Math.round(ok * valRatio), isVal: true },
        { name: t('stats.ngVal'), value: ng, isVal: true },
      ]
    } else {
      const labeled = stats.n_labeled
      const ok = stats.n_ok
      seg = [
        { name: t('stats.labeledTrain'), value: Math.round(labeled * tr), isVal: false },
        { name: t('stats.labeledVal'), value: Math.round(labeled * valRatio), isVal: true },
        { name: t('stats.okTrain'), value: Math.round(ok * tr), isVal: false },
        { name: t('stats.okVal'), value: Math.round(ok * valRatio), isVal: true },
      ]
    }
    seg = seg.filter((s) => s.value > 0)
    const total = seg.reduce((a, s) => a + s.value, 0)
    const trainPct = total > 0
      ? Math.round((seg.filter((s) => !s.isVal)
        .reduce((a, s) => a + s.value, 0) / total) * 100) : 0
    return {
      title: { text: t('stats.split'), left: 'center', top: 6, textStyle: { fontSize: 13, color: AXIS } },
      tooltip: {},
      legend: { bottom: 0, textStyle: { fontSize: 11, color: AXIS } },
      // graphic 是顶层配置项（误入 series 层会被静默忽略——百分比曾因此遗失）
      // 环心只放训练占比百分比大字（两行「训练 81%/验证 19%」下缘
      // 被环带裁切——与「目标覆盖」环同构；验证占比由图例
      // 与目标覆盖环口径一致承载，标题「训练/验证划分」已点明语义）
      graphic: seg.length ? [{
        type: 'text', left: 'center', top: '46%',
        style: { text: `${trainPct}%`, fill: AXIS, fontSize: 18,
                fontWeight: 'bold', textAlign: 'center' },
      }] : [],
      series: [{
        type: 'pie', radius: ['38%', '56%'], center: ['50%', '46%'],
        label: { show: false },
        data: seg,
        color: SPLIT_COLORS,
      }],
    }
  }, [stats, task, trainRatio, valRatio, t])

  // 标注质量：顶点数直方图（矩形=2 点单列）+ 小目标占比/平均顶点摘要
  const qualityOption = useMemo(() => {
    if (!stats || !stats.vertex_hist) return null
    const entries = Object.entries(stats.vertex_hist).filter(([, v]) => v > 0)
    if (!entries.length) return null
    return {
      title: { text: t('stats.quality'), left: 'center', textStyle: { fontSize: 13, color: AXIS } },
      // 轴名走 middle 定位（nameLocation 'end' 会把「顶点数」伸出 grid 右缘，
      // containLabel 不含轴名 → 窄画布上被容器截成单字；bottom 需容纳
      // 轴刻度标签 + 轴名两行）
      grid: { left: 48, right: 24, top: 34, bottom: 52, containLabel: false },
      xAxis: { type: 'category', data: entries.map(([k]) => k),
        name: t('stats.vertsAxis'), nameLocation: 'middle', nameGap: 28,
        nameTextStyle: { color: AXIS, fontSize: 11 },
        axisLabel: { color: AXIS, fontSize: 11 } },
      yAxis: { type: 'value', name: t('stats.count'), axisLabel: { color: AXIS, fontSize: 11 } },
      tooltip: {},
      series: [{ type: 'bar', data: entries.map(([, v]) => v), itemStyle: { color: '#11809c' }, barMaxWidth: 18 }],
    }
  }, [stats, t])

  const qualityNote = useMemo(() => {
    if (!stats || !stats.vertex_hist || !stats.n_shapes) return null
    const small = stats.n_small_shapes ?? 0
    const pct = Math.round((small / stats.n_shapes) * 100)
    return t('stats.qualityNote', { small, total: stats.n_shapes, pct, avg: stats.vertex_avg ?? 0 })
  }, [stats, t])

  if (!stats) return null
  return (
    <div className="dataset-charts">
      {classOption && <EChart option={classOption} height={ratioHeight} testId="stats-class" />}
      {dimOption && <EChart option={dimOption} height={ratioHeight} testId="stats-dim" />}
      {splitOption && <EChart option={splitOption} height={ratioHeight} testId="stats-split" />}
      {qualityOption && (
        <div className="dataset-chart-quality">
          <EChart option={qualityOption} height={ratioHeight} testId="stats-quality" />
        </div>
      )}
      {qualityNote && (
        <div className="dataset-quality-note" data-testid="stats-quality-note">
          <div className="dataset-quality-note-title">{t('stats.qualitySummary')}</div>
          <div>{qualityNote}</div>
        </div>
      )}
    </div>
  )
}
