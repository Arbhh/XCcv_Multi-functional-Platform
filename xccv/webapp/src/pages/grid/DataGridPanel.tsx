import { useEffect, useState } from 'react'
import { Checkbox, Select } from 'antd'
import { useTranslation } from 'react-i18next'
import { gridApi, imageApi, projectApi, systemApi } from '../../bridge/api'
import { useBridgeStatus } from '../../bridge/react'
import type { GridEntry, GridResult } from '../../bridge/contracts'
import './grid.css'

export interface DataGridPanelProps {
  /** 数据集根目录；缺省时从 URL ?dataset= 或项目详情解析 */
  datasetDir?: string
  /** 项目名；datasetDir 缺省时由 project.get 解析数据集目录 */
  project?: string
  /** 任务类型（classification/anomaly 启用目录标签口径） */
  task?: string
  title?: string
}

// 缩略图并发上限：旧实现每张缩略图各自直发图片加载，千图网格挂载瞬间
// 打满桥通道（桥侧逐请求排队，页面整体卡顿）；排队器限流加载。
const MAX_THUMB_CONCURRENCY = 6
const thumbQueue: Array<() => void> = []
let thumbActive = 0

function pumpThumbs(): void {
  while (thumbActive < MAX_THUMB_CONCURRENCY && thumbQueue.length) {
    const next = thumbQueue.shift()
    if (next) next()
  }
}

/** 入队一个缩略图加载任务；返回取消函数（未开始则跳过，已开始无效果）。 */
function enqueueThumb(task: () => Promise<unknown>): () => void {
  let cancelled = false
  const start = () => {
    if (cancelled) {
      pumpThumbs()
      return
    }
    thumbActive += 1
    void task().catch(() => undefined).finally(() => {
      thumbActive -= 1
      pumpThumbs()
    })
  }
  thumbQueue.push(start)
  pumpThumbs()
  return () => { cancelled = true }
}

function Thumb({ entry }: { entry: GridEntry }) {
  const [src, setSrc] = useState('')
  useEffect(() => {
    setSrc('')
    const cancel = enqueueThumb(() => imageApi.load(entry.path, 120).then((r) => {
      setSrc(r.data_url)
    }))
    return cancel
  }, [entry.path])

  const badge = entry.badge || (entry.is_ok ? '[OK]' : entry.n_ignore ? `⊘${entry.n_ignore}` : '')
  return (
    <div
      className={`grid-thumb grid-state-${entry.state}`}
      data-testid="grid-thumb"
      data-state={entry.state}
      title={entry.path}
      onDoubleClick={() => { void systemApi.openPath(entry.path) }}
    >
      <div className="grid-thumb-img">
        {src ? <img src={src} alt={entry.file} /> : <span className="grid-thumb-loading">…</span>}
      </div>
      <div className="grid-thumb-name">{entry.file}</div>
      {badge && <span className="grid-badge">{badge}</span>}
    </div>
  )
}

/** 数据网格（对齐 Qt data_grid：筛选栏 + 计数 + 状态着色缩略图 + 双击系统看图）。 */
export function DataGridPanel({ datasetDir, project, task, title }: DataGridPanelProps) {
  const { t } = useTranslation('grid')
  const bridge = useBridgeStatus()
  const query = new URLSearchParams(window.location.search)
  const [dir, setDir] = useState(datasetDir ?? query.get('dataset_dir') ?? query.get('dataset') ?? '')
  const [label, setLabel] = useState('')
  const [onlyOk, setOnlyOk] = useState(false)
  const [onlyUnlabeled, setOnlyUnlabeled] = useState(false)
  const [onlyIgnore, setOnlyIgnore] = useState(false)
  const [result, setResult] = useState<GridResult | null>(null)

  // 父组件切换数据集目录时同步内部目录状态
  useEffect(() => {
    if (datasetDir !== undefined) setDir(datasetDir)
  }, [datasetDir])

  useEffect(() => {
    if (!dir && project) {
      void projectApi.get(project).then((d) => setDir(d.project.dataset_dir)).catch(() => undefined)
    }
  }, [dir, project])

  useEffect(() => {
    if (!dir || bridge.state !== 'ready') return
    let alive = true
    void gridApi.entries(dir, { label, onlyOk, onlyUnlabeled, onlyIgnore, task }).then((r) => {
      if (alive) setResult(r)
    }).catch(() => undefined)
    return () => { alive = false }
  }, [dir, label, onlyOk, onlyUnlabeled, onlyIgnore, task, bridge.state])

  const entries = result?.entries ?? []
  const labels = result?.labels ?? []
  const shown = result?.visible ?? entries.length
  const total = result?.total ?? entries.length

  return (
    <section className="grid-panel" data-testid="data-grid">
      <header className="grid-toolbar" data-testid="grid-filter">
        {title && <h1 className="grid-title">{title}</h1>}
        <span className="grid-field-label">{t('filter.label')}</span>
        <Select
          value={label || undefined}
          onChange={setLabel}
          data-testid="grid-label"
          style={{ width: 160 }}
          options={[
            { value: '', label: t('filter.all') },
            ...labels.map((l) => ({ value: l, label: l })),
          ]}
        />
        <Checkbox checked={onlyOk} onChange={(e) => setOnlyOk(e.target.checked)} data-testid="grid-only-ok">
          {t('filter.onlyOk')}
        </Checkbox>
        <Checkbox checked={onlyUnlabeled} onChange={(e) => setOnlyUnlabeled(e.target.checked)} data-testid="grid-only-unlabeled">
          {t('filter.onlyUnlabeled')}
        </Checkbox>
        <Checkbox checked={onlyIgnore} onChange={(e) => setOnlyIgnore(e.target.checked)} data-testid="grid-only-ignore">
          {t('filter.includeIgnore')}
        </Checkbox>
        <span className="grid-counter" data-testid="grid-counter">
          {t('counter', { shown, total })}
        </span>
      </header>
      <p className="grid-hint">{t('openHint')}</p>
      {entries.length ? (
        <div className="grid-scroll">
          <div className="grid-items">
            {entries.map((entry) => <Thumb key={entry.path} entry={entry} />)}
          </div>
        </div>
      ) : (
        <p className="grid-empty" data-testid="grid-empty">{t('empty')}</p>
      )}
    </section>
  )
}
