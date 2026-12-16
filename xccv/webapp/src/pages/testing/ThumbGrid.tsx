import { memo, useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { Dropdown } from 'antd'
import type { MenuProps } from 'antd'
import { SearchOutlined } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'
import { imageApi } from '../../bridge/api'
import { VERDICTS, type VerdictStatus } from '../../bridge/contracts'
import { MARK_STATUSES, verdictLabel } from './verdictLabels'
import { useReviewStore } from './useReviewStore'

const cache = new Map<string, string>()
// data URL 缓存上限（评审改进⑤）：160px JPEG 约 10-40KB/条，4000 条上限
// 在大数据集下可常驻 40-160MB，降到 800（≈10-30MB 封顶）
const MAX_CACHE = 800
const MAX_ACTIVE = 4
let active = 0
const waiting: (() => void)[] = []

/** 并发受限的加载队列（大图解码在桥的工作线程，页面侧限流防堆积） */
function schedule(task: () => Promise<void>): void {
  const run = async () => {
    active += 1
    try {
      await task()
    } finally {
      active -= 1
      waiting.shift()?.()
    }
  }
  if (active < MAX_ACTIVE) void run()
  else waiting.push(run)
}

/** LRU 触碰：命中即把键移到最新端，淘汰时逐最久未用（此前是纯 FIFO，
 * 视口内仍在用的最早加载项会先被逐出） */
function touchCache(key: string, url: string): void {
  cache.delete(key)
  cache.set(key, url)
  if (cache.size > MAX_CACHE) {
    const oldest = cache.keys().next().value
    if (oldest !== undefined) cache.delete(oldest)
  }
}

export function loadThumb(path: string, maxSide: number): Promise<string> {
  const key = `${maxSide}:${path}`
  const hit = cache.get(key)
  if (hit) {
    touchCache(key, hit)
    return Promise.resolve(hit)
  }
  return new Promise<string>((resolve, reject) => {
    schedule(async () => {
      try {
        const again = cache.get(key)
        if (again) {
          touchCache(key, again)
          resolve(again)
          return
        }
        const payload = await imageApi.load(path, maxSide, 80)
        touchCache(key, payload.data_url)
        resolve(payload.data_url)
      } catch (err) {
        reject(err)
      }
    })
  })
}

export interface ThumbItem {
  path: string
  file: string
  badges: string[]
  tips: string[]
}

const MARK_COLORS: Record<VerdictStatus, string> = {
  正常: '#2E9E5B', 漏检: '#B45309', 过检: '#D64545', 存疑: '#C29B40', 未判: '#888',
}

interface ThumbProps {
  item: ThumbItem
  color: string
  onOpen: (path: string) => void
  /** 复判状态（原始值而非对象：保证 memo 浅比较生效） */
  verdictStatus?: VerdictStatus
  onContextAction: (action: 'mark' | 'reflow' | 'reveal' | 'sysview' | 'open', path: string, status?: VerdictStatus) => void
}

/** 单张缩略图（memo）：复盘页数百张时，开/关弹窗等整页重渲染不得逐张 reconcile
 * （props 稳定后 memo 直接跳过重渲染）。 */
const Thumb = memo(function Thumb({ item, color, onOpen, verdictStatus, onContextAction }: ThumbProps) {
  const { t } = useTranslation('testing')
  const ref = useRef<HTMLDivElement>(null)
  // 进入视口才取缩略图（懒加载）；无 IntersectionObserver 的环境直接加载
  const [seen, setSeen] = useState(typeof IntersectionObserver === 'undefined')
  const [src, setSrc] = useState<string | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    const el = ref.current
    if (!el || typeof IntersectionObserver === 'undefined') return
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          io.disconnect()
          setSeen(true)
        }
      },
      { rootMargin: '240px' },
    )
    io.observe(el)
    return () => io.disconnect()
  }, [])

  useEffect(() => {
    if (!seen || src) return
    let cancelled = false
    loadThumb(item.path, 160)
      .then((url) => {
        if (!cancelled) setSrc(url)
      })
      .catch(() => {
        if (!cancelled) setFailed(true)
      })
    return () => {
      cancelled = true
    }
  }, [seen, item.path, src])

  const menu: MenuProps = {
    items: [
      ...MARK_STATUSES.map((s) => ({
        key: `mark:${s}`,
        label: t(`verdict.mark.${s}`),
        onClick: () => onContextAction('mark', item.path, s),
      })),
      { key: 'mark:clear', label: t('verdict.clear'), onClick: () => onContextAction('mark', item.path, VERDICTS.unjudged) },
      { type: 'divider' as const },
      { key: 'reflow', label: t('verdict.reflowOne'), onClick: () => onContextAction('reflow', item.path) },
      { type: 'divider' as const },
      { key: 'reveal', label: t('verdict.reveal'), onClick: () => onContextAction('reveal', item.path) },
      { key: 'sysview', label: t('resultView.openViewer'), onClick: () => onContextAction('sysview', item.path) },
      { key: 'open', label: t('resultView.titleShort'), onClick: () => onContextAction('open', item.path) },
    ],
  }

  return (
    <Dropdown menu={menu} trigger={['contextMenu']}>
      <div
        ref={ref}
        className="thumb thumb-box"
        style={{ borderTopColor: color, color }}
        title={item.tips.join('\n')}
        data-path={item.path}
        /* 单击即打开单图结果：触摸屏没有 hover/dblclick，
           双击与悬停按钮在触摸输入下均不可达，单击是唯一通用打开路径；
           右键菜单（contextMenu 事件）与左键单击互不冲突 */
        onClick={() => {
          console.warn('[ui-debug] thumb click →', item.file)
          onOpen(item.path)
        }}
        onDoubleClick={() => {
          console.warn('[ui-debug] thumb dblclick →', item.file)
          onOpen(item.path)
        }}
      >
        <span className="thumb-img">
          {src
            ? <img src={src} alt={item.file} draggable={false} />
            : <span className="thumb-placeholder">{failed ? '!' : ''}</span>}
        </span>
        <span className="thumb-text">
          {item.file}
          {item.badges.length > 0 && <span className="thumb-badges">{'\u00a0'}{item.badges.join(' ')}</span>}
        </span>
        {verdictStatus && (
          <span className="thumb-verdict" style={{ color: MARK_COLORS[verdictStatus] }}>
            {verdictLabel(verdictStatus, t)}
          </span>
        )}
        <button
          type="button"
          className="thumb-open"
          aria-label={t('resultView.titleShort')}
          title={t('resultView.titleShort')}
          onClick={(e) => {
            e.stopPropagation()
            console.warn('[ui-debug] thumb-open btn →', item.file)
            onOpen(item.path)
          }}
        >
          <SearchOutlined />
        </button>
      </div>
    </Dropdown>
  )
})

interface Props {
  title: string
  count: number
  items: ThumbItem[]
  color: string
  onOpen: (path: string) => void
  onContextAction: (action: 'mark' | 'reflow' | 'reveal' | 'sysview' | 'open', path: string, status?: VerdictStatus) => void
  testId: string
  /** 头部附加动作（整组回流；父层 useMemo 保持引用稳定以不破 memo） */
  extra?: ReactNode
}

/** 分组缩略网格（memo）：props 稳定（items 经父层 useMemo、回调 useCallback）
 * 时整组跳过重渲染；缩略图懒加载，双击/右上角按钮打开单图结果，右键复判/回流/定位 */
const ThumbGrid = memo(function ThumbGrid({ title, count, items, color, onOpen, onContextAction, testId, extra }: Props) {
  const verdicts = useReviewStore((s) => s.verdicts)
  const { t } = useTranslation('testing')
  const verdictOf = (path: string): VerdictStatus | undefined => verdicts?.by_path[path]?.status
  return (
    <section className="review-group" data-testid={testId} data-count={count}>
      <header className="review-group-head">
        <span className="review-group-dot" style={{ background: color }} />
        <span className="review-group-title">{title}</span>
        <span className="review-group-count" data-testid={`${testId}-count`}>{count}</span>
        {extra}
        <span className="review-group-hint">{t('review.ctxHint')}</span>
      </header>
      <div className="thumb-grid">
        {items.map((item) => (
          <Thumb key={item.path} item={item} color={color} onOpen={onOpen}
            verdictStatus={verdictOf(item.path)} onContextAction={onContextAction} />
        ))}
        {items.length === 0 && <span className="panel-hint">—</span>}
      </div>
    </section>
  )
})

export default ThumbGrid
