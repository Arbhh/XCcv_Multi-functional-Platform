/**
 * 左侧数据集文件树（可收缩）：按相对路径构建真实层级目录树（目录节点默认收起、
 * 三角逐级展开/折叠，对齐原版 QTreeWidget 语义）；叶子复选框=已标注状态（只读展示，
 * 保存/刷新后更新）；搜索 + 已标注/未标注筛选 + [OK] 徽标；点击行打开图片（守卫导航）。
 */
import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Button, Input } from 'antd'
import { setAnnotateLayout } from '../../../app/preferences'
import type { AnnotFileEntry } from '../../../bridge/contracts'
import { useAnnotateStore } from '../store'

interface TreeNode {
  kind: 'dir' | 'file'
  name: string
  path: string
  children?: TreeNode[]
  file?: AnnotFileEntry
}

function buildTree(files: AnnotFileEntry[]): TreeNode[] {
  const rootChildren: TreeNode[] = []
  const dirMap = new Map<string, TreeNode>()
  for (const f of files) {
    const parts = f.rel.split('/')
    let parentChildren = rootChildren
    let acc = ''
    for (let i = 0; i < parts.length - 1; i++) {
      acc = acc ? `${acc}/${parts[i]}` : parts[i]
      let node = dirMap.get(acc)
      if (!node) {
        node = { kind: 'dir', name: parts[i], path: acc, children: [] }
        dirMap.set(acc, node)
        parentChildren.push(node)
      }
      parentChildren = node.children!
    }
    parentChildren.push({ kind: 'file', name: f.name, path: f.path, file: f })
  }
  return rootChildren
}

export default function DatasetTree() {
  const { t } = useTranslation('annotate')
  const root = useAnnotateStore((s) => s.root)
  const files = useAnnotateStore((s) => s.files)
  const loading = useAnnotateStore((s) => s.loading)
  const error = useAnnotateStore((s) => s.error)
  const treeFilter = useAnnotateStore((s) => s.treeFilter)
  const treeSearch = useAnnotateStore((s) => s.treeSearch)
  const currentPath = useAnnotateStore((s) => s.currentPath)
  const setTreeFilter = useAnnotateStore((s) => s.setTreeFilter)
  const setTreeSearch = useAnnotateStore((s) => s.setTreeSearch)
  const loadList = useAnnotateStore((s) => s.loadList)
  const pickRoot = useAnnotateStore((s) => s.pickRoot)
  const requestOpen = useAnnotateStore((s) => s.requestOpen)
  const [expandedDirs, setExpandedDirs] = useState<Set<string>>(new Set())

  // 当前图变化（含 A/D 切图）时自动展开其祖先目录，保证当前行在树中可见
  useEffect(() => {
    if (!currentPath) return
    const file = files.find((f) => f.path === currentPath)
    if (!file) return
    const parts = file.rel.split('/')
    if (parts.length < 2) return
    const dirs: string[] = []
    let acc = ''
    for (let i = 0; i < parts.length - 1; i++) {
      acc = acc ? `${acc}/${parts[i]}` : parts[i]
      dirs.push(acc)
    }
    setExpandedDirs((prev) => {
      if (dirs.every((d) => prev.has(d))) return prev
      const next = new Set(prev)
      for (const d of dirs) next.add(d)
      return next
    })
  }, [currentPath, files])

  const labeledCount = useMemo(() => files.filter((f) => f.labeled).length, [files])

  const visibleFiles = useMemo(() => {
    const q = treeSearch.trim().toLowerCase()
    return files.filter((f) => {
      if (q && !f.name.toLowerCase().includes(q) && !f.rel.toLowerCase().includes(q)) return false
      if (treeFilter === 'labeled' && !f.labeled) return false
      if (treeFilter === 'unlabeled' && f.labeled) return false
      return true
    })
  }, [files, treeSearch, treeFilter])

  const tree = useMemo(() => buildTree(visibleFiles), [visibleFiles])

  // 右键菜单：一键展开/收起全部目录（当前树的全部目录节点）
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number } | null>(null)
  const allDirPaths = useMemo(() => {
    const out: string[] = []
    const walk = (nodes: TreeNode[]) => {
      for (const n of nodes) {
        if (n.kind === 'dir') {
          out.push(n.path)
          if (n.children) walk(n.children)
        }
      }
    }
    walk(tree)
    return out
  }, [tree])

  useEffect(() => {
    if (!ctxMenu) return undefined
    const close = () => setCtxMenu(null)
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close()
    }
    window.addEventListener('mousedown', close)
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('mousedown', close)
      window.removeEventListener('keydown', onKey)
    }
  }, [ctxMenu])

  const toggleDir = (path: string) => {
    setExpandedDirs((prev) => {
      const next = new Set(prev)
      if (next.has(path)) next.delete(path)
      else next.add(path)
      return next
    })
  }

  const renderNode = (node: TreeNode, depth: number): JSX.Element => {
    if (node.kind === 'dir') {
      const collapsed = !expandedDirs.has(node.path)
      return (
        <div key={node.path} className="annot-tree-branch">
          <div
            className="annot-tree-dir"
            style={{ paddingLeft: 6 + depth * 14 }}
            title={node.path}
            role="button"
            tabIndex={0}
            data-testid="annot-tree-dir"
            data-path={node.path}
            data-collapsed={collapsed ? '1' : '0'}
            onClick={() => toggleDir(node.path)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                toggleDir(node.path)
              }
            }}
          >
            <span className="annot-tree-caret" aria-hidden="true">{collapsed ? '▸' : '▾'}</span>
            <span className="annot-tree-dir-name">{node.name}</span>
          </div>
          {!collapsed && node.children?.map((c) => renderNode(c, depth + 1))}
        </div>
      )
    }
    const f = node.file!
    return (
      <div
        key={f.path}
        role="button"
        tabIndex={0}
        className={`annot-tree-row${f.path === currentPath ? ' active' : ''}`}
        style={{ paddingLeft: 8 + depth * 14 }}
        data-testid="annot-tree-file"
        data-path={f.path}
        data-labeled={f.labeled ? '1' : '0'}
        data-ok={f.ok ? '1' : '0'}
        title={f.rel}
        onClick={() => void requestOpen(f.path)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            void requestOpen(f.path)
          }
        }}
      >
        <span
          className={`annot-tree-cb${f.labeled ? ' on' : ''}`}
          role="checkbox"
          aria-checked={f.labeled}
          aria-label={f.labeled ? t('tree.labeled') : t('tree.unlabeled')}
        >
          {f.labeled ? '✓' : ''}
        </span>
        <span className="annot-tree-name">{f.name}</span>
        {f.ok && <span className="annot-tree-ok">{t('tree.okBadge')}</span>}
      </div>
    )
  }

  const hasAnyNode = tree.length > 0

  return (
    <aside
      className="annot-tree"
      data-testid="annot-tree"
      onContextMenu={(e) => {
        if (!root) return
        e.preventDefault()
        setCtxMenu({ x: e.clientX, y: e.clientY })
      }}
    >
      <div className="annot-tree-hd">
        <span className="annot-tree-title">{t('tree.title')}</span>
        <span className="annot-tree-count" data-testid="annot-tree-count">
          {t('tree.count', { labeled: labeledCount, total: files.length })}
        </span>
        <span className="annot-tree-hd-acts">
          <button
            type="button"
            className="annot-icon-btn"
            title={t('settings.open')}
            aria-label={t('settings.open')}
            data-testid="annot-settings-open"
            onClick={() => useAnnotateStore.getState().setSettingsOpen(true)}
          >
            ⚙
          </button>
          {root && (
            <button
              type="button"
              className="annot-icon-btn"
              title={t('tree.refresh')}
              aria-label={t('tree.refresh')}
              data-testid="annot-tree-refresh"
              onClick={() => void loadList(root)}
            >
              ⟳
            </button>
          )}
          <button
            type="button"
            className="annot-icon-btn"
            title={t('tree.collapse')}
            aria-label={t('tree.collapse')}
            data-testid="annot-tree-collapse"
            onClick={() => setAnnotateLayout({ treeCollapsed: true })}
          >
            ◀
          </button>
        </span>
      </div>
      {root && (
        <div className="annot-tree-controls">
          <Input
            size="small"
            allowClear
            placeholder={t('tree.searchPlaceholder')}
            value={treeSearch}
            onChange={(e) => setTreeSearch(e.target.value)}
            data-testid="annot-tree-search"
          />
          <div className="annot-tree-filters" role="group">
            {(['all', 'labeled', 'unlabeled'] as const).map((f) => (
              <button
                key={f}
                type="button"
                className={`annot-filter-btn${treeFilter === f ? ' annot-filter-btn-on' : ''}`}
                data-testid={`annot-filter-${f}`}
                onClick={() => setTreeFilter(f)}
              >
                {f === 'all' ? t('tree.filterAll') : f === 'labeled' ? t('tree.filterLabeled') : t('tree.filterUnlabeled')}
              </button>
            ))}
          </div>
        </div>
      )}
      {error && <div className="annot-error" role="alert" data-testid="annot-error">{error}</div>}
      <div className="annot-tree-bd" data-testid="annot-tree-body">
        {!root ? (
          <div className="annot-tree-empty">
            <div className="annot-tree-empty-text">{t('tree.emptyRoot')}</div>
            <Button type="primary" size="small" data-testid="annot-tree-pick" onClick={() => void pickRoot()}>
              {t('tree.pickDir')}
            </Button>
          </div>
        ) : !hasAnyNode ? (
          <div className="annot-tree-empty">
            <div className="annot-tree-empty-text">{loading ? '…' : t('tree.emptyList')}</div>
          </div>
        ) : (
          tree.map((node) => renderNode(node, 0))
        )}
      </div>
      {ctxMenu && (
        <div
          className="annot-tree-ctx"
          role="menu"
          data-testid="annot-tree-ctx"
          style={{ left: ctxMenu.x, top: ctxMenu.y }}
          onMouseDown={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            role="menuitem"
            className="annot-tree-ctx-item"
            data-testid="annot-tree-ctx-expand"
            disabled={!allDirPaths.length}
            onClick={() => {
              setExpandedDirs(new Set(allDirPaths))
              setCtxMenu(null)
            }}
          >
            {t('tree.ctxExpand')}
          </button>
          <button
            type="button"
            role="menuitem"
            className="annot-tree-ctx-item"
            data-testid="annot-tree-ctx-collapse"
            disabled={!allDirPaths.length}
            onClick={() => {
              setExpandedDirs(new Set())
              setCtxMenu(null)
            }}
          >
            {t('tree.ctxCollapse')}
          </button>
        </div>
      )}
    </aside>
  )
}
