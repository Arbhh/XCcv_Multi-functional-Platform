import { CaretDownFilled, CaretRightFilled } from '@ant-design/icons'
import { useTranslation } from 'react-i18next'

export interface FileTreeNode {
  key: string
  title: string
  leaf: boolean
  children?: FileTreeNode[]
}

interface Row {
  node: FileTreeNode
  depth: number
}

/** 深度优先展平可见行（仅展开的目录下沉） */
function flatten(nodes: FileTreeNode[], expanded: Set<string>, depth: number, out: Row[]): void {
  for (const node of nodes) {
    out.push({ node, depth })
    if (!node.leaf && node.children && expanded.has(node.key)) {
      flatten(node.children, expanded, depth + 1, out)
    }
  }
}

/**
 * 自绘文件树（桌面端 QTreeWidget 同款：目录节点默认收起，用户逐级展开）。
 *
 * 不用 antd Tree——rc-tree 在壳内核 Chromium 83 下连静态渲染都不产出节点
 * （探针实证 treenodes=1 高度 0），自绘行在壳内外表现一致。
 */
export default function FileTree({ nodes, current, expanded, onToggle, onSelect }: {
  nodes: FileTreeNode[]
  current: string | null
  expanded: Set<string>
  onToggle: (key: string) => void
  onSelect: (key: string) => void
}) {
  const { t } = useTranslation('testing')
  const rows: Row[] = []
  flatten(nodes, expanded, 0, rows)
  return (
    <div role="tree" aria-label={t('fileTree.aria')}>
      {rows.map(({ node, depth }) => (
        <div
          key={node.key}
          role="treeitem"
          aria-expanded={node.leaf ? undefined : expanded.has(node.key)}
          aria-selected={node.key === current || undefined}
          className={node.key === current ? 'ft-row ft-row-on' : 'ft-row'}
          style={{ paddingLeft: 4 + depth * 16 }}
          data-key={node.key}
        >
          {node.leaf ? (
            <span className="ft-arrow ft-arrow-leaf" />
          ) : (
            <button
              type="button"
              className="ft-arrow"
              aria-label={expanded.has(node.key) ? t('fileTree.collapse') : t('fileTree.expand')}
              onClick={() => onToggle(node.key)}
            >
              {expanded.has(node.key) ? <CaretDownFilled /> : <CaretRightFilled />}
            </button>
          )}
          <button
            type="button"
            className="ft-name"
            onClick={() => node.leaf && onSelect(node.key)}
          >
            {node.title}
          </button>
        </div>
      ))}
      {rows.length === 0 && <div className="ft-empty">—</div>}
    </div>
  )
}
