import { showBridgeError } from '../../bridge/errorHints'
import { useEffect, useMemo, useState } from 'react'
import { App as AntdApp, Button, Tag, Tooltip } from 'antd'
import { useTranslation } from 'react-i18next'
import { systemApi } from '../../bridge/api'
import type { ImageFile } from '../../bridge/contracts'
import FileTree, { type FileTreeNode } from './FileTree'
import { useTestingStore } from './useTestingStore'
import BatchDialog from './BatchDialog'

interface DirNode {
  key: string
  title: string
  children: Map<string, DirNode | (ImageFile & { dirKeys: string[] })>
}

interface TreeShape {
  nodes: FileTreeNode[]
  dirKeys: string[]
  /** 文件路径 → 其祖先目录键（导航时定位用） */
  parents: Map<string, string[]>
}

function buildTree(files: ImageFile[]): TreeShape {
  const root: DirNode = { key: 'dir:', title: '', children: new Map() }
  const parents = new Map<string, string[]>()
  const dirKeys: string[] = []
  for (const f of files) {
    const parts = f.rel_dir ? f.rel_dir.replace(/\\/g, '/').split('/').filter(Boolean) : []
    let dir = root
    const chain: string[] = []
    for (const part of parts) {
      let next = dir.children.get(part)
      if (!next || !('children' in next)) {
        const key = `${dir.key}${part}/`
        next = { key, title: part, children: new Map() }
        dir.children.set(part, next)
        dirKeys.push(key)
      }
      chain.push(next.key)
      dir = next
    }
    const leaf = { ...f, dirKeys: chain }
    dir.children.set(f.name, leaf)
    parents.set(f.path, chain)
  }
  const toNodes = (dir: DirNode): FileTreeNode[] => {
    const dirs: FileTreeNode[] = []
    const leaves: FileTreeNode[] = []
    for (const node of dir.children.values()) {
      if ('children' in node) {
        dirs.push({ key: node.key, title: node.title, leaf: false, children: toNodes(node) })
      } else {
        leaves.push({ key: node.path, title: node.name, leaf: true })
      }
    }
    // 根目录文件在前，子文件夹在后（与桌面端列表顺序一致）
    return [...leaves, ...dirs]
  }
  return { nodes: toNodes(root), dirKeys, parents }
}

/** 左列下：图片来源（单图 / 文件夹树 / 批量运行） */
export default function InputPanel() {
  const { t } = useTranslation('testing')
  const { message } = AntdApp.useApp()
  const files = useTestingStore((s) => s.files)
  const root = useTestingStore((s) => s.root)
  const current = useTestingStore((s) => s.current)
  const model = useTestingStore((s) => s.model)
  const [batchOpen, setBatchOpen] = useState(false)
  // 目录默认收起；换文件夹清空；当前图变化（含 A/D 切图）时自动展开其祖先目录
  const [toggled, setToggled] = useState<Record<string, boolean>>({})

  const shape = useMemo(() => buildTree(files), [files])
  const expanded = useMemo(
    () => shape.dirKeys.filter((k) => toggled[k] === true),
    [shape.dirKeys, toggled],
  )

  useEffect(() => {
    if (!current) return
    const chain = shape.parents.get(current)
    if (!chain || !chain.length) return
    setToggled((prev) => {
      if (chain.every((k) => prev[k] === true)) return prev
      const next = { ...prev }
      for (const k of chain) next[k] = true
      return next
    })
  }, [current, shape])

  const openFolder = async (path: string) => {
    try {
      setToggled({}) // 换文件夹：树回到根层逐级展开
      const n = await useTestingStore.getState().openFolder(path)
      if (!n) void message.info(t('input.noImages'))
    } catch (err) {
      showBridgeError(err)
    }
  }

  const pickFolder = async () => {
    try {
      const r = await systemApi.pickDir(root || undefined)
      if (r.path) await openFolder(r.path)
    } catch (err) {
      showBridgeError(err)
    }
  }

  const pickImage = async () => {
    try {
      const r = await systemApi.pickFile('image')
      if (r.path) useTestingStore.getState().openImages([r.path])
    } catch (err) {
      showBridgeError(err)
    }
  }

  const currentIndex = current ? files.findIndex((f) => f.path === current) : -1

  return (
    <div className="panel panel-grow">
      <div className="panel-title">{t('input.title')}</div>
      <div className="btn-row">
        <Button onClick={() => void pickImage()}>{t('input.openImage')}</Button>
        <Button onClick={() => void pickFolder()}>{t('input.openFolder')}</Button>
      </div>
      <Tooltip title={t('input.batchTip')}>
        <Button className="full" disabled={!model} onClick={() => setBatchOpen(true)}>
          {t('input.batch')}
        </Button>
      </Tooltip>
      {/* 自绘文件树：rc-tree 在壳内核 Chromium 83 下不产出节点（探针实证），
          目录默认收起，当前图变化时自动展开其祖先目录 */}
      <div className="image-tree" data-testid="image-tree">
        <FileTree
          nodes={shape.nodes}
          current={current}
          expanded={new Set(expanded)}
          onToggle={(key) => setToggled({ ...toggled, [key]: !toggled[key] })}
          onSelect={(key) => useTestingStore.getState().setCurrent(key)}
        />
      </div>
      <div className="panel-hint image-tree-foot">
        <span>{t('input.navHint')}</span>
        {files.length > 0 && (
          <Tag className="image-tree-count" data-testid="image-counter">
            {currentIndex >= 0 ? `${currentIndex + 1} / ` : ''}{t('input.count', { n: files.length })}
          </Tag>
        )}
      </div>
      <BatchDialog open={batchOpen} onClose={() => setBatchOpen(false)} defaultFolder={root} />
    </div>
  )
}
