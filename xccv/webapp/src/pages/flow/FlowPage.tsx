import { showBridgeError } from '../../bridge/errorHints'
import { useEffect, useMemo, useRef, useState } from 'react'
import { App as AntdApp, Alert, Button, Input, Progress, Select, Tag } from 'antd'
import { useTranslation } from 'react-i18next'
import { flowApi, systemApi } from '../../bridge/api'
import { p } from '../../lib/punct'
import { joinPath } from '../../lib/format'
import { useBridgeEvent } from '../../bridge/react'
import type { FlowFileInfo, FlowPreview } from '../../bridge/contracts'
import SegTabs from '../../app/SegTabs'
import { useShellBodyHeight } from '../workbench/shellHeight'
import './flow.css'
// 面板骨架（.panel/.btn-row）与 testing.css 的 QGroupBox 口径同源
import '../testing/testing.css'

const SEARCH_DEBOUNCE_MS = 300

/** 图片树节点：目录 = children（完整相对路径逐级保留，对齐 Qt _fill_tree 递归建树） */
type FlowTreeNode = {
  name: string
  path: string            // 目录 = 目录相对路径；图片 = 完整相对路径
  children?: FlowTreeNode[]
  image?: string          // 图片完整相对路径（目录节点无）
}

/** 相对路径列表 → 目录树：按 `/` 分段逐级建目录节点，图片挂叶子目录（根级直挂） */
function buildImageTree(rels: string[]): FlowTreeNode[] {
  const root: FlowTreeNode[] = []
  for (const rel of rels) {
    const parts = rel.split('/')
    let level = root
    let prefix = ''
    for (let i = 0; i < parts.length - 1; i++) {
      prefix = prefix ? `${prefix}/${parts[i]}` : parts[i]
      let dir = level.find((n) => !n.image && n.name === parts[i])
      if (!dir) {
        dir = { name: parts[i], path: prefix, children: [] }
        level.push(dir)
      }
      level = dir.children!
    }
    level.push({ name: parts[parts.length - 1], path: rel, image: rel })
  }
  return root
}

/**
 * 流程图页（Web 三栏，对齐 Qt flow_platform.FlowPage）：
 * 顶栏 = 数据路径 + 选择文件夹；左 = 搜索 + 图片树（完整目录层级递归建树，
 * 点选预览）；中 = 原图/可视化互斥预览 + 运行摘要；右 = 模型目录 +
 * 流程下拉 + 新建 + 六动作（运行/编辑/打包/解包 + 批量运行/停止）。
 * 运行/批量走 flow.* 桥命令（新链流程；旧链显式 unsupported）；
 * 未选图时直接用流程自带读图节点路径运行（对齐画布编辑器）；
 * 「编辑流程」经 flow.open_canvas 由宿主打开画布窗（浏览器态提示）。
 */
export default function FlowPage() {
  const { t } = useTranslation('flow')
  const { message } = AntdApp.useApp()
  // 壳内滚动容器无显式 height，页面根用 JS 量测父容器高（见 workbench/shellHeight.ts）
  const pageRef = useShellBodyHeight()
  const [dataRoot, setDataRoot] = useState('')
  const [search, setSearch] = useState('')
  const [images, setImages] = useState<string[]>([])
  const [truncated, setTruncated] = useState(false)
  const [selectedImage, setSelectedImage] = useState('')
  const [mode, setMode] = useState<'original' | 'visual'>('original')
  const [originalUrl, setOriginalUrl] = useState<string | null>(null)
  const [visual, setVisual] = useState<FlowPreview | null>(null)
  const [modelDir, setModelDir] = useState('')
  const [flows, setFlows] = useState<FlowFileInfo[]>([])
  const [flowPath, setFlowPath] = useState('')
  const [running, setRunning] = useState(false)
  const [summary, setSummary] = useState<string | null>(null)
  const [verdict, setVerdict] = useState<{ passed: boolean } | null>(null)
  const [problems, setProblems] = useState<string[] | null>(null)
  const [batch, setBatch] = useState({ running: false, done: 0, total: 0 })

  // 乱序响应守卫：快速切目录/搜索时迟到的旧列表不覆盖新状态（旧缺陷无守卫）
  const listSeq = useRef(0)
  const flowsSeq = useRef(0)

  const loadImageList = (root: string, query: string) => {
    if (!root) { setImages([]); return }
    const ticket = ++listSeq.current
    flowApi.listImages(root, query || undefined).then((r) => {
      if (ticket !== listSeq.current) return
      setImages(r.files)
      setTruncated(r.truncated)
    }).catch((e) => {
      if (ticket !== listSeq.current) return
      setImages([])
      showBridgeError(e)
    })
  }

  const refreshFlows = (dir: string) => {
    if (!dir) { setFlows([]); return }
    const ticket = ++flowsSeq.current
    flowApi.listFlows(dir).then((r) => {
      if (ticket !== flowsSeq.current) return
      setFlows(r.flows)
      setFlowPath((cur) => r.flows.some((f) => f.path === cur)
        ? cur : (r.flows[0]?.path ?? ''))
    }).catch((e) => {
      if (ticket !== flowsSeq.current) return
      showBridgeError(e)
    })
  }

  // 挂载：恢复批量在途状态（切页回来进度条不断档）
  useEffect(() => {
    flowApi.batchState().then((s) => {
      if (s.running) setBatch({ running: true, done: s.done, total: s.total })
    }).catch(() => undefined)

  }, [])

  // 搜索防抖（QFileSystemWatcher 300ms 防抖同口径）
  useEffect(() => {
    const timer = window.setTimeout(() => loadImageList(dataRoot, search), SEARCH_DEBOUNCE_MS)
    return () => window.clearTimeout(timer)

  }, [dataRoot, search])

  // 点选图片 → 原图预览（长边 1600）；快速切图时旧图迟到的预览不覆盖新图
  useEffect(() => {
    if (!selectedImage || !dataRoot) { setOriginalUrl(null); return }
    let alive = true
    flowApi.imageData(joinPath(dataRoot, selectedImage))
      .then((r) => {
        if (alive) setOriginalUrl(r.data_url)
      })
      .catch((e) => {
        if (!alive) return
        setOriginalUrl(null)
        showBridgeError(e)
      })
    return () => { alive = false }
  }, [selectedImage, dataRoot])

  // 批量事件（进度 / 完成 / 失败）
  useBridgeEvent('flow.batch_progress', (d) => {
    setBatch({ running: true, done: d.done, total: d.total })
  })
  useBridgeEvent('flow.batch_done', (d) => {
    setBatch({ running: false, done: 0, total: 0 })
    void message.success(t('batchDone', {
      stopped: d.summary.stopped ? t('batchStoppedLabel') : '',
      dir: d.out_dir,
    }))
  })
  useBridgeEvent('flow.batch_failed', (d) => {
    setBatch({ running: false, done: 0, total: 0 })
    void message.error(`${t('batchFailed')}${p('colon')}${d.message}`)
  })

  // 图片树：完整目录层级建树（搜索过滤后的 images 已是命中集，
  // 建树自然展示命中图片的完整路径链）
  const tree = useMemo(() => buildImageTree(images), [images])
  // 目录折叠状态：数据变化时默认展开第一层（对齐 Qt expandToDepth(0)）
  const [collapsed, setCollapsed] = useState<Set<string>>(() => new Set())
  useEffect(() => {
    setCollapsed(() => {
      const next = new Set<string>()
      for (const n of tree) if (!n.image) next.add(n.path)
      return next
    })
  }, [tree])

  const toggleDir = (path: string) => {
    setCollapsed((prev) => {
      const next = new Set(prev)
      if (next.has(path)) next.delete(path)
      else next.add(path)
      return next
    })
  }

  const needFlow = (): string => {
    if (!flowPath) { void message.info(t('needFlow')); return '' }
    return flowPath
  }

  // ---- 六动作 ----
  const pickDataDir = async () => {
    const r = await systemApi.pickDir(dataRoot || undefined)
    if (r?.path) {
      setDataRoot(r.path)
      setSelectedImage('')
      setMode('original')
      setSummary(null)
    }
  }
  const pickModelDir = async () => {
    const r = await systemApi.pickDir(modelDir || undefined)
    if (r?.path) {
      setModelDir(r.path)
      refreshFlows(r.path)
    }
  }
  const newFlow = async () => {
    if (!modelDir) { void message.info(t('pickRootFirst')); return }
    try {
      const r = await flowApi.newFlow(modelDir)
      refreshFlows(modelDir)
      setFlowPath(r.path)
      const name = r.path.split(/[\\/]/).pop() ?? r.path
      void message.success(t('newFlowDone', { name }))
    } catch (e) {
      showBridgeError(e)
    }
  }
  const runFlow = async () => {
    const fp = needFlow()
    if (!fp) return
    setRunning(true)
    setMode('visual')
    setSummary(null)
    try {
      // 已选图传图覆盖读图节点；未选图传空串（后端视为未提供，
      // 直接用流程自带 image_loader 的 path 运行，对齐画布编辑器）
      const img = selectedImage
        ? joinPath(dataRoot, selectedImage) : ''
      const r = await flowApi.run(fp, img)
      setVisual(r.preview)
      const failed = Object.keys(r.summary.errors ?? {}).length
      setSummary(t('runDone', { ok: r.summary.ok_count, total: r.summary.total })
        + (failed ? t('runFailedNodes', { n: failed }) : '')
        + (r.summary.logs ? `\n${r.summary.logs}` : ''))
      setVerdict(r.verdict ? { passed: r.verdict.passed } : null)
    } catch (e) {
      setMode('original')
      const err = e as { code?: string; message?: string }
      if (err?.code === 'unsupported') {
        void message.info(t('oldChainUnsupported'))
      } else {
        setSummary(`${t('runFailed')}${p('colon')}${err?.message ?? String(e)}`)
        void message.error(err?.message ?? String(e))
      }
    } finally {
      setRunning(false)
    }
  }
  const editFlow = async () => {
    const fp = needFlow()
    if (!fp) return
    try {
      const r = await flowApi.openCanvas(fp)
      if (r.opened) void message.success(t('canvasOpened'))
      else void message.info(r.error ? t('canvasFail', { err: r.error }) : t('browserNoHost'))
    } catch {
      void message.info(t('browserNoHost'))
    }
  }
  const packFlow = async () => {
    const fp = needFlow()
    if (!fp) return
    try {
      const r = await flowApi.pack(fp)
      if (r.ok) {
        setProblems(null)
        void message.success(t('packDone', { msg: r.message }))
        refreshFlows(modelDir)
      } else {
        setProblems(r.problems ?? [])
        void message.warning(t('packProblems'))
      }
    } catch (e) {
      void message.error(`${t('packFailed')}${p('colon')}${String((e as { message?: string })?.message ?? e)}`)
    }
  }
  const unpackFlow = async () => {
    // TODO：pick_file 的 flow 过滤器只认 *.json，.xvap 暂借 weights 过滤器
    const r = await systemApi.pickFile('weights')
    if (!r?.path) return
    try {
      const u = await flowApi.unpack(r.path)
      const parent = u.flow_path.replace(/[\\/][^\\/]+$/, '')
      setModelDir(parent)
      refreshFlows(parent)
      const name = u.flow_path.split(/[\\/]/).pop() ?? u.flow_path
      void message.success(t('unpackDone', { name }))
      if (u.notices?.length) {
        void message.warning(t('unpackNotices', { msg: u.notices.join(' ') }))
      }
    } catch (e) {
      showBridgeError(e)
    }
  }
  const startBatch = async () => {
    const fp = needFlow()
    if (!dataRoot) { void message.info(t('pickRootFirst')); return }
    if (batch.running) { void message.info(t('batchInProgress')); return }
    try {
      const r = await flowApi.batch(fp, dataRoot)
      setBatch({ running: true, done: 0, total: r.total })
    } catch (e) {
      const err = e as { code?: string; message?: string }
      if (err?.code === 'unsupported') void message.info(t('oldChainUnsupported'))
      else showBridgeError(err)
    }
  }
  const stopBatch = async () => {
    await flowApi.batchStop().catch(() => undefined)
  }

  const stageUrl = mode === 'visual' ? (visual?.data_url ?? null) : originalUrl
  const stageNote = mode === 'visual' ? (visual?.note ?? '') : selectedImage

  return (
    <div
      ref={pageRef}
      className="flow-platform"
      style={{ height: '100%', display: 'flex', flexDirection: 'column' }}
    >
      {/* 顶栏：数据路径 + 选择文件夹 */}
      <div className="flow-toolbar">
        <span className="panel-title">{t('dataRoot')}</span>
        <Input
          data-testid="flow-data-root"
          aria-label={t('dataRoot')}
          value={dataRoot}
          onChange={(e) => setDataRoot(e.target.value)}
          style={{ flex: 1, maxWidth: 480 }}
        />
        <Button data-testid="flow-pick-data" onClick={() => void pickDataDir()}>
          {t('pickDataDir')}
        </Button>
      </div>
      <div className="flow-page" data-testid="flow-page">
        {/* 左：搜索 + 图片树 */}
        <aside className="flow-left">
          <section className="panel panel-grow">
            <Input.Search
              data-testid="flow-search"
              aria-label={t('searchImages')}
              placeholder={t('searchImages')}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              allowClear
            />
            <div className="flow-tree" role="tree" aria-label={t('dataRoot')}>
              {tree.length === 0 && <div className="ft-empty">{t('noImages')}</div>}
              {tree.map((n) => (
                <FlowTreeBranch
                  key={n.image ? n.image : `dir:${n.path}`}
                  node={n}
                  depth={0}
                  collapsed={collapsed}
                  selectedImage={selectedImage}
                  onToggle={toggleDir}
                  onSelect={(rel) => { setSelectedImage(rel); setMode('original') }}
                />
              ))}
            </div>
            <span className="panel-hint">
              {images.length
                ? t('imageCount', { n: images.length }) + (truncated ? t('truncated') : '')
                : ''}
            </span>
          </section>
        </aside>

        {/* 中：原图/可视化互斥 + 预览 + 摘要 */}
        <section className="flow-center">
          <section className="panel panel-grow">
            <div className="flow-mode-row">
              <SegTabs
                ariaLabel={t('modeOriginal') + '/' + t('modeVisual')}
                value={mode}
                onChange={(v) => setMode(v as 'original' | 'visual')}
                options={[
                  { label: t('modeOriginal'), value: 'original' },
                  { label: t('modeVisual'), value: 'visual' },
                ]}
              />
            </div>
            <div className="flow-stage" data-testid="flow-stage">
              {stageUrl
                ? <img src={stageUrl} alt={stageNote || t('modeOriginal')} />
                : <span className="panel-hint">{t('previewEmpty')}</span>}
            </div>
          </section>
        </section>

        {/* 右：模型目录 + 流程下拉 + 六动作 + 批量 */}
        <aside className="flow-right">
          <section className="panel">
            <span className="panel-title">{t('modelDir')}</span>
            <div className="btn-row">
              <Input
                data-testid="flow-model-dir"
                aria-label={t('modelDir')}
                value={modelDir}
                onChange={(e) => setModelDir(e.target.value)}
                style={{ flex: 1, minWidth: 140 }}
              />
              <Button data-testid="flow-pick-model" onClick={() => void pickModelDir()}>
                {t('browse')}
              </Button>
            </div>
            <div className="btn-row">
              <Select
                data-testid="flow-select"
                aria-label={t('flowSelect')}
                value={flowPath || undefined}
                onChange={(v) => setFlowPath(String(v))}
                placeholder={t('flowEmpty')}
                style={{ flex: 1, minWidth: 140 }}
                options={flows.map((f) => ({ value: f.path, label: f.name }))}
              />
              <Button data-testid="flow-new" onClick={() => void newFlow()}>
                {t('newFlow')}
              </Button>
            </div>
          </section>
          <section className="panel">
            <div className="flow-actions">
              <Button
                type="primary"
                data-testid="flow-run"
                disabled={running}
                onClick={() => void runFlow()}
              >
                {running ? t('running') : t('runFlow')}
              </Button>
              <Button data-testid="flow-edit" onClick={() => void editFlow()}>
                {t('editFlow')}
              </Button>
              <Button data-testid="flow-pack" onClick={() => void packFlow()}>
                {t('pack')}
              </Button>
              <Button data-testid="flow-unpack" onClick={() => void unpackFlow()}>
                {t('unpack')}
              </Button>
            </div>
            <div className="flow-batch-row">
              <Button
                data-testid="flow-batch"
                disabled={batch.running}
                onClick={() => void startBatch()}
              >
                {t('batchRun')}
              </Button>
              <Button
                data-testid="flow-batch-stop"
                disabled={!batch.running}
                onClick={() => void stopBatch()}
              >
                {t('batchStop')}
              </Button>
            </div>
            {batch.running && (
              <Progress
                data-testid="flow-batch-progress"
                percent={batch.total ? Math.round((batch.done / batch.total) * 100) : 0}
                size="small"
                format={() => t('batchProgress', { done: batch.done, total: batch.total, name: '' }).replace(p('colon'), '')}
              />
            )}
          </section>
          {/* 检出结果归位：右下角空白区（原堆在中栏图片下方） */}
          {(summary || verdict) && (
            <section className="panel flow-result-panel" data-testid="flow-result-panel">
              <span className="panel-title">{t('resultTitle')}</span>
              {verdict && (
                <Tag
                  data-testid="flow-verdict"
                  color={verdict.passed ? 'green' : 'red'}
                  bordered={false}
                >
                  {verdict.passed ? t('verdictOk') : t('verdictNg')}
                </Tag>
              )}
              {summary && (
                <div className="flow-summary" data-testid="flow-summary">{summary}</div>
              )}
            </section>
          )}
          {problems && (
            <Alert
              data-testid="flow-pack-problems"
              type="warning"
              showIcon
              closable
              onClose={() => setProblems(null)}
              message={t('packProblems')}
              description={<div className="flow-problems">{problems.map((p) => `· ${p}`).join('\n')}</div>}
            />
          )}
        </aside>
      </div>
    </div>
  )
}

/** 图片树分支递归渲染：目录行可折叠（按层级缩进），图片行点选预览 */
function FlowTreeBranch({ node, depth, collapsed, selectedImage, onToggle, onSelect }: {
  node: FlowTreeNode
  depth: number
  collapsed: Set<string>
  selectedImage: string
  onToggle: (path: string) => void
  onSelect: (rel: string) => void
}) {
  if (node.image) {
    const rel = node.image
    return (
      <button
        type="button"
        role="treeitem"
        aria-selected={rel === selectedImage}
        aria-level={depth + 1}
        data-testid="flow-img-item"
        className={rel === selectedImage ? 'flow-img-row flow-img-row-on' : 'flow-img-row'}
        style={{ paddingLeft: 20 + depth * 14 }}
        onClick={() => onSelect(rel)}
      >
        <span>{node.name}</span>
      </button>
    )
  }
  const open = !collapsed.has(node.path)
  return (
    <div role="group" aria-label={node.name}>
      <button
        type="button"
        aria-expanded={open}
        className="flow-tree-dir"
        style={{ paddingLeft: 8 + depth * 14 }}
        onClick={() => onToggle(node.path)}
      >
        <span className="flow-tree-arrow">{open ? '▾' : '▸'}</span>
        <span>{node.name}</span>
      </button>
      {open && (node.children ?? []).map((c) => (
        <FlowTreeBranch
          key={c.image ? c.image : `dir:${c.path}`}
          node={c}
          depth={depth + 1}
          collapsed={collapsed}
          selectedImage={selectedImage}
          onToggle={onToggle}
          onSelect={onSelect}
        />
      ))}
    </div>
  )
}
