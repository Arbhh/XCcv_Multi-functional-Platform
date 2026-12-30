import { showBridgeError } from '../../bridge/errorHints'
import { useRef, useState } from 'react'
import type { CSSProperties } from 'react'
import { App as AntdApp, Button, Checkbox, Input, InputNumber, Modal, Radio } from 'antd'
import { useTranslation } from 'react-i18next'
import { systemApi, toolsApi } from '../../bridge/api'
import type { DataOpResult } from '../../bridge/contracts'

type ToolKey = 'label_replace' | 'label_delete' | 'dataset_move' | 'tiling_export' | 'video_frames'
type FieldKind = 'dir' | 'file' | 'text' | 'number' | 'checkbox' | 'mode'

interface FieldDef {
  key: string
  label: string
  kind: FieldKind
  value: string | number | boolean
  min?: number
  max?: number
  step?: number
}

const TOOLS: ToolKey[] = ['label_replace', 'label_delete', 'dataset_move', 'tiling_export', 'video_frames']
const COLOR: Record<ToolKey, string> = {
  label_replace: '#0ea5e9',
  label_delete: '#ef4444',
  dataset_move: '#f59e0b',
  tiling_export: '#8b5cf6',
  video_frames: '#22c55e',
}

const FIELDS: Record<ToolKey, FieldDef[]> = {
  label_replace: [
    { key: 'src', label: 'fields.srcDir', kind: 'dir', value: '' },
    { key: 'old', label: 'fields.oldLabel', kind: 'text', value: '' },
    { key: 'new', label: 'fields.newLabel', kind: 'text', value: '' },
    { key: 'regex', label: 'fields.regex', kind: 'checkbox', value: false },
  ],
  label_delete: [
    { key: 'src', label: 'fields.sourceDir', kind: 'dir', value: '' },
    { key: 'labels', label: 'fields.labels', kind: 'text', value: '' },
    { key: 'mode', label: 'fields.mode', kind: 'mode', value: 'shapes' },
    { key: 'backup', label: 'fields.backup', kind: 'checkbox', value: true },
    { key: 'backup_dir', label: 'fields.backupDir', kind: 'dir', value: '' },
  ],
  dataset_move: [
    { key: 'src', label: 'fields.sourceDir', kind: 'dir', value: '' },
    { key: 'dst', label: 'fields.dstDir', kind: 'dir', value: '' },
    { key: 'labels', label: 'fields.labels', kind: 'text', value: '' },
    { key: 'keyword', label: 'fields.keyword', kind: 'text', value: '' },
    { key: 'include_unlabeled', label: 'fields.includeUnlabeled', kind: 'checkbox', value: true },
  ],
  tiling_export: [
    { key: 'src', label: 'fields.sourceDir', kind: 'dir', value: '' },
    { key: 'dst', label: 'fields.dstDir', kind: 'dir', value: '' },
    { key: 'tile', label: 'fields.tile', kind: 'number', value: 640, min: 128, max: 4096 },
    { key: 'overlap', label: 'fields.overlap', kind: 'number', value: 0.2, min: 0, max: 0.9, step: 0.05 },
    { key: 'bg_tile_keep', label: 'fields.bgKeep', kind: 'number', value: 0.15, min: 0, max: 1, step: 0.05 },
    { key: 'min_visibility', label: 'fields.minVisibility', kind: 'number', value: 0.3, min: 0, max: 1, step: 0.05 },
    { key: 'export_full', label: 'fields.exportFull', kind: 'checkbox', value: false },
  ],
  video_frames: [
    { key: 'video', label: 'fields.videoFile', kind: 'file', value: '' },
    { key: 'dst', label: 'fields.dstDir', kind: 'dir', value: '' },
    { key: 'interval', label: 'fields.interval', kind: 'number', value: 30, min: 1, max: 10000 },
    { key: 'fps', label: 'fields.fps', kind: 'number', value: 0, min: 0, max: 240, step: 0.5 },
    { key: 'max_duration_s', label: 'fields.maxDuration', kind: 'number', value: 0, min: 0, max: 100000 },
    { key: 'max_frames', label: 'fields.maxFrames', kind: 'number', value: 0, min: 0, max: 1000000 },
    { key: 'dedup', label: 'fields.dedup', kind: 'checkbox', value: false },
  ],
}

function defaultsOf(tool: ToolKey): Record<string, unknown> {
  return Object.fromEntries(FIELDS[tool].map((f) => [f.key, f.value]))
}

/** 单个工具窗：参数/预览/确认/执行状态完全独立，可与其他工具并行运行。 */
function ToolForm({ tool }: { tool: ToolKey }) {
  const { t } = useTranslation('modeltools')
  const { message } = AntdApp.useApp()
  const [args, setArgs] = useState<Record<string, unknown>>(() => defaultsOf(tool))
  const [rows, setRows] = useState<Record<string, unknown>[]>([])
  const [previewedArgs, setPreviewedArgs] = useState<Record<string, unknown> | null>(null)
  const [hint, setHint] = useState('')
  const [busy, setBusy] = useState(false)
  const [confirmOpen, setConfirmOpen] = useState(false)
  const previewSeq = useRef(0)

  const setArg = (key: string, value: unknown) => {
    previewSeq.current += 1   // 在途预览作废：响应回来不得回填过期参数
    setArgs((prev) => ({ ...prev, [key]: value }))
    // 参数变化使预览失效：确认弹窗必须基于当前参数的新预览（旧缺陷：
    // 确认弹窗显示过期预览的条数，执行却按改动后的参数跑）
    setPreviewedArgs(null)
    setRows([])
  }

  const browse = async (field: FieldDef) => {
    try {
      const r = field.kind === 'dir'
        ? await systemApi.pickDir(String(args[field.key] ?? ''))
        : await systemApi.pickFile('image', String(args[field.key] ?? ''))
      if (r.path) setArg(field.key, r.path)
    } catch (e) {
      showBridgeError(e)
    }
  }

  const preview = async () => {
    setBusy(true)
    const seq = ++previewSeq.current
    const snap = { ...args }
    try {
      const action = tool === 'video_frames' ? 'estimate' : 'preview'
      const r: DataOpResult = await toolsApi.dataop(tool, action, snap)
      if (seq !== previewSeq.current) return   // 参数已变/已有新预览：丢弃过期响应
      setRows(r.rows ?? [])
      setPreviewedArgs(snap)   // 冻结本次预览所依据的参数
      const n = r.count ?? r.rows?.length ?? 0
      setHint(r.ok ? t('toolbox.previewCount', { n }) : r.message)
      void message[r.ok ? 'success' : 'error'](r.message)
    } catch (e) {
      if (seq === previewSeq.current) showBridgeError(e)
    } finally {
      setBusy(false)
    }
  }

  const execute = async () => {
    setBusy(true)
    try {
      // 执行参数 = 预览时冻结的参数（确认内容与实际执行严格一致）
      const runArgs = previewedArgs ?? args
      const r: DataOpResult = await toolsApi.dataop(tool, 'execute', { ...runArgs, confirm: true })
      const n = r.count ?? (typeof r.result?.count === 'number' ? r.result.count : 0)
      setHint(r.ok ? t('toolbox.resultCount', { n }) : r.message)
      setRows([])
      setPreviewedArgs(null)
      void message[r.ok ? 'success' : 'error'](r.message)
      if (r.ok) setConfirmOpen(false)
    } catch (e) {
      showBridgeError(e)
    } finally {
      setBusy(false)
    }
  }

  const renderField = (field: FieldDef) => {
    const value = args[field.key]
    const label = t(`toolbox.${field.label}`)
    if (field.kind === 'checkbox') {
      return (
        <div className="tools-form-row" key={field.key}>
          <Checkbox disabled={busy} checked={Boolean(value)} onChange={(e) => setArg(field.key, e.target.checked)}>{label}</Checkbox>
        </div>
      )
    }
    if (field.kind === 'mode') {
      return (
        <div className="tools-form-row" key={field.key}>
          <span className="tools-form-label">{label}</span>
          <Radio.Group disabled={busy} value={String(value ?? 'shapes')} onChange={(e) => setArg(field.key, e.target.value)}>
            <Radio value="shapes">{t('toolbox.fields.modeShapes')}</Radio>
            <Radio value="images">{t('toolbox.fields.modeImages')}</Radio>
          </Radio.Group>
        </div>
      )
    }
    return (
      <div className="tools-form-row" key={field.key}>
        <span className="tools-form-label">{label}</span>
        {field.kind === 'number' ? (
          <InputNumber
            min={field.min}
            max={field.max}
            step={field.step}
            disabled={busy}
            value={Number(value ?? 0)}
            onChange={(v) => setArg(field.key, Number(v ?? 0))}
            data-testid={`tool-field-${field.key}`}
          />
        ) : (
          <Input
            value={String(value ?? '')}
            disabled={busy}
            onChange={(e) => setArg(field.key, e.target.value)}
            data-testid={`tool-field-${field.key}`}
          />
        )}
        {(field.kind === 'dir' || field.kind === 'file') && (
          <Button disabled={busy} onClick={() => void browse(field)}>
            {field.kind === 'dir' ? t('common.browseDir') : t('common.browseFile')}
          </Button>
        )}
      </div>
    )
  }

  return (
    <div className="tools-modal-body">
      <p className="tools-hint">{t('toolbox.previewHint')}</p>
      {FIELDS[tool].map(renderField)}
      <div className="tools-modal-actions">
        <Button type="primary" loading={busy} onClick={() => void preview()} data-testid="tool-preview">
          {tool === 'video_frames' ? t('toolbox.estimate') : tool === 'tiling_export' ? t('toolbox.plan') : t('toolbox.scan')}
        </Button>
        <Button danger disabled={!rows.length || busy} onClick={() => setConfirmOpen(true)} data-testid="tool-execute">
          {t('toolbox.execute')}
        </Button>
      </div>
      {hint && <p className="tools-result" data-testid="tool-hint">{hint}</p>}
      {rows.length > 0 && (
        <div className="tools-preview" data-testid="tool-preview-rows">
          <h3>{t('toolbox.previewColumns')}</h3>
          {rows.slice(0, 200).map((row, i) => (
            <div className="tools-preview-row" key={i}>
              {Object.entries(row).map(([k, v]) => (
                <span key={k}><b>{k}</b>: {String(v ?? '')}</span>
              ))}
            </div>
          ))}
        </div>
      )}
      <Modal
        open={confirmOpen}
        title={t('toolbox.confirmTitle')}
        okText={t('common.confirm')}
        cancelText={t('common.cancel')}
        okButtonProps={{ loading: busy }}
        onCancel={() => setConfirmOpen(false)}
        onOk={() => void execute()}
        forceRender
      >
        {t('toolbox.confirmText', { n: rows.length })}
      </Modal>
    </div>
  )
}

/**
 * 百宝箱：搜索卡片墙 + 每工具独立窗。
 * 桌面壳内由宿主开顶级窗（?view=toolbox&tool=<key> 直达单工具）；
 * 浏览器态用多弹窗并行模拟，各工具状态互不干涉。
 */
export default function ToolboxView({ initialTool }: { initialTool?: ToolKey | null }) {
  const { t } = useTranslation('modeltools')
  const [query, setQuery] = useState('')
  const [openTools, setOpenTools] = useState<ToolKey[]>([])

  const shown = TOOLS.filter((key) => {
    const q = query.trim().toLowerCase()
    if (!q) return true
    const meta = t(`toolbox.tools.${key}`, { returnObjects: true }) as {
      title: string; desc: string; keywords: string
    }
    return `${meta.title} ${meta.desc} ${meta.keywords}`.toLowerCase().includes(q)
  })

  const openTool = async (key: ToolKey) => {
    try {
      const r = await toolsApi.openWindow(`toolbox:${key}`)
      if (r.opened) return
    } catch {
      // 浏览器态：无宿主窗钩子
    }
    setOpenTools((prev) => prev.includes(key) ? prev : [...prev, key])
  }

  // 壳独立窗：?view=toolbox&tool=<key> 直达，只渲染该工具（无卡片墙）
  if (initialTool && TOOLS.includes(initialTool)) {
    return (
      <section className="tools-view tools-standalone" data-testid="toolbox-tool-view">
        <header className="tools-view-head">
          <h1>{t(`toolbox.tools.${initialTool}.title`)}</h1>
        </header>
        <ToolForm key={initialTool} tool={initialTool} />
      </section>
    )
  }

  return (
    <section className="tools-view" data-testid="toolbox-view">
      <header className="tools-view-head">
        <h1>{t('toolbox.title')}</h1>
      </header>
      <Input
        allowClear
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder={t('toolbox.search')}
        data-testid="toolbox-search"
        className="tools-search"
      />

      <div className="tools-tool-grid">
        {shown.map((key) => (
          <div
            key={key}
            className="tools-tool-card"
            style={{ '--card-color': COLOR[key] } as CSSProperties}
            data-testid="toolbox-tool"
            data-tool={key}
            role="button"
            tabIndex={0}
            onClick={() => void openTool(key)}
            onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') void openTool(key) }}
          >
            <img className="tools-tool-icon" src="icons/toolbox_tool.png" alt="" />
            <div className="tools-tool-text">
              <h2>{t(`toolbox.tools.${key}.title`)}</h2>
              <p>{t(`toolbox.tools.${key}.desc`)}</p>
              <span>{t('toolbox.open')}</span>
            </div>
          </div>
        ))}
        {!shown.length && <p className="tools-hint tools-empty">{t('toolbox.empty')}</p>}
      </div>

      {openTools.map((key, index) => (
        <Modal
          key={key}
          wrapClassName="tools-float-wrap"
          style={{ top: 40 + index * 28 }}
          open
          title={t(`toolbox.tools.${key}.title`)}
          onCancel={() => setOpenTools((prev) => prev.filter((k) => k !== key))}
          footer={null}
          width={720}
          mask={false}
          destroyOnClose={false}
          forceRender
        >
          <ToolForm key={key} tool={key} />
        </Modal>
      ))}
    </section>
  )
}
