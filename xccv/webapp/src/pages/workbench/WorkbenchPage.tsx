import { showBridgeError } from '../../bridge/errorHints'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { App as AntdApp, Button, Input, InputNumber, Modal, Select, Switch } from 'antd'
import { useTranslation } from 'react-i18next'
import { flowApi as wbApi, systemApi } from '../../bridge/api'
import { p } from '../../lib/punct'
import type { CustomOpDef, FlowNodeDef, FlowParamSpec, FlowPreview, FlowRunSummary } from '../../bridge/contracts'
import { CustomOpEditor } from './CustomOpEditor'
import { useShellBodyHeight } from './shellHeight'
import './workbench.css'
// 面板骨架（.panel/.btn-row）与 testing.css 的 QGroupBox 口径同源
import '../testing/testing.css'

const CAT_ALL = '__all__'

/** 参数控件默认宽度（对齐 Qt _make_edit 的 minimumWidth 120） */
const CONTROL_MIN_W = 140

/**
 * 传统算子工作台（Web 三栏，对齐 Qt workbench.OperatorWorkbench）：
 * 左 = 算子库（分类过滤 + 列表 + 说明）；中 = 单算子试跑（schema 参数
 * 表单 + 试跑图片 + 运行预览 + 自定义算子导入/编辑/刷新）；右 = 组合测试
 * （链列表 + 加入/移除/清空/运行链）+ 运行日志。执行全部走 flow.* 桥命令。
 */
export default function WorkbenchPage() {
  const { t } = useTranslation('workbench')
  const { message } = AntdApp.useApp()
  // 壳内滚动容器无显式 height，页面根用 JS 量测父容器高（见 shellHeight.ts）
  const pageRef = useShellBodyHeight()
  const [nodes, setNodes] = useState<FlowNodeDef[]>([])
  const [category, setCategory] = useState<string>(CAT_ALL)
  const [selected, setSelected] = useState<string>('')
  const [paramValues, setParamValues] = useState<Record<string, unknown>>({})
  const [imagePath, setImagePath] = useState('')
  const [running, setRunning] = useState(false)
  const [preview, setPreview] = useState<FlowPreview | null>(null)
  const [chain, setChain] = useState<string[]>([])
  const [chainRow, setChainRow] = useState(-1)
  const [lastChainLen, setLastChainLen] = useState(0)
  const [logs, setLogs] = useState<string[]>([])
  const [editorOpen, setEditorOpen] = useState(false)
  const [editorDef, setEditorDef] = useState<CustomOpDef | null>(null)
  // 载入新定义时递增：forceRender 常驻的编辑器按 key 重建内部 state（换算子不串数据）
  const [editorRev, setEditorRev] = useState(0)

  const reloadLibrary = useCallback((select?: string) => {
    return wbApi.nodeLibrary().then((lib) => {
      setNodes(lib.nodes)
      if (select) setSelected(select)
    })
  }, [])

  useEffect(() => {
    reloadLibrary().catch((e) => showBridgeError(e))
  }, [reloadLibrary])

  const byName = useMemo(
    () => Object.fromEntries(nodes.map((n) => [n.name, n])),
    [nodes])
  const categories = useMemo(
    () => [...new Set(nodes.map((n) => n.category))], [nodes])
  const filtered = useMemo(() => nodes.filter(
    (n) => category === CAT_ALL || n.category === category), [nodes, category])
  const info = byName[selected]

  const appendLog = (line: string) => setLogs((ls) => [...ls, line])

  const showSummary = (summary: FlowRunSummary) => {
    appendLog(t('runDone', { ok: summary.ok_count, total: summary.total })
      + (Object.keys(summary.errors ?? {}).length
        ? t('runFailedNodes', { n: Object.keys(summary.errors).length }) : ''))
    for (const [nid, err] of Object.entries(summary.errors ?? {})) {
      appendLog(t('nodeError', { id: nid, msg: err }))
    }
    if (summary.logs) appendLog(summary.logs)
    appendLog(t('logSaved'))
  }

  const applyResult = (r: { summary: FlowRunSummary; preview: FlowPreview }) => {
    showSummary(r.summary)
    setPreview(r.preview)
  }

  const fail = (e: unknown) => {
    const err = e as { code?: string; message?: string }
    appendLog(`✘ ${t('runFailed')}${p('colon')}${err?.message ?? String(e)}`)
    void message.error(err?.message ?? String(e))
  }

  // ---- 单算子试跑 ----
  const runSingle = async () => {
    if (!info) { void message.info(t('needOp')); return }
    if (!imagePath.trim()) { void message.info(t('needImage')); return }
    setRunning(true)
    appendLog(`—— ${t('singleRunTitle')}${p('colon')}${info.name} ——`)
    try {
      applyResult(await wbApi.opRun(info.name, imagePath.trim(), paramValues))
    } catch (e) {
      fail(e)
    } finally {
      setRunning(false)
    }
  }

  // ---- 组合测试 ----
  const chainAdd = () => {
    if (!info) { void message.info(t('needOp')); return }
    setChain((c) => [...c, info.name])
    setChainRow(-1)
  }
  const chainRemove = () => {
    if (chainRow >= 0) {
      setChain((c) => c.filter((_, i) => i !== chainRow))
      setChainRow(-1)
    }
  }
  const chainClear = () => {
    setChain([])
    setChainRow(-1)
    setLastChainLen(0)
  }
  const runChain = async () => {
    if (!chain.length) { void message.info(t('chainNeedOps')); return }
    if (!imagePath.trim()) { void message.info(t('needImage')); return }
    setRunning(true)
    appendLog(`—— ${t('chainTitle').split(p('openParen'))[0]}${p('colon')}${chain.length} ——`)
    try {
      // 每步参数取 schema 默认值（Web 版链参数暂按默认口径；TODO 单步参数编辑）
      const steps = chain.map((name) => ({ op: name }))
      const r = await wbApi.chainRun(steps, imagePath.trim())
      setLastChainLen(chain.length)
      setChainRow(chain.length - 1)
      applyResult(r)
    } catch (e) {
      fail(e)
    } finally {
      setRunning(false)
    }
  }
  // 运行组合链后点选链行：预览该步结果（#k+2，图像头占 #1）
  const onChainRow = async (idx: number) => {
    setChainRow(idx)
    if (lastChainLen !== chain.length || running) return
    try {
      const p = await wbApi.preview(idx + 2)
      setPreview(p)
    } catch (e) {
      fail(e)
    }
  }

  // ---- 试跑图片选择（宿主文件对话框）----
  const pickImage = async () => {
    try {
      const r = await systemApi.pickFile('image')
      if (r?.path) setImagePath(r.path)
    } catch {
      void message.error(t('pickFail'))
    }
  }

  const setParam = (key: string, value: unknown) =>
    setParamValues((v) => ({ ...v, [key]: value }))

  // ---- 自定义算子（对齐 Qt workbench 导入/编辑/刷新按钮排）----
  const importOp = async () => {
    try {
      const picked = await systemApi.pickFile('xcvop')
      if (!picked?.path) return
      const r = await wbApi.customImport(picked.path)
      await reloadLibrary(`custom/${r.id}`)
      void message.success(t('opImported', { name: r.id }))
    } catch (e) {
      void message.error(t('opImportFail', { msg: String((e as { message?: string })?.message ?? e) }))
    }
  }
  const editOp = async () => {
    try {
      const custom = selected.startsWith('custom/')
      const def = custom
        ? (await wbApi.customLoad(selected.slice('custom/'.length))).definition
        : (await wbApi.customTemplate()).definition
      setEditorDef(def)
      setEditorRev((n) => n + 1)
      setEditorOpen(true)
    } catch (e) {
      showBridgeError(e)
    }
  }
  const reloadOps = async () => {
    try {
      const r = await wbApi.customReload()
      await reloadLibrary()
      void message.success(t('opReloaded', { n: r.count }) +
        (r.errors?.length ? p('paren', { text: r.errors.join(p('semiSep')) }) : ''))
    } catch (e) {
      showBridgeError(e)
    }
  }
  const savedOp = async (id: string) => {
    setEditorOpen(false)
    await reloadLibrary(`custom/${id}`)
    void message.success(t('opSaved', { name: id }))
  }

  return (
    <div ref={pageRef} className="wb-page" data-testid="wb-page">
      {/* 左：算子库 */}
      <aside className="wb-left">
        <section className="panel">
          <span className="panel-title">{t('opList')}</span>
          <Select
            data-testid="wb-cat"
            aria-label={t('category')}
            className="full"
            value={category}
            onChange={(v) => setCategory(v)}
            options={[
              { value: CAT_ALL, label: t('catAll') },
              // 分类名是后端目录数据值：展示经 cat.* 映射（缺键回退原值）
              ...categories.map((c) => ({ value: c, label: t(`cat.${c}`, { defaultValue: c }) })),
            ]}
          />
          <div className="wb-op-list" role="listbox" aria-label={t('opList')}>
            {filtered.map((n) => (
              <button
                key={n.name}
                type="button"
                role="option"
                aria-selected={n.name === selected}
                data-testid="wb-op-item"
                data-op={n.name}
                className={n.name === selected ? 'wb-op-item wb-op-item-on' : 'wb-op-item'}
                onClick={() => {
                  setSelected(n.name)
                  setParamValues({})
                }}
              >
                <span>{n.name}</span>
                <span className="wb-op-cat">{t(`cat.${n.category}`, { defaultValue: n.category })}</span>
              </button>
            ))}
          </div>
          <span className="panel-hint">{t('opCount', { n: filtered.length })}</span>
        </section>
        <section className="panel">
          <span className="panel-title">{t('detailTitle')}</span>
          <div className="wb-detail" data-testid="wb-op-detail">
            {info
              ? `${info.name}${p('paren', { text: t(`cat.${info.category}`, { defaultValue: info.category }) })}\n${info.desc || ''}\n\n${t('paramsLabel')}\n${Object.entries(info.params).map(([, s]) => `  · ${s.label}${p('paren', { text: s.type })}${p('colon')}${s.tooltip || '—'}`).join('\n')}`
              : t('opListHint')}
          </div>
        </section>
      </aside>

      {/* 中：单算子试跑 + 运行预览 + 自定义算子占位 */}
      <section className="wb-center">
        <section className="panel">
          <span className="panel-title">{t('singleRunTitle')}</span>
          <section className="panel panel-grow" aria-label={t('paramFormTitle')}>
            <span className="panel-hint">{t('paramFormTitle')}</span>
            {info && Object.keys(info.params).length > 0 && (
              <div className="wb-form">
                {Object.entries(info.params).map(([key, spec]) => (
                  <ParamField
                    key={key}
                    testId={`wb-param-${key}`}
                    label={spec.label}
                    spec={spec}
                    value={paramValues[key] ?? spec.default}
                    onChange={(v) => setParam(key, v)}
                  />
                ))}
              </div>
            )}
            {!info && <span className="panel-hint">{t('needOp')}</span>}
          </section>
          <div className="btn-row">
            <Input
              data-testid="wb-image"
              aria-label={t('imagePath')}
              placeholder={t('imagePath')}
              value={imagePath}
              onChange={(e) => setImagePath(e.target.value)}
              style={{ flex: 1, minWidth: 220 }}
            />
            <Button data-testid="wb-browse" onClick={() => void pickImage()}>
              {t('browse')}
            </Button>
          </div>
          <div className="btn-row">
            <Button
              type="primary"
              data-testid="wb-run"
              disabled={running}
              onClick={() => void runSingle()}
            >
              {running ? t('running') : t('run')}
            </Button>
          </div>
        </section>
        <section className="panel panel-grow">
          <span className="panel-title">{t('previewTitle')}</span>
          <div className="wb-preview-stage" data-testid="wb-preview">
            {preview?.data_url
              ? <img src={preview.data_url} alt={preview.note || t('previewTitle')} />
              : <span className="panel-hint">{preview?.note || t('previewHint')}</span>}
          </div>
          <div className="btn-row" data-testid="wb-custom-row">
            <Button data-testid="wb-op-import" onClick={() => void importOp()}>
              {t('opImport')}
            </Button>
            <Button data-testid="wb-op-edit" onClick={() => void editOp()}>
              {t('opEdit')}
            </Button>
            <Button data-testid="wb-op-reload" onClick={() => void reloadOps()}>
              {t('opReload')}
            </Button>
          </div>
        </section>
      </section>

      {/* 右：组合测试 + 运行日志 */}
      <aside className="wb-right">
        <section className="panel panel-grow">
          <span className="panel-title">{t('chainTitle')}</span>
          <div className="wb-chain-list" role="listbox" aria-label={t('chainTitle')}>
            {chain.map((name, i) => (
              <button
                key={`${name}-${i}`}
                type="button"
                role="option"
                aria-selected={i === chainRow}
                data-testid="wb-chain-item"
                className={i === chainRow ? 'wb-chain-row wb-chain-row-on' : 'wb-chain-row'}
                onClick={() => void onChainRow(i)}
              >
                <span className="wb-chain-idx">#{i + 2}</span>
                <span>{name}</span>
              </button>
            ))}
          </div>
          <div className="btn-row">
            <Button data-testid="wb-chain-add" onClick={chainAdd}>{t('chainAdd')}</Button>
            <Button data-testid="wb-chain-remove" onClick={chainRemove}>{t('chainRemove')}</Button>
            <Button data-testid="wb-chain-clear" onClick={chainClear}>{t('chainClear')}</Button>
          </div>
          <div className="btn-row">
            <Button
              type="primary"
              data-testid="wb-chain-run"
              disabled={running}
              onClick={() => void runChain()}
            >
              {running ? t('running') : t('chainRun')}
            </Button>
          </div>
        </section>
        <section className="panel panel-grow">
          <span className="panel-title">{t('logTitle')}</span>
          <div className="wb-log" data-testid="wb-log">
            {logs.length
              ? logs.map((line, i) => (
                <div key={i} className={line.startsWith('✘') ? 'wb-log-err' : undefined}>
                  {line}
                </div>
              ))
              : t('logHint')}
          </div>
          <div className="btn-row">
            <span style={{ flex: 1 }} />
            <Button data-testid="wb-log-clear" onClick={() => setLogs([])}>{t('clearLog')}</Button>
          </div>
        </section>
      </aside>
      <Modal
        open={editorOpen}
        title={t('opEditorTitle')}
        footer={null}
        width={820}
        /* forceRender：portal 与样式表随页面启动就位（83 打开期注入会闪一帧）；
         * 关闭只切 open、不清 definition——重开复用已构建内容，不重新挂载 */
        forceRender
        onCancel={() => setEditorOpen(false)}
      >
        {editorDef && (
          <CustomOpEditor
            key={editorRev}
            definition={editorDef}
            onSaved={(id) => void savedOp(id)}
            onCancel={() => setEditorOpen(false)}
          />
        )}
      </Modal>
    </div>
  )
}

/** schema 参数控件（int/float=InputNumber、bool=Switch、enum=Select、其余 Input） */
function ParamField({ label, spec, value, onChange, testId }: {
  label: string
  spec: FlowParamSpec
  value: unknown
  onChange: (v: unknown) => void
  testId: string
}) {
  if (spec.type === 'int' || spec.type === 'float') {
    const [lo, hi] = Array.isArray(spec.range) ? spec.range : [undefined, undefined]
    return (
      <>
        <label htmlFor={testId}>{label}</label>
        <InputNumber
          id={testId}
          data-testid={testId}
          min={typeof lo === 'number' ? lo : undefined}
          max={typeof hi === 'number' ? hi : undefined}
          step={spec.type === 'float' ? 0.001 : 1}
          precision={spec.type === 'float' ? 3 : undefined}
          value={typeof value === 'number' ? value : Number(value) || 0}
          onChange={(v) => onChange(v ?? 0)}
          style={{ width: CONTROL_MIN_W }}
        />
      </>
    )
  }
  if (spec.type === 'bool') {
    return (
      <>
        <label htmlFor={testId}>{label}</label>
        <Switch
          id={testId}
          data-testid={testId}
          checked={Boolean(value)}
          onChange={(v) => onChange(v)}
        />
      </>
    )
  }
  if (spec.type === 'enum' && Array.isArray(spec.options) && spec.options.length) {
    const strOptions = spec.options.every((o) => typeof o === 'string')
    return (
      <>
        <label htmlFor={testId}>{label}</label>
        <Select
          id={testId}
          data-testid={testId}
          value={strOptions ? String(value)
            : Math.max(0, spec.options.indexOf(value))}
          onChange={(v) => onChange(strOptions ? v : spec.options?.[Number(v)])}
          options={spec.options.map((o, i) => ({
            value: strOptions ? (o as string) : i,
            label: String(o),
          }))}
          style={{ minWidth: CONTROL_MIN_W }}
        />
      </>
    )
  }
  return (
    <>
      <label htmlFor={testId}>{label}</label>
      <Input
        id={testId}
        data-testid={testId}
        value={value == null ? '' : String(value)}
        onChange={(e) => onChange(e.target.value)}
        style={{ minWidth: CONTROL_MIN_W }}
      />
    </>
  )
}
