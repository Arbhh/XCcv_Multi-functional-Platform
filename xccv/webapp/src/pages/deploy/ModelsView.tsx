import { showBridgeError } from '../../bridge/errorHints'
import { useCallback, useEffect, useState } from 'react'
import { App as AntdApp, Button, Checkbox, Input, Select, Table } from 'antd'
import type { TableProps } from 'antd'
import { useTranslation } from 'react-i18next'
import { deployApi, systemApi } from '../../bridge/api'
import { useBridgeEvent, useBridgeReadyEffect } from '../../bridge/react'
import type { DeployModelEntry, DeployModels } from '../../bridge/contracts'
import { taskLabelText } from '../../bridge/modelLabels'
import { StatusDot, useDeployStatus } from './shared'

const EMPTY_MODELS: DeployModels = {
  running: false, status_text: '', base_url: '', models: [], flows: [],
}

/** 模型加载窗（对齐 Qt ModelsPanel：左侧加载表单 + 右侧已加载 API 表格）。 */
export default function ModelsView() {
  const { t } = useTranslation('deploy')
  const { message } = AntdApp.useApp()
  const { status } = useDeployStatus()
  const [data, setData] = useState<DeployModels>(EMPTY_MODELS)
  const [path, setPath] = useState('')
  const [alias, setAlias] = useState('')
  const [device, setDevice] = useState('auto')
  const [warmup, setWarmup] = useState(true)
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    try {
      setData(await deployApi.models())
    } catch {
      // 桥不可达：保留最近一次列表
    }
  }, [])
  useBridgeReadyEffect(() => { void refresh() })
  useBridgeEvent('deploy.status_changed', () => { void refresh() })

  useEffect(() => {
    setData((prev) => ({ ...prev, running: status.status === 'running' }))
  }, [status.status])

  const running = status.status === 'running' || data.running
  const rows: DeployModelEntry[] = [...(data.models ?? []), ...(data.flows ?? [])]

  const browse = async () => {
    try {
      const r = await systemApi.pickFile('weights')
      if (r.path) setPath(r.path)
    } catch (e) {
      showBridgeError(e)
    }
  }

  const load = async () => {
    if (!path) { void message.info(t('models.pickFile')); return }
    setBusy(true)
    try {
      const r = await deployApi.loadModel(path, alias, device, warmup)
      void message[r.ok ? 'success' : 'error'](t(r.ok ? 'models.loadOk' : 'models.loadFail', { msg: r.message }))
      await refresh()
    } catch (e) {
      showBridgeError(e)
    } finally {
      setBusy(false)
    }
  }

  const unload = async (row: DeployModelEntry) => {
    try {
      const r = await deployApi.unloadModel(row.id, row.kind)
      void message[r.ok ? 'success' : 'error'](r.message)
      await refresh()
    } catch (e) {
      showBridgeError(e)
    }
  }

  const columns: TableProps<DeployModelEntry>['columns'] = [
    { title: t('models.colType'), dataIndex: 'kind', width: 88, render: (v: DeployModelEntry['kind']) => (
      <span className={`deploy-model-kind ${v}`}>{t(v === 'flow' ? 'models.kindFlow' : 'models.kindModel')}</span>
    ) },
    { title: t('models.colId'), dataIndex: 'id', width: 100 },
    { title: t('models.colAlias'), dataIndex: 'alias', width: 140 },
    { title: t('models.colDevice'), dataIndex: 'device', width: 100 },
    { title: t('models.colTask'), dataIndex: 'task', width: 140,
      render: (v: string) => (v ? taskLabelText(v) : '—') },
    { title: t('models.colPath'), dataIndex: 'path', ellipsis: true },
    { title: t('models.colAction'), key: 'action', width: 88, render: (_: unknown, row: DeployModelEntry) => (
      <Button size="small" danger onClick={() => void unload(row)}>{t('models.unload')}</Button>
    ) },
  ]

  return (
    <section className="deploy-view" data-testid="models-view">
      <header className="deploy-view-head">
        <h1>{t('models.title')}</h1>
        <p>{t('models.subtitle')}</p>
      </header>

      <div className="deploy-models-grid">
        <fieldset className="deploy-group deploy-model-form">
          <legend>{t('models.title')}</legend>
          <label className="deploy-field">
            <span>{t('models.path')}</span>
            <Input value={path} onChange={(e) => setPath(e.target.value)} placeholder="E:/models/best.pt" data-testid="model-path" />
          </label>
          <Button block onClick={() => void browse()} data-testid="model-browse">{t('common.browse')}</Button>
          <label className="deploy-field">
            <span>{t('models.alias')}</span>
            <Input value={alias} onChange={(e) => setAlias(e.target.value)} data-testid="model-alias" />
          </label>
          <label className="deploy-field">
            <span>{t('models.device')}</span>
            <Select
              value={device}
              onChange={setDevice}
              data-testid="model-device"
              options={['auto', 'cpu', 'cuda:0'].map((v) => ({ value: v, label: v }))}
            />
          </label>
          <Checkbox checked={warmup} onChange={(e) => setWarmup(e.target.checked)} data-testid="model-warmup">
            {t('models.warmup')}
          </Checkbox>
          <Button type="primary" block loading={busy} disabled={!running} onClick={() => void load()} data-testid="model-load">
            {t('models.load')}
          </Button>
          <p className="deploy-hint">{t('models.note')}</p>
        </fieldset>

        <fieldset className="deploy-group deploy-model-table">
          <legend>{t('models.tableTitle')}</legend>
          <Table
            rowKey={(row) => `${row.kind}-${row.id}`}
            columns={columns}
            dataSource={rows}
            size="small"
            pagination={false}
            scroll={{ y: 420 }}
            locale={{ emptyText: t('models.empty') }}
            data-testid="loaded-table"
          />
        </fieldset>
      </div>

      <footer className="deploy-status-footer">
        <StatusDot
          status={running ? 'running' : 'stopped'}
          text={t('models.statusLine', { status: running ? t('common.running') : t('common.stopped'), url: data.base_url || status.base_url })}
        />
      </footer>
    </section>
  )
}
