import { showBridgeError } from '../../bridge/errorHints'
import { useEffect, useState } from 'react'
import { App as AntdApp, Button, Checkbox, Input, InputNumber, Progress } from 'antd'
import { useTranslation } from 'react-i18next'
import { deployApi, systemApi } from '../../bridge/api'
import { useServiceShell } from '../../shell/useServiceShell'
import { copyText, StatusDot, useDeployStatus } from './shared'

/** 推理服务窗（对齐 Qt ServicePanel：服务状态/配置/一致性自检 + 运行洞察）。 */
export default function ServiceView() {
  const { t } = useTranslation('deploy')
  const { message } = AntdApp.useApp()
  const { status, refresh } = useDeployStatus()
  useServiceShell()
  const [busy, setBusy] = useState(false)
  const [island, setIsland] = useState(status.island_enabled)
  const [apiList, setApiList] = useState<string[]>([])
  const [docsOpen, setDocsOpen] = useState(false)

  useEffect(() => { setIsland(status.island_enabled) }, [status.island_enabled])
  useEffect(() => { setApiList(status.api_list ?? []) }, [status.api_list])

  const running = status.status === 'running'
  const statusText = status.status_text || t(`common.${status.status}`)
  const gpuPercent = status.gpu_pct === null || status.gpu_pct === undefined
    ? null
    : Math.max(0, Math.min(100, Math.round(status.gpu_pct <= 1 ? status.gpu_pct * 100 : status.gpu_pct)))

  const act = async (kind: 'start' | 'stop') => {
    setBusy(true)
    try {
      const r = kind === 'start'
        ? await deployApi.start(status.host, status.port)
        : await deployApi.stop()
      if (r.ok) void message.success(t(`service.${kind}Ok`, { msg: r.message }))
      else void message.error(r.message)
      await refresh()
    } catch (e) {
      showBridgeError(e)
    } finally {
      setBusy(false)
    }
  }

  const regen = async () => {
    setBusy(true)
    try {
      const r = await deployApi.regenKey()
      if (r.ok) {
        void message.success(t('service.keyOk'))
        await refresh()
      } else {
        void message.error(r.message)
      }
    } catch (e) {
      showBridgeError(e)
    } finally {
      setBusy(false)
    }
  }

  const doCopy = async () => {
    const ok = await copyText(status.api_key)
    void message[ok ? 'success' : 'error'](t(ok ? 'common.copied' : 'service.copyFail'))
  }

  const consistency = async () => {
    setBusy(true)
    try {
      const weights = await systemApi.pickFile('weights')
      if (!weights.path) { void message.info(t('service.checkPickWeights')); return }
      const image = await systemApi.pickFile('image')
      if (!image.path) { void message.info(t('service.checkPickImage')); return }
      const r = await deployApi.consistency(weights.path, image.path)
      void message[r.ok ? 'success' : 'error'](t(r.ok ? 'service.checkOk' : 'service.checkFail', { msg: r.message }))
    } catch (e) {
      showBridgeError(e)
    } finally {
      setBusy(false)
    }
  }

  const refreshApis = async () => {
    try {
      const r = await deployApi.apis()
      setApiList(r.api_list ?? [])
    } catch (e) {
      showBridgeError(e)
    }
  }

  return (
    <section className="deploy-view" data-testid="service-view">
      <header className="deploy-view-head">
        <h1>{t('service.title')}</h1>
        <p>{t('service.subtitle')}</p>
      </header>

      <fieldset className="deploy-group">
        <legend>{t('service.group')}</legend>
        <div className="deploy-row deploy-row-status">
          <StatusDot status={status.status} text={statusText} />
          <Button type="primary" loading={busy} disabled={running || status.status === 'starting'} onClick={() => void act('start')}>
            {t('service.start')}
          </Button>
          <Button loading={busy} disabled={!running || status.status === 'stopping'} onClick={() => void act('stop')}>
            {t('service.stop')}
          </Button>
        </div>
        <p className="deploy-tip">{status.tip || t('service.tip')}</p>

        <div className="deploy-field-grid">
          <label className="deploy-field">
            <span>{t('service.host')}</span>
            <Input readOnly value={status.host} data-testid="service-host" />
          </label>
          <label className="deploy-field deploy-field-narrow">
            <span>{t('service.port')}</span>
            <InputNumber readOnly value={status.port} min={1} max={65535} controls={false} />
          </label>
          <label className="deploy-field">
            <span>{t('service.apiKey')}</span>
            <Input
              readOnly
              value={status.api_key}
              data-testid="service-api-key"
              suffix={[
                <Button key="copy" type="link" size="small" onClick={() => void doCopy()}>{t('common.copy')}</Button>,
                <Button key="regen" type="link" size="small" loading={busy} onClick={() => void regen()}>{t('service.regenKey')}</Button>,
              ]}
            />
          </label>
        </div>

        <div className="deploy-row deploy-row-actions">
          <Checkbox
            checked={island}
            onChange={(e) => {
              const v = e.target.checked
              setIsland(v)
              void deployApi.setIsland(v).catch(() => setIsland(!v))
            }}
          >
            {t('service.island')}
          </Checkbox>
          <Button loading={busy} onClick={() => void consistency()} data-testid="service-consistency">
            {t('service.check')}
          </Button>
          <Button type="link" onClick={() => setDocsOpen((v) => !v)}>{t('service.docs')}</Button>
        </div>
        {docsOpen && <p className="deploy-doc-hint">{t('service.docHint', { url: status.base_url })}</p>}
        <p className="deploy-hint">{t('service.authHint')}</p>
      </fieldset>

      <fieldset className="deploy-group">
        <legend>{t('service.insight')}</legend>
        {status.gpu_line && (
          <p className="deploy-gpu-line" data-testid="service-gpu-line">{status.gpu_line}</p>
        )}
        <div className="deploy-gpu-row">
          <span className="deploy-field-label">{t('service.gpu')}</span>
          <Progress
            percent={gpuPercent ?? 0}
            showInfo={gpuPercent !== null}
            size="small"
            className="deploy-gpu-bar"
            data-testid="service-gpu-bar"
          />
          <span className="deploy-gpu-text" data-testid="service-gpu-text">{status.gpu_text || '—'}</span>
        </div>
        <div className="deploy-api-head">
          <span className="deploy-field-label">{t('service.apis')}</span>
          <Button size="small" onClick={() => void refreshApis()} data-testid="service-refresh-apis">
            {t('service.refreshApis')}
          </Button>
        </div>
        <ul className="deploy-api-list" data-testid="api-list">
          {(apiList.length ? apiList : [t('service.noApis')]).map((api, i) => (
            <li key={`${api}-${i}`}>{api}</li>
          ))}
        </ul>
      </fieldset>
    </section>
  )
}
