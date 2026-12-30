import { showBridgeError } from '../../bridge/errorHints'
import { useState } from 'react'
import { App as AntdApp, Button } from 'antd'
import { useTranslation } from 'react-i18next'
import { deployApi } from '../../bridge/api'
import { isLinuxHost } from '../../lib/platform'
import { StatusDot, useDeployStatus } from './shared'

/** C# 测试窗（对齐 Qt CSharpPanel：状态行 + 启动按钮 + 前提提示）。 */
export default function CSharpView() {
  const { t } = useTranslation('deploy')
  const { message } = AntdApp.useApp()
  const { status } = useDeployStatus()
  const [busy, setBusy] = useState(false)
  const running = status.status === 'running'
  const linux = isLinuxHost()

  const launch = async () => {
    setBusy(true)
    try {
      const r = await deployApi.csharp()
      void message[r.ok ? 'success' : 'error'](r.ok ? t('csharp.launched', { msg: r.message }) : r.message)
    } catch (e) {
      showBridgeError(e)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="deploy-view" data-testid="csharp-view">
      <header className="deploy-view-head">
        <h1>{t('csharp.title')}</h1>
        <p>{t('csharp.subtitle')}</p>
      </header>
      {linux ? (
        <p className="deploy-hint" data-testid="csharp-linux-unavailable">{t('csharp.linuxUnavailable')}</p>
      ) : (
        <fieldset className="deploy-group">
          <legend>{t('csharp.status')}</legend>
          <div className="deploy-row deploy-row-status">
            <StatusDot
              status={status.status}
              text={status.status_text || t(`common.${status.status}`)}
            />
            <Button type="primary" loading={busy} disabled={!running} onClick={() => void launch()} data-testid="csharp-launch">
              {t('csharp.start')}
            </Button>
          </div>
          <p className="deploy-hint">{t('csharp.prereq')}</p>
          {!running && <p className="deploy-tip">{t('csharp.notRunning')}</p>}
        </fieldset>
      )}
    </section>
  )
}
