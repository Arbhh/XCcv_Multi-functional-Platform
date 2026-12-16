import { Tooltip } from 'antd'
import { useTranslation } from 'react-i18next'
import { p } from '../lib/punct'
import { useBridgeStatus } from '../bridge/react'
import type { BridgeStatus } from '../bridge/types'

/**
 * 桥状态指示：壳内常显的小圆点（绿=ready / 红=错误 / 灰=连接中 /
 * 金=mock），悬停看文字说明。桌面壳内 ready 也常显：点击类功能
 * 失效时需要一个一眼可判的桥健康信号，后续
 * Web 化平台统一复用本组件。
 */
export function BridgeStatusBar() {
  const { t } = useTranslation('common')
  const status = useBridgeStatus()
  const text = describe(status, (key: string) => t(key))
  return (
    <Tooltip title={text.full}>
      <span
        className="bridge-status-dot"
        role="status"
        aria-label={text.full}
        data-state={status.state}
        style={{
          width: 10,
          height: 10,
          borderRadius: '50%',
          display: 'inline-block',
          background: text.color,
          boxShadow: '0 0 0 2px var(--xc-card, #fff)',
          cursor: 'default',
        }}
      />
    </Tooltip>
  )
}

function describe(status: BridgeStatus, t: (key: string) => string) {
  if (status.kind === 'mock') {
    return { color: '#d9a441', full: t('bridge.mock') }
  }
  if (status.state === 'ready') {
    return { color: '#2E9E5B', full: t('bridge.ready') }
  }
  if (status.state === 'connecting') {
    return { color: '#9aa0a6', full: t('bridge.connecting') }
  }
  const base = t(status.state === 'unavailable' ? 'bridge.unavailable' : 'bridge.error')
  return { color: '#D64545', full: status.message ? `${base}${p('paren', { text: status.message })}` : base }
}
