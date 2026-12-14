import { useCallback, useState } from 'react'
import { deployApi } from '../../bridge/api'
import { useBridgeEvent, useBridgeReadyEffect } from '../../bridge/react'
import type { DeployStatus } from '../../bridge/contracts'

/** 服务状态初值：桥未就绪时也保持完整形状，页面不出现 undefined 字段。 */
export const EMPTY_STATUS: DeployStatus = {
  status: 'stopped',
  status_text: '',
  tip: '',
  base_url: '',
  host: '127.0.0.1',
  port: 8000,
  api_key: '',
  island_enabled: false,
  gpu_line: '',
  gpu_pct: null,
  gpu_text: '',
  api_list: [],
  health: null,
}

/** 服务状态：桥就绪后首取 + 事件推送跟随；手动动作后由调用方 refresh。 */
export function useDeployStatus() {
  const [status, setStatus] = useState<DeployStatus>(EMPTY_STATUS)
  const refresh = useCallback(async () => {
    try {
      setStatus(await deployApi.status())
    } catch {
      // 桥不可达：保留最近一次状态，不制造假状态
    }
  }, [])
  useBridgeReadyEffect(() => { void refresh() })
  useBridgeEvent('deploy.status_changed', (next) => setStatus(next))
  return { status, setStatus, refresh }
}

/** 状态灯：对齐 Qt「○ 未运行 / ● 运行中」及中间态着色。 */
export function StatusDot({ status, text }: { status: DeployStatus['status']; text: string }) {
  return (
    <span className={`deploy-status-dot deploy-status-${status}`} data-status={status}>
      <i className="status-dot" aria-hidden="true" />
      {text}
    </span>
  )
}

/** API Key 复制：优先 Clipboard API，QtWebEngine 83 无该 API 时走 textarea 兜底。 */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch {
    // 落到下面的 execCommand 兜底
  }
  try {
    const input = document.createElement('textarea')
    input.value = text
    input.style.position = 'fixed'
    input.style.opacity = '0'
    document.body.appendChild(input)
    input.select()
    const ok = document.execCommand('copy')
    document.body.removeChild(input)
    return ok
  } catch {
    return false
  }
}
