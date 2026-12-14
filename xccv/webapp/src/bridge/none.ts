import i18next from 'i18next'
import type { Transport, TransportHooks } from './types'

/**
 * 无可用传输（既不在桌面壳内、也不经开发服务器）：握手即失败，
 * invoke 得到明确错误。Tauri 壳接入时在本包新增同形 Transport 实现
 * （invoke(cmd, args) / listen(event) 与此处契约一致），页面代码不改。
 */
export class NoneTransport implements Transport {
  readonly kind = 'none' as const

  connect(_hooks: TransportHooks): Promise<void> {
    return Promise.reject(new Error(
      i18next.t('common:bridge.unavailable', { defaultValue: 'no local bridge' })))
  }

  send(): void {
    // 无传输
  }
}
