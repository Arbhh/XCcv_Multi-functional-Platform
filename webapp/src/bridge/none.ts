import type { Transport, TransportHooks } from './types'

/**
 * 无可用传输（既不在桌面壳内、也不经开发服务器）：握手即失败，
 * invoke 得到明确错误。Tauri 壳接入时在本包新增同形 Transport 实现
 * （invoke(cmd, args) / listen(event) 与此处契约一致），页面代码不改。
 */
export class NoneTransport implements Transport {
  readonly kind = 'none' as const

  connect(_hooks: TransportHooks): Promise<void> {
    return Promise.reject(new Error('当前页面没有可用的本地桥（桌面壳之外的浏览器需经开发服务器代理）'))
  }

  send(): void {
    // 无传输
  }
}
