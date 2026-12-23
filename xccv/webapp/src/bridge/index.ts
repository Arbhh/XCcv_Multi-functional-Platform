import { BridgeCore } from './core'
import { MockTransport } from './mock'
import { WsTransport } from './ws'
import { contractDrift } from './commands'
import type { Bridge, BridgeKind, Transport } from './types'

let instance: Bridge | null = null

/**
 * 传输选择：显式 ?bridge=mock → 模拟数据；其余一律回环 WebSocket
 * （桌面壳内经 IPC 取端口令牌直连；浏览器开发态经开发服务器同源代理）。
 */
export function detectTransportKind(): BridgeKind {
  if (typeof window === 'undefined') return 'ws'
  // bridge=mock 同时接受 query 与 hash 参数（harness 直载页用 hash 传参：
  // query 会让 vite 7 的 html-proxy 注册与实际模块请求不一致而 500）
  const forced = new URLSearchParams(window.location.search).get('bridge')
    ?? new URLSearchParams(window.location.hash.replace(/^#/, '')).get('bridge')
  if (forced === 'mock') return 'mock'
  return 'ws'
}

export function createTransport(kind: BridgeKind): Transport {
  return kind === 'mock' ? new MockTransport() : new WsTransport()
}

/** 进程级桥单例 */
export function getBridge(): Bridge {
  if (!instance) {
    const drift = contractDrift()
    if (drift.length) console.error('[bridge] 前后端契约不一致：', drift)
    instance = new BridgeCore(createTransport(detectTransportKind()))
  }
  return instance
}
