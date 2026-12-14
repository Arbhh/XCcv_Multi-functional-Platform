import { BridgeCore } from './core'
import { HttpTransport } from './http'
import { MockTransport } from './mock'
import { NoneTransport } from './none'
import { QtTransport, hasQtTransport } from './qt'
import { contractDrift } from './commands'
import type { Bridge, BridgeKind, Transport } from './types'

let instance: Bridge | null = null

/**
 * 传输选择：显式 ?bridge=mock → 模拟；桌面壳内 → QWebChannel；经开发服务器
 * → HTTP；否则无传输。
 *
 * 桌面壳（file://）走 QWebChannel，但 `window.qt.webChannelTransport` 是
 * QtWebEngine 在页面脚本执行前后注入的——页面首帧判定会误落到 none 且不可
 * 恢复。file:// 下没有 HTTP 传输可用，故桌面壳一律按 qt 传输创建，由其
 * connect 自行等待通道注入。
 */
export function detectTransportKind(): BridgeKind {
  if (typeof window === 'undefined') return 'none'
  // bridge=mock 同时接受 query 与 hash 参数（harness 直载页用 hash 传参：
  // query 会让 vite 7 的 html-proxy 注册与实际模块请求不一致而 500）
  const forced = new URLSearchParams(window.location.search).get('bridge')
    ?? new URLSearchParams(window.location.hash.replace(/^#/, '')).get('bridge')
  if (forced === 'mock') return 'mock'
  if (hasQtTransport()) return 'qt'
  if (window.location.protocol.startsWith('http')) return 'http'
  if (window.location.protocol === 'file:') return 'qt'
  return 'none'
}

export function createTransport(kind: BridgeKind): Transport {
  switch (kind) {
    case 'mock': return new MockTransport()
    case 'qt': return new QtTransport()
    case 'http': return new HttpTransport()
    default: return new NoneTransport()
  }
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
