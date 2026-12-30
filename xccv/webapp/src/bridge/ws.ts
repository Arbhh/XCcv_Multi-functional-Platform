import i18next from 'i18next'
import { invoke, isTauri } from '@tauri-apps/api/core'
import { handleShellCommand } from '../shell/tauriGui'
import type { BridgeEnvelope, Transport, TransportHooks } from './types'

const CONNECT_TIMEOUT_MS = 15_000

/** 报错文案经 i18next（用户可见，随界面语言；键表 = common:bridge.*） */
function bridgeMsg(key: string): string {
  return i18next.t(`common:bridge.${key}`, { defaultValue: key })
}

/** 下行帧：响应信封（带 id）或推送事件（带 event） */
interface DownstreamFrame {
  id?: string | null
  ok?: boolean
  data?: unknown
  error?: unknown
  event?: string
}

/**
 * 桥地址：桌面壳内由壳经 IPC 下发端口与令牌（宿主只绑回环）；浏览器
 * 开发态走同源 /__bridge，由开发服务器代理并注入令牌，页面不接触令牌。
 */
async function resolveUrl(): Promise<string> {
  if (isTauri()) {
    const cfg = await invoke<{ port: number; token: string }>('bridge_config')
    return `ws://127.0.0.1:${cfg.port}/__bridge/ws?token=${encodeURIComponent(cfg.token)}`
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}/__bridge/ws`
}

/**
 * 回环 WebSocket 传输：一条连接承载请求、响应与推送事件（与桌面壳原生
 * 桥同形的信封）。断开后未回包的请求立即失败，桥核心转入 error 态并在
 * 下一次调用时重连。
 */
export class WsTransport implements Transport {
  readonly kind = 'ws' as const
  private hooks: TransportHooks | null = null
  private socket: WebSocket | null = null
  private inflight = new Set<string>()

  async connect(hooks: TransportHooks): Promise<void> {
    this.hooks = hooks
    if (this.socket && this.socket.readyState === WebSocket.OPEN) return
    this.inflight.clear()
    const url = await resolveUrl()
    const socket = await new Promise<WebSocket>((resolve, reject) => {
      let ws: WebSocket
      try {
        ws = new WebSocket(url)
      } catch (err) {
        reject(new Error(`${bridgeMsg('wsRefused')}: ${String(err)}`))
        return
      }
      const timer = window.setTimeout(() => {
        ws.close()
        reject(new Error(bridgeMsg('wsTimeout')))
      }, CONNECT_TIMEOUT_MS)
      ws.onopen = () => {
        window.clearTimeout(timer)
        resolve(ws)
      }
      ws.onclose = (ev) => {
        // 握手完成前关闭：宿主未启动、握手被拒或网络层不可达；
        // 关闭码随错误上抛，便于从壳日志定位（1006=网络/握手失败，4403=宿主拒收）
        window.clearTimeout(timer)
        const detail = ev.code
          ? ` (code ${ev.code}${ev.reason ? `: ${ev.reason}` : ''})`
          : ''
        reject(new Error(`${bridgeMsg('wsRefused')}${detail}`))
      }
      ws.onerror = () => {
        // 错误统一由关闭事件收口
      }
    })
    this.socket = socket
    socket.onmessage = (ev) => this.handleFrame(ev.data)
    socket.onclose = () => this.onClosed()
  }

  send(id: string, cmd: string, args: Record<string, unknown> | undefined): void {
    // 桌面壳承接的命令（文件对话框、开窗）不出本机，按同一信封在壳内回包
    const local = handleShellCommand(cmd, args ?? {})
    if (local) {
      void local.then(
        (data) => this.hooks?.onResponse({ id, ok: true, data }),
        (err: { code?: string; message: string }) => this.hooks?.onResponse({
          id, ok: false, error: { code: err.code ?? 'internal', message: err.message },
        }),
      )
      return
    }
    const socket = this.socket
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      throw new Error(bridgeMsg('wsClosed'))
    }
    this.inflight.add(id)
    socket.send(JSON.stringify({ id, cmd, args: args ?? {} }))
  }

  close(): void {
    this.socket?.close()
  }

  private handleFrame(raw: unknown): void {
    let frame: DownstreamFrame
    try {
      frame = JSON.parse(String(raw)) as DownstreamFrame
    } catch {
      return   // 坏帧丢弃
    }
    if (typeof frame.event === 'string') {
      this.hooks?.onEvent(frame.event, frame.data)
      return
    }
    if (typeof frame.id === 'string') this.inflight.delete(frame.id)
    this.hooks?.onResponse(frame as BridgeEnvelope)
  }

  private onClosed(): void {
    this.socket = null
    const hooks = this.hooks
    const pending = [...this.inflight]
    this.inflight.clear()
    for (const id of pending) {
      hooks?.onResponse({ id, ok: false, error: { code: 'closed', message: bridgeMsg('closed') } })
    }
  }
}
