import i18next from 'i18next'
import type { Transport, TransportHooks } from './types'

/** 报错文案经 i18next（用户可见，随界面语言；键表 = common:bridge.*） */
function bridgeMsg(key: string): string {
  return i18next.t(`common:bridge.${key}`, { defaultValue: key })
}

/** Qt 壳的 WebChannel 传输对象（qwebchannel.js 由宿主以 qrc:// 资源提供） */
interface QtChannelTransport {
  send(message: string): void
  onmessage(message: string): void
}

interface QtSignal {
  connect(fn: (...args: never[]) => void): void
  disconnect(fn: (...args: never[]) => void): void
}

/** 宿主对象 xccvBridge：上行槽 invoke + 下行信号 response/event */
interface QtHost {
  invoke(id: string, cmd: string, argsJson: string): void
  response: QtSignal
  event: QtSignal
}

interface QtChannel {
  objects: Record<string, QtHost>
}

declare global {
  interface Window {
    qt?: { webChannelTransport?: QtChannelTransport }
    QWebChannel?: new (
      transport: QtChannelTransport,
      ready: (channel: QtChannel) => void,
    ) => void
  }
}

export function hasQtTransport(): boolean {
  return typeof window !== 'undefined' && !!window.qt?.webChannelTransport
}

function loadWebChannelClient(): Promise<void> {
  if (window.QWebChannel) return Promise.resolve()
  return new Promise((resolve, reject) => {
    const script = document.createElement('script')
    script.src = 'qrc:///qtwebchannel/qwebchannel.js'
    script.onload = () => resolve()
    script.onerror = () => reject(new Error(bridgeMsg('qwebchannelLoad')))
    document.head.appendChild(script)
  })
}

/**
 * 等宿主注入 `window.qt.webChannelTransport`：QtWebEngine 在页面脚本执行
 * 前后注入该对象，页面首帧可能尚未就位——轮询等待而非立即判定失败。
 */
function waitQtTransport(timeoutMs = 15000): Promise<QtChannelTransport> {
  const found = window.qt?.webChannelTransport
  if (found) return Promise.resolve(found)
  return new Promise((resolve, reject) => {
    const started = Date.now()
    const timer = window.setInterval(() => {
      const t = window.qt?.webChannelTransport
      if (t) {
        window.clearInterval(timer)
        resolve(t)
      } else if (Date.now() - started > timeoutMs) {
        window.clearInterval(timer)
        reject(new Error(bridgeMsg('noQtTransport')))
      }
    }, 50)
  })
}

/** 桌面态传输：QWebChannel（桌面不走 HTTP）。 */
export class QtTransport implements Transport {
  readonly kind = 'qt' as const
  private host: QtHost | null = null
  private hooks: TransportHooks | null = null
  private readonly onHostEvent = (name: string, payload: string) => {
    let data: unknown = payload
    try {
      data = JSON.parse(payload)
    } catch {
      // 非 JSON 载荷按原文透传
    }
    this.hooks?.onEvent(name, data)
  }

  private readonly onResponseSignal = (id: string, ok: boolean, payload: string) => {
    let parsed: unknown = payload
    try {
      parsed = JSON.parse(payload)
    } catch {
      // 载荷解析失败按原文回传
    }
    this.hooks?.onResponse(
      ok ? { id, ok: true, data: parsed } : { id, ok: false, error: parsed as never },
    )
  }

  async connect(hooks: TransportHooks): Promise<void> {
    // 可重入（断线自愈重连）：Qt 信号重复 connect 会造成回调翻倍——
    // 已握过手时只更新回调集合即返回
    this.hooks = hooks
    if (this.host) return
    const transport = await waitQtTransport()
    await loadWebChannelClient()
    await new Promise<void>((resolve, reject) => {
      const timeout = window.setTimeout(
        () => reject(new Error(bridgeMsg('qtHandshakeTimeout'))), 15000)
      new window.QWebChannel!(transport, (channel) => {
        window.clearTimeout(timeout)
        const host = channel.objects.xccvBridge as QtHost | undefined
        if (!host) {
          reject(new Error(bridgeMsg('noBridgeHost')))
          return
        }
        this.host = host
        host.response.connect(this.onResponseSignal)
        host.event.connect(this.onHostEvent)
        resolve()
      })
    })
  }

  send(id: string, cmd: string, args: Record<string, unknown> | undefined): void {
    this.host?.invoke(id, cmd, JSON.stringify(args ?? {}))
  }
}
