import i18next from 'i18next'
import type { Transport, TransportHooks } from './types'

const PREFIX = '/__bridge'
const RETRY_MIN_MS = 1000
const RETRY_MAX_MS = 15000

/** 报错文案经 i18next（用户可见，随界面语言；键表 = common:bridge.*） */
function bridgeMsg(key: string, opts?: Record<string, unknown>): string {
  return i18next.t(`common:bridge.${key}`, { defaultValue: key, ...opts })
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms))
}

/** 开发态传输：浏览器里的开发服务器经代理触达本地桥服务（回环 + 令牌由代理注入）。 */
export class HttpTransport implements Transport {
  readonly kind = 'http' as const
  private hooks: TransportHooks | null = null
  private abort: AbortController | null = null
  private closed = false

  async connect(hooks: TransportHooks): Promise<void> {
    this.hooks = hooks
    // 握手即探活：桥服务未启动时直接进入 error 态（页面给出启动指引）
    const resp = await fetch(`${PREFIX}/health`)
    if (!resp.ok) throw new Error(bridgeMsg('httpHealth', { status: resp.status }))
    void this.runEvents()
  }

  send(id: string, cmd: string, args: Record<string, unknown> | undefined): void {
    void fetch(`${PREFIX}/invoke`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id, cmd, args: args ?? {} }),
    })
      .then(async (resp) => {
        if (!resp.ok) {
          return { id, ok: false, error: { code: 'http', message: bridgeMsg('httpInvoke', { status: resp.status }) } }
        }
        return resp.json()
      })
      .then((env) => this.hooks?.onResponse(env))
      .catch((err: unknown) => this.hooks?.onResponse({
        id, ok: false, error: { code: 'network', message: String(err) },
      }))
  }

  close(): void {
    this.closed = true
    this.abort?.abort()
  }

  private async runEvents(): Promise<void> {
    let backoff = RETRY_MIN_MS
    while (!this.closed) {
      this.abort = new AbortController()
      try {
        const resp = await fetch(`${PREFIX}/events`, {
          signal: this.abort.signal,
          headers: { Accept: 'text/event-stream' },
        })
        if (!resp.ok || !resp.body) throw new Error(bridgeMsg('httpEvents', { status: resp.status }))
        backoff = RETRY_MIN_MS
        await this.readStream(resp.body)
      } catch (err) {
        if (this.closed || (err as Error).name === 'AbortError') return
      }
      if (this.closed) return
      await sleep(backoff)
      backoff = Math.min(backoff * 2, RETRY_MAX_MS)
    }
  }

  private async readStream(body: ReadableStream<Uint8Array>): Promise<void> {
    const reader = body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    for (;;) {
      const { value, done } = await reader.read()
      if (done) return
      buffer += decoder.decode(value, { stream: true })
      let idx = buffer.indexOf('\n\n')
      while (idx >= 0) {
        this.handleFrame(buffer.slice(0, idx))
        buffer = buffer.slice(idx + 2)
        idx = buffer.indexOf('\n\n')
      }
    }
  }

  private handleFrame(frame: string): void {
    let event = 'message'
    const dataLines: string[] = []
    for (const line of frame.split('\n')) {
      if (line.startsWith(':')) continue   // 注释/心跳
      if (line.startsWith('event:')) event = line.slice(6).trim()
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart())
    }
    if (!dataLines.length) return
    try {
      this.hooks?.onEvent(event, JSON.parse(dataLines.join('\n')))
    } catch {
      // 坏帧丢弃
    }
  }
}
