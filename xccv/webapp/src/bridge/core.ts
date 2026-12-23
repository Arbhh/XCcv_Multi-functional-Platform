import i18next from 'i18next'
import type { Bridge, BridgeEnvelope, BridgeKind, BridgeStatus, EventHandler, Transport } from './types'
import { BridgeCallError } from './types'

let seq = 0

/** 桥层报错文案统一经 i18next（用户可见的 toast/错误提示随界面语言；
 * 模板串用 {{x}} 占位，键表 = common:bridge.*） */
function bridgeMsg(key: string, opts?: Record<string, unknown>): string {
  return i18next.t(`common:bridge.${key}`, { defaultValue: key, ...opts })
}

/** 单命令等待响应上限：正常命令毫秒级返回；承载窗口侧桥意外失效时
 * 让调用方尽快拿到失败而不是永远挂起（复盘双击失效教训） */
const INVOKE_TIMEOUT_MS = 45_000

interface Pending {
  resolve: (data: unknown) => void
  reject: (err: BridgeCallError) => void
  timer: number
}

/** 桥核心：请求 id 关联 + 事件分发 + 状态广播；传输层可替换。 */
export class BridgeCore implements Bridge {
  readonly kind: BridgeKind
  status: BridgeStatus
  ready: Promise<void>

  private transport: Transport
  private pending = new Map<string, Pending>()
  private handlers = new Map<string, Set<EventHandler>>()
  private statusListeners = new Set<(s: BridgeStatus) => void>()
  private reconnecting = false

  constructor(transport: Transport) {
    this.transport = transport
    this.kind = transport.kind
    this.status = { kind: transport.kind, state: 'connecting' }
    this.ready = this.bindTransport()
  }

  private bindTransport(): Promise<void> {
    return this.transport.connect({
      onResponse: (env) => this.onResponse(env),
      onEvent: (name, data) => this.dispatch(name, data),
    }).then(
      () => this.setState('ready'),
      (err) => this.setState('error', String(err)),
    )
  }

  /** 断线自愈：重跑传输握手（传输层重连仅更新回调与状态）。
   * 触发=invoke 时发现非 ready（承载窗口长会话中桥意外失效的恢复路径）。 */
  reconnect(): Promise<void> {
    if (this.reconnecting || this.status.state === 'ready') return this.ready
    this.reconnecting = true
    this.setState('connecting')
    this.ready = this.bindTransport().finally(() => { this.reconnecting = false })
    return this.ready
  }

  private setState(state: BridgeStatus['state'], message?: string) {
    this.status = { kind: this.kind, state, message }
    for (const fn of this.statusListeners) fn(this.status)
  }

  onStatus(listener: (s: BridgeStatus) => void): () => void {
    this.statusListeners.add(listener)
    listener(this.status)
    return () => this.statusListeners.delete(listener)
  }

  invoke<T>(cmd: string, args?: Record<string, unknown>, timeoutMs?: number): Promise<T> {
    const waitMs = timeoutMs && timeoutMs > 0 ? timeoutMs : INVOKE_TIMEOUT_MS
    if (this.status.state !== 'ready') {
      // 桥意外失效的自愈：后台重握手，调用方本次仍拿失败（不静默重发，
      // 避免重复执行有副作用的命令）；下一次调用即走恢复后的通道
      if (this.status.state === 'error') {
        void this.reconnect()
      }
      if (this.status.state === 'connecting') {
        // 握手期调用挂起等待就绪（有界）：就绪即走正常通道，避免握手窗口内
        // 点击全部立即失败；就绪失败或等待超时按终态拒绝。等待取消后不再
        // 下发命令（防调用方已放弃仍执行有副作用的命令）
        return new Promise<T>((resolve, reject) => {
          let done = false
          let timer = 0
          const settle = (fn: () => void) => {
            if (done) return
            done = true
            window.clearTimeout(timer)
            fn()
          }
          timer = window.setTimeout(() => {
            settle(() => reject(new BridgeCallError('connecting', bridgeMsg('waitReadyTimeout'))))
          }, waitMs)
          this.ready.then(
            () => settle(() => {
              if (this.status.state === 'ready') this.invoke<T>(cmd, args, timeoutMs).then(resolve, reject)
              else reject(new BridgeCallError(this.status.state, this.status.message ?? bridgeMsg('notConnected')))
            }),
            () => settle(() => reject(new BridgeCallError(
              this.status.state === 'connecting' ? 'error' : this.status.state,
              this.status.message ?? bridgeMsg('notConnected'),
            ))),
          )
        })
      }
      return Promise.reject(new BridgeCallError(
        this.status.state,
        this.status.message ?? bridgeMsg('notConnected'),
      ))
    }
    const id = `${Date.now().toString(36)}-${(seq += 1)}`
    return new Promise<T>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        this.pending.delete(id)
        reject(new BridgeCallError('timeout', bridgeMsg('respTimeout', { cmd, s: Math.round(waitMs / 1000) })))
      }, waitMs)
      this.pending.set(id, { resolve: resolve as (d: unknown) => void, reject, timer })
      try {
        this.transport.send(id, cmd, args)
      } catch (err) {
        window.clearTimeout(timer)
        this.pending.delete(id)
        // 发送即抛（宿主对象失效/通道崩）：转 error 态——否则状态停留
        // ready，后续调用永远走 ready 分支，自愈闭环不再触发（假 ready）
        this.setState('error', String(err))
        reject(new BridgeCallError('send', String(err)))
      }
    })
  }

  on<T>(event: string, handler: EventHandler<T>): () => void {
    let set = this.handlers.get(event)
    if (!set) {
      set = new Set()
      this.handlers.set(event, set)
    }
    set.add(handler as EventHandler)
    return () => set?.delete(handler as EventHandler)
  }

  /** 本地注入一条推送事件：桌面壳的窗口消息与后端推送走同一分发路径 */
  emitLocal(event: string, data: unknown): void {
    this.dispatch(event, data)
  }

  private onResponse(env: BridgeEnvelope) {
    const p = this.pending.get(env.id)
    if (!p) return   // 已超时/未知 id：忽略
    this.pending.delete(env.id)
    window.clearTimeout(p.timer)
    if (env.ok) p.resolve(env.data)
    else p.reject(new BridgeCallError(env.error?.code ?? 'error', env.error?.message ?? bridgeMsg('cmdFailed')))
  }

  private dispatch(name: string, data: unknown) {
    const set = this.handlers.get(name)
    if (!set) return
    for (const fn of set) {
      try {
        fn(data)
      } catch (err) {
        // 订阅者异常各自隔离
        console.error(`[bridge] 事件订阅者异常: ${name}`, err)
      }
    }
  }

  close() {
    this.transport.close?.()
    for (const p of this.pending.values()) {
      window.clearTimeout(p.timer)
      p.reject(new BridgeCallError('closed', bridgeMsg('closed')))
    }
    this.pending.clear()
  }
}
