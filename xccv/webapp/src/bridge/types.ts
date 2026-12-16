/** 桥契约类型：页面与本地应用之间的请求/响应与推送事件。 */

/** 宿主传输形态 */
export type BridgeKind = 'qt' | 'http' | 'mock' | 'none'

export interface BridgeError {
  code: string
  message: string
}

/** 请求响应信封（与桌面壳原生桥同形） */
export interface BridgeEnvelope<T = unknown> {
  id: string
  ok: boolean
  data?: T
  error?: BridgeError
}

export type EventHandler<T = unknown> = (data: T) => void
export type Unsubscribe = () => void

export type BridgeState = 'connecting' | 'ready' | 'error' | 'unavailable'

export interface BridgeStatus {
  kind: BridgeKind
  state: BridgeState
  message?: string
}

export interface Bridge {
  readonly kind: BridgeKind
  readonly status: BridgeStatus
  /** 握手完成（unavailable/error 时立即 resolve，调用 invoke 会得到明确错误） */
  readonly ready: Promise<void>
  invoke<T = unknown>(cmd: string, args?: Record<string, unknown>, timeoutMs?: number): Promise<T>
  /** 订阅推送事件；返回退订函数 */
  on<T = unknown>(event: string, handler: EventHandler<T>): Unsubscribe
  /** 订阅桥状态变化（订阅即回放当前状态）；返回退订函数 */
  onStatus(listener: (status: BridgeStatus) => void): Unsubscribe
}

/** 传输层接口：各宿主形态（QWebChannel / 开发态 HTTP / 模拟）同形实现 */
export interface Transport {
  readonly kind: BridgeKind
  connect(hooks: TransportHooks): Promise<void>
  send(id: string, cmd: string, args: Record<string, unknown> | undefined): void
  close?(): void
}

export interface TransportHooks {
  onResponse: (envelope: BridgeEnvelope) => void
  onEvent: (name: string, data: unknown) => void
}

/** 由命令失败得到的错误（code 见桥命令目录约定） */
export class BridgeCallError extends Error {
  code: string
  constructor(code: string, message: string) {
    super(message)
    this.name = 'BridgeCallError'
    this.code = code
  }
}

export function isBridgeError(value: unknown): value is BridgeError {
  return (
    typeof value === 'object' && value !== null &&
    typeof (value as BridgeError).code === 'string' &&
    typeof (value as BridgeError).message === 'string'
  )
}
