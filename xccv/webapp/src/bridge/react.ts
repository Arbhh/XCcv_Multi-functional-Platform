import { useEffect, useRef, useSyncExternalStore } from 'react'
import { getBridge } from './index'
import type { EventName } from './commands'
import type { BridgeStatus, Unsubscribe } from './types'
import type { EventPayloads } from './api'

/** 桥状态（外部 store 订阅，状态变化即重渲染） */
export function useBridgeStatus(): BridgeStatus {
  const bridge = getBridge()
  return useSyncExternalStore<BridgeStatus>(
    (cb) => bridge.onStatus(cb),
    () => bridge.status,
    () => bridge.status,
  )
}

/**
 * 桥就绪后执行一次初始化（握手期挂载的页面，其首轮桥调用会全部
 * 失败且此前不重试——本钩子在状态到达 ready 时触发回调，覆盖两种时序：
 * ready 前挂载（等握手）与 ready 后挂载（立即执行，等价原 mount effect）。
 * 每次状态转入 ready 触发一次（断线重连后再次触发重新初始化）；
 * 回调内的桥调用可放心发起。
 */
export function useBridgeReadyEffect(effect: () => void): void {
  const status = useBridgeStatus()
  const latest = useRef(effect)
  const wasReady = useRef(false)
  useEffect(() => {
    latest.current = effect
  }, [effect])
  useEffect(() => {
    if (status.state === 'ready') {
      if (!wasReady.current) {
        wasReady.current = true
        latest.current()
      }
    } else {
      wasReady.current = false
    }
  }, [status.state])
}

/** 订阅推送事件；处理器始终取最新闭包 */
export function useBridgeEvent<E extends EventName>(
  event: E, handler: (data: EventPayloads[E]) => void,
): void {
  const latest = useRef(handler)
  useEffect(() => {
    latest.current = handler
  }, [handler])
  useEffect(() => getBridge().on<EventPayloads[E]>(event, (d) => latest.current(d)), [event])
}

/** 非组件环境订阅事件 */
export function subscribe<E extends EventName>(
  event: E, handler: (data: EventPayloads[E]) => void,
): Unsubscribe {
  return getBridge().on<EventPayloads[E]>(event, handler)
}
