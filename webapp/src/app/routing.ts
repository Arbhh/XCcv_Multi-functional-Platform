import { useSyncExternalStore } from 'react'

/** 哈希路由：file:// 承载的页面不能依赖路径路由，统一用 #/ 前后缀无关的段路径 */
export function readRoute(): string {
  const raw = window.location.hash.replace(/^#\/?/, '')
  return raw.split(/[/?]/)[0] ?? ''
}

export function navigate(path: string, replace = false): void {
  const next = path ? `#/${path}` : '#/'
  if (window.location.hash === next) return
  if (!replace) {
    window.location.hash = next
    return
  }
  // 原地校正（壳内路由锁用）：不新增历史条目，浏览器式 Back 不会被推回
  const url = new URL(window.location.href)
  url.hash = next
  window.history.replaceState(null, '', url)
}

function subscribe(cb: () => void): () => void {
  window.addEventListener('hashchange', cb)
  return () => window.removeEventListener('hashchange', cb)
}

export function useHashRoute(): [string, (path: string) => void] {
  const route = useSyncExternalStore(subscribe, readRoute, () => '')
  return [route, navigate]
}

/** 启动参数里的初始路由（桌面壳按 URL 查询参数 ?route= 传入） */
export function initialRouteFromQuery(): string {
  return new URLSearchParams(window.location.search).get('route') ?? ''
}
