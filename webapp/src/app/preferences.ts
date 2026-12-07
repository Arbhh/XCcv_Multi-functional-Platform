/** 界面偏好（语言/主题）：本地记忆兜底，桥自举后以平台共享偏好为准。 */
import { useSyncExternalStore } from 'react'
import type { Lang } from '../i18n'
import { changeLang } from '../i18n'
import { systemApi } from '../bridge/api'

export type ThemeMode = 'light' | 'dark'

const THEME_KEY = 'xccv.webapp.theme'

interface Prefs {
  lang: Lang
  theme: ThemeMode
}

function readStoredTheme(): ThemeMode {
  try {
    return window.localStorage.getItem(THEME_KEY) === 'dark' ? 'dark' : 'light'
  } catch {
    return 'light'
  }
}

let prefs: Prefs = {
  lang: document.documentElement.lang === 'en' ? 'en' : 'zh',
  theme: readStoredTheme(),
}
const listeners = new Set<() => void>()

function emit(): void {
  for (const fn of listeners) fn()
}

function subscribe(cb: () => void): () => void {
  listeners.add(cb)
  return () => listeners.delete(cb)
}

export function getPrefs(): Prefs {
  return prefs
}

export function usePrefs(): Prefs {
  return useSyncExternalStore(subscribe, getPrefs, getPrefs)
}

function update(next: Partial<Prefs>): void {
  prefs = { ...prefs, ...next }
  emit()
}

function persistTheme(theme: ThemeMode): void {
  try {
    window.localStorage.setItem(THEME_KEY, theme)
  } catch {
    // 存储不可用不影响本次会话
  }
}

/** 用户在页面内切换语言：本地即时生效，并写回平台共享偏好 */
export async function setLang(lang: Lang): Promise<void> {
  update({ lang })
  await changeLang(lang)
  systemApi.setLang(lang).catch(() => undefined)
}

/** 其它窗口切换了语言（桥推送）：本地跟随 */
export function applyRemoteLang(lang: Lang): void {
  update({ lang })
  void changeLang(lang)
}

/** 其它窗口切换了主题（桥推送）：本地跟随 */
export function applyRemoteTheme(theme: ThemeMode): void {
  update({ theme })
  persistTheme(theme)
}

/** 用户在页面内切换主题：本地即时生效，并写回平台共享偏好 */
export function setTheme(theme: ThemeMode): void {
  update({ theme })
  persistTheme(theme)
  systemApi.setTheme(theme).catch(() => undefined)
}

/** 桥自举：以平台共享偏好为准（其它窗口切换过的语言/主题） */
export async function applyBootstrap(): Promise<void> {
  try {
    const info = await systemApi.bootstrap()
    void changeLang(info.lang)
    update({ lang: info.lang, theme: info.theme })
    persistTheme(info.theme)
  } catch {
    // 桥未连接：沿用本地记忆
  }
}
